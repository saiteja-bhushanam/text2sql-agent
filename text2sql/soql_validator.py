"""sqlglot-based gatekeeper. Nothing reaches Salesforce unless it passes here.

Checks, in order:
  1. exactly one statement that parses (SOQL tokenizing rules, incl. backslash-escaped quotes)
  2. the root is a plain SELECT and no DML/DDL/write node appears anywhere in the tree
  3. no constructs SOQL lacks (JOIN, SELECT *, UNION, CTE, window functions)
  4. every object, relationship path and field exists, verified against Salesforce describe metadata
Error messages list the valid alternatives, because they are fed straight back to the LLM.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import SqlglotError
from sqlglot.tokens import Tokenizer

from .errors import SalesforceError, SoqlValidationError


class SOQL(Dialect):
    """Base SQL parsing plus SOQL's backslash string escapes (WHERE Name = 'O\\'Brien')."""

    class Tokenizer(Tokenizer):
        STRING_ESCAPES = ["'", "\\"]


# Anything in this list anywhere in the tree means "not a read-only SELECT".
_FORBIDDEN = tuple(
    getattr(exp, n) for n in (
        "Insert", "Update", "Delete", "Merge", "Drop", "Create", "Alter", "TruncateTable", "Command",
        "Set", "Use", "Copy", "LoadData", "Pragma", "Transaction", "Commit", "Rollback", "Grant",
        "Revoke", "Attach", "Detach", "Analyze", "Into", "Lock",
    ) if hasattr(exp, n)
)
_UNSUPPORTED = (
    (exp.Join, "SOQL has no JOIN. Reach parents with relationship paths (Contact: Account.Name, "
               "Account.Owner.Name) and children with a subquery in the select list "
               "((SELECT Id FROM Contacts))."),
    (exp.Star, "SOQL has no SELECT * (and no COUNT(*): use COUNT()). List fields explicitly."),
    (exp.With, "SOQL does not support WITH/CTEs."),
    (getattr(exp, "SetOperation", exp.Union), "SOQL does not support UNION/INTERSECT/EXCEPT."),
    (exp.Window, "SOQL does not support window functions."),
)

# SOQL date literals are not SQL; mask them so sqlglot sees an ordinary string.
_UNITS = r"(?:DAYS|WEEKS|MONTHS|QUARTERS|YEARS|FISCAL_QUARTERS|FISCAL_YEARS)"
_PERIODS = r"(?:WEEK|MONTH|QUARTER|YEAR|FISCAL_QUARTER|FISCAL_YEAR)"
_DATE_LITERAL = re.compile(
    rf"\b(?:(?:LAST_N|NEXT_N|N)_{_UNITS}(?:_AGO)?:\d+|YESTERDAY|TODAY|TOMORROW|"
    rf"(?:LAST|THIS|NEXT)_{_PERIODS}|LAST_90_DAYS|NEXT_90_DAYS)\b", re.IGNORECASE)
_STRING_LITERAL = re.compile(r"'(?:\\.|[^'\\])*'")


def _mask_date_literals(soql: str) -> str:
    out, last = [], 0
    for m in _STRING_LITERAL.finditer(soql):  # leave the inside of string literals untouched
        out.append(_DATE_LITERAL.sub("'__date__'", soql[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(_DATE_LITERAL.sub("'__date__'", soql[last:]))
    return "".join(out)


@dataclass
class ValidatedQuery:
    soql: str            # what will actually be sent (LIMIT enforced, trailing ; removed)
    objects: list[str]   # every object referenced, root first


class SoqlValidator:
    def __init__(self, schema_agent, row_limit: int = 200):
        self.schema = schema_agent  # tight coupling: validates against the SchemaAgent's metadata
        self.row_limit = row_limit

    # -- entry point ----------------------------------------------------------

    def validate(self, soql: str) -> ValidatedQuery:
        original = soql.strip().rstrip(";").strip()
        root = self._parse(original)
        self._structure_checks(root)

        objects: list[str] = []
        self._check_select(root, parent_object=None, objects=objects)

        to_run = original
        if not root.args.get("limit"):
            to_run = f"{original} LIMIT {self.row_limit}"
        return ValidatedQuery(to_run, objects)

    # -- 1+2+3: syntax and safety --------------------------------------------

    def _parse(self, soql: str) -> exp.Select:
        if not soql:
            raise SoqlValidationError("Empty query.")
        try:
            statements = [s for s in sqlglot.parse(_mask_date_literals(soql), read=SOQL) if s is not None]
        except SqlglotError as exc:
            raise SoqlValidationError(f"Syntax error: {str(exc).splitlines()[0]}") from exc
        if len(statements) != 1:
            raise SoqlValidationError("Exactly one SOQL SELECT statement is allowed.")
        root = statements[0]
        if not isinstance(root, exp.Select):
            raise SoqlValidationError(f"Only read-only SELECT queries are allowed (got {type(root).__name__.upper()}).")
        return root

    def _structure_checks(self, root: exp.Select) -> None:
        bad = root.find(*_FORBIDDEN)
        if bad is not None:
            raise SoqlValidationError(f"Only read-only SELECT queries are allowed (found {type(bad).__name__.upper()}).")
        for node_type, message in _UNSUPPORTED:
            if root.find(node_type) is not None:
                raise SoqlValidationError(message)

    # -- 4: metadata checks ---------------------------------------------------

    def _check_select(self, sel: exp.Select, parent_object: str | None, objects: list[str]) -> None:
        from_ = sel.args.get("from_") or sel.args.get("from")
        table = from_.this if from_ is not None else None
        if not isinstance(table, exp.Table):
            raise SoqlValidationError("Query needs a FROM <Object> clause.")

        # Child subquery in the select list: FROM names a child *relationship*, not an object.
        if parent_object is not None:
            parent = self.schema.describe(parent_object)
            rel = next((r for r in parent.child_relationships if r.lower() == table.name.lower()), None)
            if rel is None:
                raise SoqlValidationError(
                    f"'{table.name}' is not a child relationship of {parent_object}. "
                    f"Valid child relationships: {', '.join(parent.child_relationships) or '(none)'}.")
            object_name = parent.child_relationships[rel]
        else:
            object_name = self._resolve_object(table.name)
        objects.append(object_name)
        alias = table.alias.lower() if table.alias else None

        select_aliases = {e.alias.lower() for e in sel.expressions if e.alias}
        columns, subselects = [], []
        self._scan(sel, columns, subselects)

        for col in columns:
            if _is_fields_keyword(col):
                continue
            path = [p.name for p in col.parts]
            if len(path) == 1 and path[0].lower() in select_aliases:
                continue
            if len(path) > 1 and alias and path[0].lower() == alias:
                path = path[1:]
            self._check_path(path, object_name)

        child_subqueries = _select_list_subqueries(sel)
        for sub in subselects:
            self._check_select(sub, object_name if id(sub) in child_subqueries else None, objects)

    def _scan(self, node: exp.Expression, columns: list, subselects: list) -> None:
        """Collect Column nodes of this SELECT; nested SELECTs are returned separately."""
        for child in node.iter_expressions():
            if isinstance(child, exp.Select):
                subselects.append(child)
                continue
            if isinstance(child, exp.Column):
                columns.append(child)
            self._scan(child, columns, subselects)

    def _check_path(self, path: list[str], object_name: str) -> None:
        current = object_name
        for segment in path[:-1]:
            info = self.schema.describe(current)
            rel = info.relationship_map().get(segment.lower())
            if rel is None:
                names = [f.relationship_name for f in info.fields if f.relationship_name]
                raise SoqlValidationError(
                    f"'{segment}' is not a relationship name on {current}"
                    f"{_suggest(segment, names)} Relationship names on {current}: {', '.join(names) or '(none)'}.")
            if len(rel.reference_to) != 1:  # polymorphic lookup (Owner, What, Who ...): cannot validate further
                return
            current = rel.reference_to[0]
        info = self.schema.describe(current)
        name = path[-1]
        if name.lower() not in info.field_map():
            names = [f.name for f in info.fields]
            raise SoqlValidationError(
                f"Field '{name}' does not exist on {current}{_suggest(name, names)} "
                f"Fields on {current}: {', '.join(names)}. "
                f"(Custom fields end in __c; lookups are traversed via their relationship name, not the Id field.)")

    def _resolve_object(self, name: str) -> str:
        real = self.schema.resolve_object(name)
        if real is None:
            try:
                names = list(self.schema.all_objects())
            except SalesforceError:
                names = []
            raise SoqlValidationError(f"Unknown or non-queryable object '{name}'{_suggest(name, names)}")
        return real

    # used by the SQL agent to enrich Salesforce-side INVALID_FIELD errors
    def fields_hint(self, object_name: str, bad: str) -> str:
        real = self.schema.resolve_object(object_name)
        if real is None:
            return ""
        names = [f.name for f in self.schema.describe(real).fields]
        return f"Fields on {real}{_suggest(bad, names)} All fields: {', '.join(names)}."


# --------------------------------------------------------------------------- helpers


def _suggest(word: str, candidates: list[str]) -> str:
    close = difflib.get_close_matches(word, candidates, n=3, cutoff=0.6)
    return f". Did you mean: {', '.join(close)}?" if close else "."


def _is_fields_keyword(col: exp.Column) -> bool:
    parent = col.parent
    return (isinstance(parent, exp.Anonymous) and str(parent.name).upper() == "FIELDS"
            and col.name.upper() in ("STANDARD", "ALL", "CUSTOM"))


def _select_list_subqueries(sel: exp.Select) -> set[int]:
    """ids of SELECTs that appear directly in this SELECT's select list (child-relationship subqueries)."""
    found = set()
    for e in sel.expressions:
        inner = e.this if isinstance(e, exp.Alias) else e
        if isinstance(inner, exp.Subquery) and isinstance(inner.this, exp.Select):
            found.add(id(inner.this))
    return found
