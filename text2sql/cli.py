"""
  text2sql build-catalog [--objects Account Contact ...] [--catalog catalog.json]
  text2sql ask "How many open opportunities per stage?" [--catalog catalog.json] [--show-schema]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .agent import TextToSQLAgent
from .catalog import Catalog, build_catalog
from .salesforce import SalesforceClient


def main(argv: list[str] | None = None) -> int:
    default_catalog = os.environ.get("TEXT2SQL_CATALOG", "catalog.json")
    p = argparse.ArgumentParser(prog="text2sql", description="Ask Salesforce questions in plain English.")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-catalog", help="create/refresh the catalog JSON from Salesforce (keeps your descriptions)")
    b.add_argument("--catalog", default=default_catalog)
    b.add_argument("--objects", nargs="*", help="API names to include (default: all queryable, minus noise)")

    a = sub.add_parser("ask", help="answer a question")
    a.add_argument("question")
    a.add_argument("--catalog", default=default_catalog)
    a.add_argument("--max-attempts", type=int, default=4)
    a.add_argument("--row-limit", type=int, default=200)
    a.add_argument("--top-k", type=int, default=8)
    a.add_argument("--show-schema", action="store_true", help="print what the schema agent retrieved")
    args = p.parse_args(argv)

    if args.cmd == "build-catalog":
        path = Path(args.catalog)
        existing = Catalog.load(path) if path.exists() else None
        catalog = build_catalog(SalesforceClient.from_env(), existing, args.objects)
        catalog.save(path)
        print(f"wrote {len(catalog)} objects to {path}. Now add descriptions/keywords for your key objects.")
        return 0

    agent = TextToSQLAgent(args.catalog, max_attempts=args.max_attempts, row_limit=args.row_limit, top_k=args.top_k)
    result = agent.ask(args.question)

    print(f"hybrid search shortlist: {', '.join(result.candidates)}", file=sys.stderr)
    print(f"schema agent picked:     {', '.join(result.selected)}", file=sys.stderr)
    if args.show_schema:
        print("\n" + result.schema_text + "\n", file=sys.stderr)
    for i, a_ in enumerate(result.attempts, 1):
        print(f"[attempt {i}] {a_['stage']}{': ' + a_['error'] if a_['error'] else ''}\n    {a_['soql']}", file=sys.stderr)
    if not result.ok:
        print(f"FAILED: {result.error}", file=sys.stderr)
        return 1

    print(result.soql, "\n")
    print(" | ".join(result.columns))
    for row in result.rows:
        print(" | ".join(str(row.get(c, "")) for c in result.columns))
    print(f"\n{len(result.rows)} row(s) shown, {result.total_size} matched" + (" (truncated)" if result.truncated else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
