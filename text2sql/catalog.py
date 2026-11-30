"""The object catalog: a standalone JSON file, kept separate from the code.

{
  "version": 1,
  "objects": [
    {"name": "Opportunity", "label": "Opportunity",
     "description": "Sales deals. StageName is the pipeline stage ...",
     "keywords": ["deal", "pipeline", "revenue"],
     "fields": ["Name", "Stage", "Amount", "Close Date"]}
  ]
}

Humans own `description` and `keywords` (that is where your business language goes).
`label` and `fields` can be generated from Salesforce with `text2sql build-catalog`, which
never overwrites a description or keyword you already wrote. Everything here is only used to
FIND the right objects; the live field list and data types always come from Salesforce describe.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .errors import SalesforceError
from .salesforce import SalesforceClient

# Objects that are almost never what a business question is about
NOISE_SUFFIXES = ("History", "Share", "Feed", "ChangeEvent", "__Tag", "__mdt", "__e", "__x")
_SKIP_FIELDS = {"Id", "IsDeleted", "SystemModstamp", "LastViewedDate", "LastReferencedDate",
                "CreatedById", "LastModifiedById"}


@dataclass
class ObjectEntry:
    name: str
    label: str = ""
    description: str = ""
    keywords: list[str] = field(default_factory=list)
    fields: list[str] = field(default_factory=list)

    def document(self) -> str:
        """The text that BM25 and the embedder both index for this object."""
        parts = [self.name, self.label, self.description, " ".join(self.keywords),
                 "fields: " + ", ".join(self.fields) if self.fields else ""]
        return ". ".join(p for p in parts if p)


@dataclass
class Catalog:
    entries: dict[str, ObjectEntry] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "Catalog":
        data = json.loads(Path(path).read_text())
        entries = {}
        for o in data.get("objects", []):
            e = ObjectEntry(o["name"], o.get("label", ""), o.get("description", ""),
                            list(o.get("keywords", [])), list(o.get("fields", [])))
            entries[e.name] = e
        return cls(entries)

    def save(self, path: str | Path) -> None:
        objects = [{"name": e.name, "label": e.label, "description": e.description,
                    "keywords": e.keywords, "fields": e.fields}
                   for e in sorted(self.entries.values(), key=lambda e: e.name)]
        Path(path).write_text(json.dumps({"version": 1, "objects": objects}, indent=2) + "\n")

    def __len__(self) -> int:
        return len(self.entries)


def build_catalog(sf: SalesforceClient, existing: Catalog | None = None, objects: list[str] | None = None,
                  max_fields: int = 40) -> Catalog:
    """Bootstrap/refresh a catalog from Salesforce.

    objects: API names to include. Default: every queryable object except noise (History, Share, ...).
    This makes one describe call per object, so for a big org pass `objects`.
    Existing descriptions and keywords are preserved.
    """
    existing = existing or Catalog()
    wanted = {o.lower() for o in objects} if objects else None
    out = Catalog()
    for obj in sf.list_objects():
        name = obj["name"]
        if not obj.get("queryable"):
            continue
        if (wanted is not None and name.lower() not in wanted) or \
                (wanted is None and name.endswith(NOISE_SUFFIXES)):
            continue
        try:
            raw = sf.describe(name)
        except SalesforceError:
            continue
        labels = [f["label"] for f in raw.get("fields", []) if f["name"] not in _SKIP_FIELDS][:max_fields]
        prev = existing.entries.get(name)
        out.entries[name] = ObjectEntry(
            name=name,
            label=raw.get("label", obj.get("label", "")),
            description=prev.description if prev else "",
            keywords=prev.keywords if prev else [],
            fields=labels,
        )
    return out
