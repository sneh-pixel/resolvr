"""Record model and CSV input/output."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass, fields
from pathlib import Path

FIELDS = ("record_id", "name", "address", "city", "phone", "entity_id")


@dataclass(frozen=True)
class Record:
    """One row from a source system. entity_id is ground truth and may be empty."""

    record_id: str
    name: str
    address: str = ""
    city: str = ""
    phone: str = ""
    entity_id: str = ""


def read_records(path: Path) -> list[Record]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = {"record_id", "name"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        records = [Record(**{f: (row.get(f) or "").strip() for f in FIELDS}) for row in reader]
    ids = [r.record_id for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} has duplicate record_id values")
    return records


def write_records(path: Path, records: Iterable[Record]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Record)])
        writer.writeheader()
        for record in records:
            writer.writerow(record.__dict__)
