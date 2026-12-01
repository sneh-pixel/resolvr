"""Normalize each record once, up front, so pair scoring never re-parses strings."""

from __future__ import annotations

from dataclasses import dataclass

from .normalize import core_name, normalize_phone, normalize_text
from .records import Record


@dataclass(frozen=True)
class Prepared:
    record_id: str
    name: str
    core: str
    address: str
    city: str
    phone: str
    entity_id: str

    @classmethod
    def from_record(cls, record: Record) -> Prepared:
        return cls(
            record_id=record.record_id,
            name=normalize_text(record.name),
            core=core_name(record.name),
            address=normalize_text(record.address),
            city=normalize_text(record.city),
            phone=normalize_phone(record.phone),
            entity_id=record.entity_id,
        )


def prepare_all(records: list[Record]) -> dict[str, Prepared]:
    return {r.record_id: Prepared.from_record(r) for r in records}
