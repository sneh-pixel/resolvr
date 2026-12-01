"""Seeded generator of messy business listings with known ground truth.

Each entity produces 1-4 records, each a noisy copy of the clean entity: typos,
abbreviations ("Private Limited" -> "Pvt. Ltd."), dropped suffixes, reformatted
phones and missing fields. Some entities deliberately share a name but live in
different cities: these hard negatives are what separates a good matcher from
plain fuzzy name matching.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from .records import Record

SURNAMES = (
    "Sharma",
    "Patel",
    "Mehta",
    "Iyer",
    "Reddy",
    "Gupta",
    "Singh",
    "Das",
    "Bose",
    "Nair",
    "Kulkarni",
    "Joshi",
    "Shah",
    "Rao",
    "Banerjee",
    "Chopra",
    "Desai",
    "Pillai",
    "Agarwal",
    "Kapoor",
    "Malhotra",
    "Verma",
    "Chatterjee",
    "Menon",
    "Saxena",
    "Trivedi",
)
WORDS = (
    "Sunrise",
    "Lotus",
    "Galaxy",
    "Everest",
    "Ganga",
    "Royal",
    "Shree",
    "Om",
    "Nova",
    "Apex",
    "Silver",
    "Golden",
    "Krishna",
    "Sapphire",
    "Metro",
    "Unity",
    "Pioneer",
)
TRADES = (
    "Traders",
    "Textiles",
    "Pharma",
    "Steel",
    "Electronics",
    "Foods",
    "Logistics",
    "Agro",
    "Plastics",
    "Motors",
    "Chemicals",
    "Builders",
    "Exports",
    "Software",
)
SUFFIXES = ("Private Limited", "Limited", "LLP", "Enterprises", "& Co", "")
CITIES = (
    "Vadodara",
    "Ahmedabad",
    "Surat",
    "Mumbai",
    "Pune",
    "Bengaluru",
    "Kolkata",
    "Chennai",
    "Hyderabad",
    "Jaipur",
    "Delhi",
)
STREETS = (
    "MG Road",
    "Station Road",
    "Ring Road",
    "Alkapuri",
    "GIDC Estate",
    "Nehru Nagar",
    "Sector 21",
    "Old Padra Road",
    "Industrial Area",
)

SUFFIX_VARIANTS = {
    "Private Limited": ("Pvt. Ltd.", "Pvt Ltd", "Private Ltd", "PRIVATE LIMITED"),
    "Limited": ("Ltd", "Ltd.", "LIMITED"),
    "& Co": ("and Company", "& Company", "Co."),
    "LLP": ("L.L.P.", "llp"),
}
SAME_NAME_RATE = 0.12  # share of entities that copy an existing name in a new city
FIELD_DROP_RATE = 0.2
TYPO_RATE = 0.35


@dataclass(frozen=True)
class Entity:
    entity_id: str
    name: str
    address: str
    city: str
    phone: str


def _phone(rng: random.Random) -> str:
    return str(rng.choice((6, 7, 8, 9))) + "".join(str(rng.randrange(10)) for _ in range(9))


def _new_entity(rng: random.Random, entity_id: str, existing: list[Entity]) -> Entity:
    city = rng.choice(CITIES)
    if existing and rng.random() < SAME_NAME_RATE:
        name = rng.choice(existing).name
        city = rng.choice([c for c in CITIES if c != city])
    else:
        first = rng.choice(SURNAMES) if rng.random() < 0.6 else rng.choice(WORDS)
        name = " ".join(p for p in (first, rng.choice(TRADES), rng.choice(SUFFIXES)) if p)
    address = f"{rng.randrange(1, 400)}, {rng.choice(STREETS)}"
    return Entity(entity_id, name, address, city, _phone(rng))


def _typo(rng: random.Random, text: str) -> str:
    if len(text) < 4:
        return text
    i = rng.randrange(1, len(text) - 1)
    kind = rng.choice(("swap", "drop", "double", "replace"))
    if kind == "swap":
        return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    if kind == "drop":
        return text[:i] + text[i + 1 :]
    if kind == "double":
        return text[:i] + text[i] + text[i:]
    return text[:i] + rng.choice("aeiourstn") + text[i + 1 :]


def _vary_name(rng: random.Random, name: str) -> str:
    for full, variants in SUFFIX_VARIANTS.items():
        if name.endswith(full) and rng.random() < 0.6:
            name = name[: -len(full)] + rng.choice(variants)
            break
    if rng.random() < 0.15:  # drop the legal suffix entirely
        name = " ".join(name.split()[:2])
    if rng.random() < TYPO_RATE:
        name = _typo(rng, name)
    if rng.random() < 0.15:
        name = name.upper()
    return name


def _vary_phone(rng: random.Random, phone: str) -> str:
    style = rng.randrange(4)
    if style == 0:
        return f"+91 {phone[:5]} {phone[5:]}"
    if style == 1:
        return f"0{phone}"
    if style == 2:
        return f"{phone[:5]}-{phone[5:]}"
    return phone


def _noisy_copy(rng: random.Random, entity: Entity, record_id: str) -> Record:
    address = entity.address
    if rng.random() < 0.3:
        address = address.replace("Road", "Rd").replace(",", "")
    if rng.random() < TYPO_RATE / 2:
        address = _typo(rng, address)
    record = Record(
        record_id=record_id,
        name=_vary_name(rng, entity.name),
        address=address,
        city=entity.city if rng.random() > 0.1 else entity.city.lower(),
        phone=_vary_phone(rng, entity.phone),
        entity_id=entity.entity_id,
    )
    if rng.random() < FIELD_DROP_RATE:
        record = replace(record, **{rng.choice(("address", "phone")): ""})
    return record


def generate(n_entities: int, seed: int = 7) -> list[Record]:
    """Return shuffled noisy records for n_entities distinct businesses."""
    if n_entities < 1:
        raise ValueError("n_entities must be at least 1")
    rng = random.Random(seed)
    entities: list[Entity] = []
    for i in range(n_entities):
        entities.append(_new_entity(rng, f"E{i:05d}", entities))
    records: list[Record] = []
    for entity in entities:
        for _ in range(rng.choices((1, 2, 3, 4), weights=(35, 35, 20, 10))[0]):
            records.append(_noisy_copy(rng, entity, f"R{len(records):06d}"))
    rng.shuffle(records)
    return records
