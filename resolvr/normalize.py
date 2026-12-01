"""Turn messy business strings into comparable canonical forms."""

from __future__ import annotations

import re
import unicodedata

# Variants seen in Indian and international business listings, mapped to one spelling.
ABBREVIATIONS = {
    "pvt": "private",
    "pvt.": "private",
    "ltd": "limited",
    "ltd.": "limited",
    "co": "company",
    "corp": "corporation",
    "inc": "incorporated",
    "intl": "international",
    "mfg": "manufacturing",
    "svcs": "services",
    "svc": "services",
    "tech": "technologies",
    "&": "and",
    "n": "and",
    "st": "street",
    "rd": "road",
    "ave": "avenue",
    "nr": "near",
    "opp": "opposite",
    "bldg": "building",
    "flr": "floor",
    "blvd": "boulevard",
}

# Words that say what kind of company it is, not which company. Dropped for the core name.
LEGAL_TERMS = frozenset(
    {
        "private",
        "limited",
        "company",
        "corporation",
        "incorporated",
        "llp",
        "llc",
        "and",
        "the",
        "of",
        "india",
        "enterprises",
        "group",
    }
)

_NON_ALNUM = re.compile(r"[^a-z0-9& ]+")
_SPACES = re.compile(r"\s+")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokens(text: str) -> list[str]:
    """Lowercase, strip accents and punctuation, expand abbreviations."""
    cleaned = _NON_ALNUM.sub(" ", strip_accents(text).lower())
    return [ABBREVIATIONS.get(tok, tok) for tok in _SPACES.split(cleaned) if tok]


def normalize_text(text: str) -> str:
    return " ".join(tokens(text))


def core_name(name: str) -> str:
    """Name without legal boilerplate: 'Sharma Traders Pvt. Ltd.' -> 'sharma traders'."""
    kept = [tok for tok in tokens(name) if tok not in LEGAL_TERMS]
    return " ".join(kept) or normalize_text(name)


def normalize_phone(phone: str) -> str:
    """Keep the last 10 digits so '+91 98250-12345' and '09825012345' match."""
    digits = re.sub(r"\D", "", phone)
    return digits[-10:] if len(digits) >= 10 else digits
