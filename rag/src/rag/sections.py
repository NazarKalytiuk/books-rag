"""Helpers for cleaning low-signal section metadata."""

from __future__ import annotations

import re

_ROMAN_RE = re.compile(r"^[ivxlcdm]+$", re.IGNORECASE)


def normalize_section_name(section: str | None) -> str:
    """Normalize section names and drop clearly low-signal labels."""
    if not section:
        return ""

    cleaned = " ".join(section.split()).strip()
    if not cleaned:
        return ""

    alnum = re.sub(r"[^A-Za-zА-Яа-я0-9]+", "", cleaned)
    if len(alnum) <= 1:
        return ""
    if _ROMAN_RE.fullmatch(alnum):
        return ""

    return cleaned
