"""Tolerant salvage parser for malformed model JSON.

VisionPsy2 v2 run: raw answers contained correct name/zone/confidence
triples but strict json.loads failed (truncated tail, zone="empty_zones",
extra invented items), so ITEMS came back [] in 3/6 scenes. This parser
extracts every complete triple via regex, filters invalid zones, and
dedupes name+zone keeping the first occurrence. Truncated trailing
items (no confidence) are dropped. Raw answer is never modified.
"""
from __future__ import annotations

import json
import re

VALID_ZONES = {"top-left", "top-center", "top-right",
               "bottom-left", "bottom-center", "bottom-right"}

_TRIPLE = re.compile(
    r'"name"\s*:\s*"(?P<name>[^"]+)"\s*,\s*'
    r'"zone"\s*:\s*"(?P<zone>[^"]+)"\s*,\s*'
    r'"confidence"\s*:\s*(?P<conf>[0-9]*\.?[0-9]+)')


def salvage_items(raw_answer):
    """Return list of {name, zone, confidence} dicts salvaged from raw text."""
    if not raw_answer:
        return []
    items, seen = [], set()
    for m in _TRIPLE.finditer(raw_answer):
        name = " ".join(m.group("name").strip().lower().split())
        zone = m.group("zone").strip().lower()
        if zone not in VALID_ZONES or not name:
            continue
        key = (name, zone)
        if key in seen:
            continue
        seen.add(key)
        items.append({"name": name, "zone": zone,
                      "confidence": float(m.group("conf"))})
    return items


def parse_items(raw_answer):
    """Strict JSON first; fall back to salvage. Never [] if triples exist."""
    try:
        data = json.loads(raw_answer)
        items = [{"name": str(i["name"]).strip().lower(),
                  "zone": str(i["zone"]).strip().lower(),
                  "confidence": float(i.get("confidence", 1.0))}
                 for i in data.get("items", [])
                 if str(i.get("zone", "")).strip().lower() in VALID_ZONES]
        # dedupe name+zone, first wins
        out, seen = [], set()
        for i in items:
            k = (i["name"], i["zone"])
            if k not in seen:
                seen.add(k); out.append(i)
        if out:
            return out
    except Exception:
        pass
    return salvage_items(raw_answer)
