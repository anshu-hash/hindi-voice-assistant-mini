"""Template expansion: turns patterns like "{हे मित्र|} $time बजे का अलार्म (लगाओ|सेट करो)"
into concrete training utterances.

Rules:
  {x}      -> optional: produces a version with and without x
  (a|b)    -> alternation: one version per option
  $slot    -> substituted with values from the intent's slot list
"""
from __future__ import annotations

import re

ALT_RE = re.compile(r"\(([^()]*)\)")      # innermost (a|b)
OPT_RE = re.compile(r"\{([^{}]*)\}")      # innermost {optional}
SLOT_RE = re.compile(r"\{\{\$(\w+)\}\}|\$(\w+)")


def expand_pattern(line: str) -> list[str]:
    """Expand one pattern line into all surface forms (slots kept as «name» markers)."""
    slots: list[str] = []

    def stash(m: re.Match) -> str:
        slots.append(m.group(1) or m.group(2))
        return f"\x00{len(slots) - 1}\x00"

    line = SLOT_RE.sub(stash, line)
    parts = [line]
    for _ in range(20):
        start = parts
        new = []
        for p in parts:
            m = ALT_RE.search(p)
            new += [p[: m.start()] + c + p[m.end():] for c in m.group(1).split("|")] if m else [p]
        parts = new
        new = []
        for p in parts:
            m = OPT_RE.search(p)
            new += [p[: m.start()] + p[m.end():], p[: m.start()] + m.group(1) + p[m.end():]] if m else [p]
        parts = new
        if parts == start:
            break

    out = []
    for p in parts:
        for i, name in enumerate(slots):
            p = p.replace(f"\x00{i}\x00", f"«{name}»")
        out.append(re.sub(r"\s+", " ", p).strip())
    return sorted(set(out))


def expand_intent(intent: dict, per_slot: int = 3) -> list[dict]:
    """Expand all patterns of one intent into utterance records."""
    slots = intent.get("slots", {})
    records = []
    for line in intent["patterns"]:
        for pat in expand_pattern(line):
            names = re.findall(r"«(\w+)»", pat)
            if not names:
                records.append({"utterance": pat, "intent": intent["intent"]})
                continue
            for i in range(per_slot):
                u = pat
                for s in names:
                    values = slots.get(s, [s])
                    u = u.replace(f"«{s}»", str(values[min(i, len(values) - 1)]), 1)
                records.append({"utterance": u, "intent": intent["intent"]})
    return records


def expand_all(intents: list[dict], per_slot: int = 3) -> list[dict]:
    records = []
    for intent in intents:
        records += expand_intent(intent, per_slot=per_slot)
    return records
