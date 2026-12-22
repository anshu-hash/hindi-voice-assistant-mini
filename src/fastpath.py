"""Fast path: a tiny pattern-matching layer that answers high-frequency commands
WITHOUT calling the ML model — the same idea as the regex fast paths production voice assistants use.

Design rules mirrored from the real thing:
  - patterns are hand-written, anchored, lowercase
  - priority: lower number wins
  - better a miss (falls through to the model) than a false positive
"""
from __future__ import annotations

import re

# (priority, regex, intent, slots-to-extract)
FAST_PATTERNS: list[tuple[int, str, str, dict]] = [
    (10, r"^(हे मित्र )?अलार्म बंद करो$", "cancel_alarm", {}),
    (10, r"^(हे मित्र )?टाइमर बंद करो$", "cancel_timer", {}),
    (20, r"^कितने बजे हैं$", "get_time", {}),
    (30, r"^(हे मित्र )?(?P<duration>\d+) मिनट का टाइमर( लगाओ| सेट करो)?$", "set_timer", {"duration": "duration"}),
    (30, r"^(हे मित्र )?(?P<time>\d+) बजे का अलार्म( लगाओ| सेट करो)?$", "set_alarm", {"time": "time"}),
    (40, r"^(हे मित्र )?(?P<contact>\S+) को (फ़ोन|कॉल) करो$", "make_call", {"contact": "contact"}),
    (50, r"^आवाज़ बढ़ा( दो)?$", "volume_up", {}),
    (50, r"^आवाज़ कम करो$", "volume_down", {}),
]


class FastPath:
    def __init__(self, patterns=FAST_PATTERNS):
        self.compiled = [
            (prio, re.compile(rx), intent, slotmap) for prio, rx, intent, slotmap in sorted(patterns)
        ]

    def match(self, text: str) -> dict | None:
        """Return {intent, slots, fast_path: True} or None (fall through to model)."""
        text = re.sub(r"\s+", " ", text.strip().lower())
        for _, rx, intent, slotmap in self.compiled:
            m = rx.match(text)
            if m:
                slots = {k: m.group(g) for k, g in slotmap.items()}
                return {"intent": intent, "slots": slots, "fast_path": True}
        return None
