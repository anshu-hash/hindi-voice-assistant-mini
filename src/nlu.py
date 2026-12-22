"""NLU: intent classification + slot extraction for the Hindi assistant mini.

Two interchangeable brains:
  - ToyNLU  : char n-grams + logistic regression (fast, dependency-light)
  - (extend later: fine-tuned mBERT via transformers — see README)

Slot extraction is deliberately simple (rules + dictionaries) so the whole
pipeline stays readable.
"""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from .expander import expand_all


class ToyNLU:
    def __init__(self):
        self.vec = CountVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.model = LogisticRegression(max_iter=2000)
        self.slot_dicts: dict[str, list[str]] = {}

    def train(self, intents: list[dict], per_slot: int = 3) -> int:
        records = expand_all(intents, per_slot=per_slot)
        self.model.fit(
            self.vec.fit_transform([r["utterance"] for r in records]),
            [r["intent"] for r in records],
        )
        # collect slot dictionaries for extraction
        for intent in intents:
            for slot, values in intent.get("slots", {}).items():
                self.slot_dicts.setdefault(slot, [])
                self.slot_dicts[slot] += [str(v) for v in values]
        for slot in self.slot_dicts:
            self.slot_dicts[slot] = sorted(set(self.slot_dicts[slot]), key=len, reverse=True)
        return len(records)

    def predict(self, text: str) -> str:
        return self.model.predict(self.vec.transform([text]))[0]

    def extract_slots(self, text: str, intent: str) -> dict:
        slots = {}
        m = re.search(r"(\d+)\s*बजे", text)
        if m and intent in ("set_alarm", "cancel_alarm"):
            slots["time"] = m.group(1)
        m = re.search(r"(\d+)\s*(मिनट|सेकंड|घंटे)", text)
        if m and intent == "set_timer":
            slots["duration"] = f"{m.group(1)} {m.group(2)}"
        for word in self.slot_dicts.get("contact", []):
            if word in text:
                slots["contact"] = word
                break
        for word in self.slot_dicts.get("place", []):
            if word in text:
                slots["place"] = word
                break
        return slots
