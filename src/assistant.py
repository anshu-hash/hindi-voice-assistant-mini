"""Assistant orchestrator: text/audio in → fast-path? → NLU → action mock → response."""
from __future__ import annotations

import re

import yaml

from .asr import HindiASR
from .fastpath import FastPath
from .nlu import ToyNLU


class Assistant:
    def __init__(self, intents_path: str = "data/intents.yaml", use_asr: bool = True):
        with open(intents_path, encoding="utf-8") as f:
            self.intents = yaml.safe_load(f)
        self.responses = {i["intent"]: i.get("response", "ठीक है।") for i in self.intents}
        self.fastpath = FastPath()
        self.nlu = ToyNLU()
        self.n_records = self.nlu.train(self.intents)
        self.asr = HindiASR() if (use_asr and HindiASR.available()) else None

    def _respond(self, intent: str, slots: dict) -> str:
        text = self.responses.get(intent, "ठीक है।")
        for k, v in slots.items():
            text = text.replace(f"${k}", str(v))
        # graceful default for unfilled optional slots
        text = re.sub(r"\$\w+", "आपके शहर", text)
        return text

    def process_text(self, text: str) -> dict:
        hit = self.fastpath.match(text)
        if hit:
            intent, slots = hit["intent"], hit["slots"]
            path = "fast path (no model call)"
        else:
            intent = self.nlu.predict(text)
            slots = self.nlu.extract_slots(text, intent)
            path = "model (char n-gram classifier)"
        return {
            "input": text,
            "path": path,
            "intent": intent,
            "slots": slots or "—",
            "response": self._respond(intent, slots),
        }

    def process_audio(self, audio_path: str) -> dict:
        if self.asr is None:
            return {"error": "ASR not available — run: pip install faster-whisper"}
        text = self.asr.transcribe(audio_path)
        result = self.process_text(text)
        result["transcript"] = text
        return result
