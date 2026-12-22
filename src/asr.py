"""ASR wrapper: Hindi speech → text via faster-whisper (open source).

The model downloads on first use (~250MB for 'small'). If faster-whisper
isn't installed or the model can't download, the assistant still works in
text mode — see README.
"""
from __future__ import annotations


class HindiASR:
    def __init__(self, model_size: str = "small"):
        self.model_size = model_size
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, audio_path: str) -> str:
        model = self._load()
        segments, _ = model.transcribe(audio_path, language="hi")
        return " ".join(seg.text for seg in segments).strip()

    @staticmethod
    def available() -> bool:
        try:
            import faster_whisper  # noqa: F401

            return True
        except ImportError:
            return False
