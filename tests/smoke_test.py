"""Smoke test: run known utterances through the assistant, print results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.assistant import Assistant

CASES = [
    ("अलार्म बंद करो", "cancel_alarm"),
    ("सुबह 6 बजे का अलार्म लगाओ", "set_alarm"),
    ("10 मिनट का टाइमर लगाओ", "set_timer"),
    ("टाइमर बंद करो", "cancel_timer"),
    ("मम्मी को फ़ोन करो", "make_call"),
    ("राहुल को मेसेज भेजो", "send_message"),
    ("गाना चलाओ", "play_music"),
    ("आज का मौसम कैसा है", "get_weather"),
    ("कितने बजे हैं", "get_time"),
    ("आवाज़ बढ़ा दो", "volume_up"),
    ("वॉल्यूम कम करो", "volume_down"),
]

assistant = Assistant(use_asr=False)
passed = 0
for text, gold in CASES:
    r = assistant.process_text(text)
    ok = r["intent"] == gold
    passed += ok
    mark = "✓" if ok else "✗"
    print(f"{mark} [{r['path']:32s}] '{text}' → {r['intent']}  {r['response']}")

print(f"\n{passed}/{len(CASES)} passed (trained on {assistant.n_records} expanded records)")
