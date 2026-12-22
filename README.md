# Hindi Voice Assistant Mini 🎤

An end-to-end, laptop-scale Hindi voice assistant — built entirely with open-source tools and a hand-authored dataset.

```
🎤 Hindi speech → ASR (faster-whisper) → fast-path check → NLU (intent + slots) → action mock → response
```

**Why this exists:** to demonstrate a full assistant pipeline — the same *shape* as production voice assistants: a pattern-based **fast path** for high-frequency commands (skips model inference entirely), an ML **NLU** layer for everything else, slot extraction, and action handling. Plus a working voice demo.

## Quickstart

```bash
pip install -r requirements.txt
python tests/smoke_test.py     # sanity check: 11 utterances through the pipeline
python app.py                  # launches the Gradio demo at http://127.0.0.1:7860
```

First voice use downloads the Whisper `small` model (~250MB) once. Text mode works with zero downloads.

## How it works

| Stage | File | What it does |
|---|---|---|
| Dataset | `data/intents.yaml` | Hand-authored Hindi intents: patterns (`{optional}`, `(a\|b)`, `$slot`), slot values, responses |
| Expansion | `src/expander.py` | Turns ~40 patterns into hundreds of training utterances |
| Fast path | `src/fastpath.py` | Anchored priority patterns that answer common commands **without any model call** — latency ≈ 0 |
| NLU | `src/nlu.py` | Char n-gram (3–5) + LogisticRegression intent classifier; rule+dictionary slot extraction |
| ASR | `src/asr.py` | faster-whisper (`small`), Hindi |
| Orchestrator | `src/assistant.py` | text/audio → fast path? → model → response |
| Demo | `app.py` | Gradio UI with Text + Voice tabs |

## Design choices (and why they matter)

- **Fast path first, model second.** Production assistants short-circuit high-frequency commands to save latency, battery, and server load. The fast path is deliberately conservative — better to fall through to the model than to false-positive.
- **Char n-gram features** handle Hindi morphology and code-mixing (देवनागरी + Latin loanwords) without a tokenizer.
- **Hand-authored canonical spellings** in the dataset (अलार्म, टाइमर, मेसेज, फ़ोन with nukta) — consistency in training data = consistency in predictions.

## Roadmap

- [ ] Fine-tune mBERT/DistilBERT for intent classification and compare vs the toy model
- [ ] Golden eval set + failure-analysis report (error-driven iteration)
- [ ] More intents + Hindi-Latin (code-mixed) patterns
- [ ] Optional TTS response

## Data & privacy

All data in this repo was **hand-authored for this project** (generic assistant commands). No proprietary datasets, models, or internal materials of any kind. Whisper and sklearn are open source.
