"""Gradio demo: text or microphone input → intent + slots + response."""
import gradio as gr

from src.assistant import Assistant

assistant = Assistant()


def handle_text(text):
    r = assistant.process_text(text)
    return r["input"], r["path"], r["intent"], str(r["slots"]), r["response"]


def handle_audio(audio):
    if audio is None:
        return "—", "—", "—", "—", "record something first"
    r = assistant.process_audio(audio)
    if "error" in r:
        return "—", "—", "—", "—", r["error"]
    return r.get("transcript", "—"), r["path"], r["intent"], str(r["slots"]), r["response"]


with gr.Blocks(title="Hindi Voice Assistant Mini") as demo:
    gr.Markdown("# Hindi Voice Assistant Mini\n🎤 बोलिए या लिखिए — fast path → NLU → response")
    with gr.Tab("Text"):
        t_in = gr.Textbox(label="हिंदी में लिखें", placeholder="सुबह 6 बजे का अलार्म लगाओ")
        t_btn = gr.Button("Process", variant="primary")
    with gr.Tab("🎤 Voice"):
        a_in = gr.Audio(sources=["microphone"], type="filepath", label="बोलिए")
        a_btn = gr.Button("Transcribe & Process", variant="primary")
    with gr.Row():
        o_text = gr.Textbox(label="Input / Transcript")
        o_path = gr.Textbox(label="Path taken")
    with gr.Row():
        o_intent = gr.Textbox(label="Intent")
        o_slots = gr.Textbox(label="Slots")
    o_resp = gr.Textbox(label="Response", lines=2)

    t_btn.click(handle_text, t_in, [o_text, o_path, o_intent, o_slots, o_resp])
    a_btn.click(handle_audio, a_in, [o_text, o_path, o_intent, o_slots, o_resp])

if __name__ == "__main__":
    demo.launch()
