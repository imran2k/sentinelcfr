"""
SentinelCFR operator dashboard (Gradio).

Three tabs:
    Rulebook Q&A       - ask about OSHA rules, get a cited answer
    Site Photo Check   - upload a photo, see PPE detections and violations, optionally a report
    Incident Report    - paste violations as JSON and get a report

Start it with:  python demo.py --ui
"""
import json

import gradio as gr

from app import agent, rag, vision


def _warnings(unsupported: list[str], invalid_citations: list[str] | None = None) -> str:
    lines = []
    if unsupported:
        lines.append(f"> **Check this:** the text mentions {', '.join(unsupported)}, "
                     "which the retrieved sources do not contain.")
    if invalid_citations:
        lines.append(f"> **Check this:** citations not among the retrieved pages: {', '.join(invalid_citations)}.")
    return "\n\n".join(lines)


def answer_question(question: str) -> str:
    if not question or not question.strip():
        return "Please enter a safety or regulatory question."
    result = rag.ask(question.strip())
    sources = "\n".join(f"- `{s['source']}` (p.{s['page']})" for s in result["sources"])
    warning = _warnings(result["unsupported_cfr"], result["citations"]["invalid"])
    return f"{result['answer']}\n\n{warning}\n\n**Sources retrieved:**\n{sources}"


def check_photo(image, with_report: bool):
    if image is None:
        return None, [], "Upload a site photo first."
    result = vision.inspect_image(image)
    annotated = vision.draw_detections(image, result["detections"])
    if not with_report:
        found = len(result["violations"])
        return annotated, result["violations"], f"{found} violation(s) found. Tick the box to write a report."
    written = agent.write_report(result["violations"])
    return annotated, result["violations"], f"{written['report']}\n\n{_warnings(written['unsupported_cfr'])}"


def report_from_json(text: str) -> str:
    try:
        violations = json.loads(text)
    except json.JSONDecodeError:
        return 'Paste valid JSON, for example `[{"person": 0, "missing": "helmet"}]`'
    if not isinstance(violations, list) or not all(isinstance(v, dict) and v.get("missing") for v in violations):
        return 'Each violation needs a "missing" field, for example `[{"person": 0, "missing": "helmet"}]`'
    written = agent.write_report(violations)
    return f"{written['report']}\n\n{_warnings(written['unsupported_cfr'])}"


with gr.Blocks(title="SentinelCFR") as demo:
    gr.Markdown("# SentinelCFR\nOffline industrial safety assistant: OSHA rule Q&A, PPE photo checks and "
                "incident reports. Nothing leaves this machine.")

    with gr.Tab("Rulebook Q&A"):
        question = gr.Textbox(label="Safety or regulatory question", lines=2,
                              placeholder="e.g. When is head protection required under 29 CFR 1910.135?")
        ask_button = gr.Button("Ask", variant="primary")
        answer = gr.Markdown()
        question.submit(answer_question, question, answer)
        ask_button.click(answer_question, question, answer)
        gr.Examples(
            examples=[
                ["What are the OSHA requirements for protective helmets under 29 CFR 1910.135?"],
                ["Why is a permit-required confined space hazardous, and what does 29 CFR 1910.146 require?"],
                ["Explain simply when eye and face protection is required."],
                ["How must machines be locked out before maintenance?"],
            ],
            inputs=question,
        )

    with gr.Tab("Site Photo Check"):
        with gr.Row():
            photo = gr.Image(type="pil", label="Site photo")
            annotated_photo = gr.Image(type="pil", label="Detections (red = missing PPE)")
        with_report = gr.Checkbox(label="Also write an incident report (uses the local LLM)")
        check_button = gr.Button("Check photo", variant="primary")
        violations_json = gr.JSON(label="Violations")
        photo_report = gr.Markdown()
        check_button.click(check_photo, [photo, with_report], [annotated_photo, violations_json, photo_report])

    with gr.Tab("Incident Report"):
        payload = gr.Textbox(label="Violations (JSON)", lines=4,
                             value='[{"person": 0, "missing": "helmet"}, {"person": 1, "missing": "goggles"}]')
        report_button = gr.Button("Write report", variant="primary")
        report_text = gr.Markdown()
        report_button.click(report_from_json, payload, report_text)


if __name__ == "__main__":
    demo.launch()
