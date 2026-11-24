# SentinelCFR: Offline Industrial Safety Assistant

SentinelCFR helps safety teams at sites where documents and camera images must stay on-premise
(refineries, rigs, plants). It runs entirely on one machine:

- **Rulebook Q&A**: ask about OSHA rules and get an answer that cites the exact document and page.
- **Site photo check**: a YOLO model finds missing PPE (helmet, goggles, gloves, mask, shoes) in a photo.
- **Incident reports**: a tool-calling agent looks up the governing OSHA rule for each violation and writes the report.
- **Grounding checks**: every answer and report is checked for standard numbers or citations that the retrieved
  sources do not support, and those are flagged instead of being shown as fact.

Nothing is downloaded or sent out at runtime. Models are fetched once during setup.

![Safety Rulebook Assistant](docs/assets/ui_rulebook.png)

## How it works

```mermaid
flowchart LR
    photo[Site photo] --> yolo[YOLO PPE detector<br/>app/vision.py]
    yolo --> rules[Violation rules]
    rules --> agent[Compliance agent<br/>app/agent.py]
    question[Question] --> rag[RAG<br/>app/rag.py]
    agent -- search_rules tool --> rag
    rag --> chroma[(Chroma index<br/>12 OSHA PDFs)]
    rag --> llm[Local LLM<br/>Qwen 2.5 7B on Ollama]
    agent --> llm
    rag --> check[Grounding checks<br/>app/grounding.py]
    agent --> check
    check --> out[Answer / report<br/>with citations and warnings]
```

| Part | What it uses |
| :--- | :--- |
| Documents | 12 public OSHA PDFs in `docs/` (29 CFR 1910.119, .132-.136, .146, .147, 1926.100 and OSHA guides 3132, 3138, 3151) |
| Search | `all-MiniLM-L6-v2` embeddings, 800-character chunks with 150-character overlap, Chroma on disk |
| LLM | `qwen2.5:7b-instruct` in Ollama, temperature 0, 8k context (see `Modelfile`) |
| Vision | Ultralytics YOLO, weights at `models/ppe.pt` (replaceable, see limitations) |
| Interfaces | FastAPI REST API (port 8000) and a Gradio dashboard (port 7860) |

## Quickstart

Needs Python 3.11 and [Ollama](https://ollama.com). Commands are for Linux/macOS; on Windows use the same
commands in PowerShell, but activate the environment with `.venv\Scripts\activate`.

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. One-time downloads (needs internet; everything after this runs offline)
python scripts/download_models.py          # embedding model -> models/all-MiniLM-L6-v2
ollama pull qwen2.5:7b-instruct
ollama create safety-qwen -f Modelfile

# 3. Index the PDFs in docs/ into data/chroma
python -m app.rag

# 4. Check everything, then start
python demo.py --check
python demo.py --ui        # dashboard at http://127.0.0.1:7860
python demo.py --api       # API at http://127.0.0.1:8000/docs
```

Add `--host 0.0.0.0` to make the UI or API reachable from other machines on the network.
Settings (model names, paths, confidence threshold) can be changed in a `.env` file; see `.env.example`.

### With Docker

Ollama runs on the host; the containers talk to it.

```bash
docker compose build
docker compose run --rm api python -m app.rag   # build the index once
docker compose up -d                            # API on :8000, dashboard on :7860
```

### Adding documents

Put more PDFs in `docs/` and run `python -m app.rag` again (use `--reset` after changing chunk settings).
`scripts/fetch_osha_docs.py --list` shows extra OSHA publications it can download and index during maintenance.

## API

| Method | Endpoint | Input | Returns |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | none | `{"status": "ok"}` |
| `GET` | `/ask?q=...` | question (3-1000 characters) | `answer`, `sources`, `citations` (valid / invalid), `unsupported_cfr` |
| `POST` | `/report` | `[{"missing": "helmet", "person": 0}]` (`missing` required) | `report`, `sources`, `unsupported_cfr` |
| `POST` | `/detect?report=false` | image file (form field `file`, max 10 MB) | `detections`, `violations` and, with `report=true`, the report |

If Ollama or a model file is missing, the API answers `503` with a message saying what to start or download.

## Evaluation

`python eval_rag.py` runs 20 questions from `data/eval_qa.json`: 10 that name the standard and 10
plain-language ones that do not. A retrieved chunk counts as relevant when its file name or its text contains
the expected standard number.

Retrieval results (top 4 chunks, 1,005 chunks indexed), measured on 24 Nov 2026:

| Question style | Hit@1 | Hit@4 | MRR |
| :--- | :---: | :---: | :---: |
| Names the standard (10) | 70% | 100% | 0.85 |
| Plain language (10) | 60% | 60% | 0.60 |
| **All (20)** | **65%** | **80%** | **0.73** |

The plain-language misses (hard hats, safety shoes, gloves) all landed on the right topic pages of the
OSHA 3151 PPE guide, but those pages do not print the standard number, so the answer cannot cite it.
Tagging each chunk with the standard its section belongs to is the next improvement.

The same script also scores the answers written by the local LLM (share with citations, share whose citations
all point to retrieved pages, share mentioning unsupported standard numbers). Those numbers need Ollama, so run
`python eval_rag.py` on your machine; use `--skip-answers` for retrieval only. Full results go to
`data/eval_results.json`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                      # unit tests: fake models, no GPU, Ollama or index needed
RUN_INTEGRATION=1 pytest    # also uses the real embedding model, index and (if running) Ollama
ruff check .                # code style
```

GitHub Actions runs the linter and unit tests on every push and pull request (`.github/workflows/ci.yml`).

## Project layout

```text
app/
  config.py      settings (all overridable with environment variables)
  rag.py         indexing, retrieval and cited answers
  agent.py       tool-calling incident-report agent
  vision.py      YOLO PPE detection and violation rules
  grounding.py   citation and standard-number checks
  llm.py         client for the local Ollama server
  main.py        FastAPI app
  ui.py          Gradio dashboard
scripts/         model download and OSHA document fetcher
tests/           unit and integration tests
eval_rag.py      retrieval and answer evaluation
demo.py          launcher: --check, --ui, --api
```

## Known limitations

- **The bundled PPE model is a placeholder.** `models/ppe.pt` is a YOLOv8n checkpoint trained for only 2 epochs
  from scratch on a public PPE dataset, so its detections are unreliable. Retrain on a public dataset and replace the
  file (or point `YOLO_MODEL_PATH` at your weights). The violation rules work with any detection model whose classes
  follow the `helmet` / `no_helmet` pattern, or that has a `person` class.
- **Photos only.** Live RTSP camera streams and tracking people between frames are not built yet.
- **OSHA (US) rules only.** Local regulations or site procedures can be added as PDFs in `docs/`.
- **The grounding checks catch invented standard numbers and wrong page citations, not every factual error.**
  Reports are drafts for a safety officer to review, not final decisions.
