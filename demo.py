"""
SentinelCFR launcher.

    python demo.py --check   run a health check and exit
    python demo.py --ui      start the Gradio dashboard (port 7860)
    python demo.py --api     start the REST API (port 8000)
"""
import argparse
import sys


def run_diagnostics() -> None:
    """Check each part of the system and say exactly what is missing."""
    from app import config, llm, rag

    problems = 0
    print("SentinelCFR health check\n")

    try:
        rag.get_embedder()
        print(f"[OK]   Embedding model loaded from {config.EMBEDDING_MODEL_DIR}")
    except Exception as err:
        problems += 1
        print(f"[FAIL] Embedding model: {err}")

    try:
        count = rag.get_collection().count()
        status = "[OK]  " if count else "[WARN]"
        hint = "" if count else " -> run `python -m app.rag` to index docs/"
        print(f"{status} Vector index: {count} chunks{hint}")
    except Exception as err:
        problems += 1
        print(f"[FAIL] Vector index: {err}")

    if config.YOLO_MODEL_PATH.is_file():
        print(f"[OK]   PPE model found at {config.YOLO_MODEL_PATH}")
    else:
        print(f"[WARN] PPE model not found at {config.YOLO_MODEL_PATH} (photo checks will not work)")

    try:
        names = [m.id for m in llm.get_client().models.list().data]
        print(f"[OK]   Ollama reachable at {config.LLM_BASE_URL}")
        wanted = [config.LLM_MODEL, config.LLM_FALLBACK_MODEL]
        found = [w for w in wanted if any(name.startswith(w) for name in names)]
        if found:
            print(f"[OK]   LLM model available: {found[0]}")
        else:
            print(f"[WARN] Neither {wanted[0]} nor {wanted[1]} is installed. "
                  "Run `ollama create safety-qwen -f Modelfile`")
    except Exception as err:
        print(f"[WARN] Ollama not reachable at {config.LLM_BASE_URL}: {err}")

    print("\nAll required parts are working." if not problems else f"\n{problems} required part(s) failed.")
    sys.exit(1 if problems else 0)


def run_ui(host: str, port: int) -> None:
    from app.ui import demo

    demo.launch(server_name=host, server_port=port)


def run_api(host: str, port: int) -> None:
    import uvicorn

    uvicorn.run("app.main:app", host=host, port=port)


def main() -> None:
    parser = argparse.ArgumentParser(description="SentinelCFR launcher")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="run a health check and exit")
    mode.add_argument("--ui", action="store_true", help="start the Gradio dashboard (default port 7860)")
    mode.add_argument("--api", action="store_true", help="start the REST API (default port 8000)")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0 = whole network)")
    parser.add_argument("--port", type=int, default=None, help="port (default 7860 for --ui, 8000 for --api)")
    args = parser.parse_args()

    if args.check:
        run_diagnostics()
    elif args.ui:
        run_ui(args.host, args.port or 7860)
    elif args.api:
        run_api(args.host, args.port or 8000)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
