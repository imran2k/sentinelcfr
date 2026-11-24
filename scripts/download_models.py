"""
Download the sentence-embedding model once (needs internet).

After this, SentinelCFR runs fully offline. Run from the project root:

    python scripts/download_models.py
"""
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"  # this script is the one place that is allowed to download

from huggingface_hub import snapshot_download  # noqa: E402  (must come after the line above)

ROOT_DIR = Path(__file__).resolve().parent.parent
TARGET = Path(os.getenv("EMBEDDING_MODEL_DIR", ROOT_DIR / "models" / "all-MiniLM-L6-v2"))
REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"


def main() -> None:
    if (TARGET / "model.safetensors").exists():
        print(f"Embedding model already present at {TARGET}")
        return
    print(f"Downloading {REPO_ID} to {TARGET} ...")
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=TARGET,
        # Only what sentence-transformers needs; skips the ONNX/OpenVINO copies.
        allow_patterns=["*.json", "*.txt", "model.safetensors", "1_Pooling/*", "2_Normalize/*"],
    )
    print("Done.")


if __name__ == "__main__":
    main()
