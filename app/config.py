"""
Central settings for SentinelCFR.

Every value can be overridden with an environment variable or a `.env` file in the
project root, so the same code runs on a laptop, in Docker, or on a site server.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# Keep Hugging Face and Chroma offline at runtime: nothing is downloaded and no telemetry is sent.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# Files and folders
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT_DIR / "docs"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT_DIR / "data" / "chroma"))
EMBEDDING_MODEL_DIR = Path(os.getenv("EMBEDDING_MODEL_DIR", ROOT_DIR / "models" / "all-MiniLM-L6-v2"))
YOLO_MODEL_PATH = Path(os.getenv("YOLO_MODEL_PATH", ROOT_DIR / "models" / "ppe.pt"))

# Local LLM served by Ollama through its OpenAI-compatible API
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")  # Ollama ignores the key, but the client needs one
LLM_MODEL = os.getenv("LLM_MODEL", "safety-qwen")
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "qwen2.5:7b-instruct")

# Retrieval
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))  # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))  # characters shared by neighbouring chunks
TOP_K = int(os.getenv("TOP_K", "4"))  # chunks given to the LLM per question

# Vision
DETECTION_CONFIDENCE = float(os.getenv("DETECTION_CONFIDENCE", "0.35"))
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
