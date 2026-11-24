"""
SentinelCFR REST API.

Endpoints:
    GET  /health  - is the service up?
    GET  /ask     - question about OSHA rules -> cited answer
    POST /report  - list of violations -> incident report
    POST /detect  - site photo -> PPE detections and violations (optionally a report too)

Everything runs locally: the vector database on disk and the LLM on the local Ollama server.
"""
import io
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from openai import APIConnectionError
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from app import agent, config, rag, vision

app = FastAPI(
    title="SentinelCFR",
    description="Offline industrial safety assistant: OSHA rule Q&A, PPE detection and incident reports.",
    version="1.1.0",
)


class Violation(BaseModel):
    missing: str = Field(..., min_length=1, description="PPE item that is missing", examples=["helmet"])
    person: int | None = Field(None, ge=0, description="Index of the worker in the image, if known")
    box: list[float] | None = Field(None, min_length=4, max_length=4, description="[x1, y1, x2, y2] in pixels")
    confidence: float | None = Field(None, ge=0, le=1, description="Detector confidence")


# A missing model file or a stopped Ollama server is a "service unavailable" problem, not a crash.
@app.exception_handler(FileNotFoundError)
def missing_file(_: Request, err: FileNotFoundError):
    return JSONResponse(status_code=503, content={"detail": str(err)})


@app.exception_handler(APIConnectionError)
def llm_unreachable(_: Request, err: APIConnectionError):
    detail = f"The local LLM server at {config.LLM_BASE_URL} is not reachable. Is Ollama running?"
    return JSONResponse(status_code=503, content={"detail": detail})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ask")
def ask(q: Annotated[str, Query(min_length=3, max_length=1000, description="Safety or regulatory question")]):
    return rag.ask(q)


@app.post("/report")
def report(violations: list[Violation]):
    return agent.write_report([v.model_dump(exclude_none=True) for v in violations])


@app.post("/detect")
def detect(
    file: Annotated[UploadFile, File(description="Site photo (JPEG or PNG)")],
    report: bool = False,
):
    data = file.file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Image is larger than {config.MAX_UPLOAD_MB:g} MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The upload is not a readable image.") from None

    result = vision.inspect_image(image.convert("RGB"))
    if report:
        result["report"] = agent.write_report(result["violations"])
    return result
