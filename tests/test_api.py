import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main

client = TestClient(main.app)


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def fake_report(monkeypatch):
    calls = []

    def write_report(violations):
        calls.append(violations)
        return {"report": f"{len(violations)} violation(s)", "sources": [], "unsupported_cfr": []}

    monkeypatch.setattr(main.agent, "write_report", write_report)
    return calls


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_and_sources(monkeypatch):
    monkeypatch.setattr(main.rag, "ask", lambda q: {"answer": "Wear a helmet.", "sources": [],
                                                    "citations": {"valid": [], "invalid": []},
                                                    "unsupported_cfr": []})
    response = client.get("/ask", params={"q": "head protection"})
    assert response.status_code == 200 and response.json()["answer"] == "Wear a helmet."


def test_ask_rejects_empty_question():
    assert client.get("/ask", params={"q": ""}).status_code == 422


def test_report_requires_missing_field(fake_report):
    assert client.post("/report", json=[{"person": 0}]).status_code == 422
    assert fake_report == []


def test_report_does_not_invent_fields(fake_report):
    response = client.post("/report", json=[{"missing": "helmet"}])
    assert response.status_code == 200
    assert fake_report == [[{"missing": "helmet"}]]  # no made-up person, box or confidence


def test_detect_rejects_non_images():
    response = client.post("/detect", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_detect_returns_violations_and_optional_report(monkeypatch, fake_report):
    found = {"detections": [{"label": "no_helmet", "confidence": 0.8, "box": [1, 1, 9, 9]}],
             "violations": [{"person": None, "missing": "helmet", "box": [1, 1, 9, 9], "confidence": 0.8}]}
    monkeypatch.setattr(main.vision, "inspect_image", lambda image: dict(found))

    plain = client.post("/detect", files={"file": ("site.png", png_bytes(), "image/png")}).json()
    assert plain["violations"][0]["missing"] == "helmet" and "report" not in plain

    with_report = client.post("/detect?report=true", files={"file": ("site.png", png_bytes(), "image/png")}).json()
    assert with_report["report"]["report"] == "1 violation(s)"


def test_missing_model_is_503_not_500(monkeypatch):
    def no_model(image):
        raise FileNotFoundError("PPE model not found")

    monkeypatch.setattr(main.vision, "inspect_image", no_model)
    response = client.post("/detect", files={"file": ("site.png", png_bytes(), "image/png")})
    assert response.status_code == 503 and "not found" in response.json()["detail"]
