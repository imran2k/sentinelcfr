import pytest

from app import rag
from tests.fakes import FakeMessage, fake_completion


def test_split_into_chunks_overlaps():
    chunks = rag.split_into_chunks("abcdefghij", size=4, overlap=2)
    assert chunks[:3] == ["abcd", "cdef", "efgh"]


def test_ask_adds_grounding_checks(monkeypatch):
    hits = [("Each affected employee shall wear a protective helmet.",
             {"source": "29_CFR_1910.135_head_protection.pdf", "page": 1})]
    monkeypatch.setattr(rag, "retrieve", lambda q, k=4: hits)
    answer = ("Helmets are required by 29 CFR 1910.135 [29_CFR_1910.135_head_protection.pdf p.1] "
              "and 29 CFR 1926.201 [OSHA9999.pdf p.4].")
    monkeypatch.setattr(rag.llm, "chat", lambda messages, **kw: fake_completion(FakeMessage(content=answer)))

    result = rag.ask("Do I need a helmet?")

    assert result["unsupported_cfr"] == ["1926.201"]
    assert result["citations"] == {"valid": ["29_CFR_1910.135_head_protection.pdf p.1"],
                                   "invalid": ["OSHA9999.pdf p.4"]}


def test_ask_without_index_says_so(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda q, k=4: [])
    assert "No safety documents are indexed" in rag.ask("anything")["answer"]


# ------------------------------------------------- integration (real model + index)

@pytest.mark.integration
def test_retrieves_head_protection_standard():
    sources = [meta["source"] for _, meta in rag.retrieve("head protection", k=5)]
    assert any("1910.135" in s or "1926.100" in s for s in sources), sources


@pytest.mark.integration
def test_retrieves_confined_space_standard():
    sources = [meta["source"] for _, meta in rag.retrieve("permit-required confined spaces", k=5)]
    assert any("1910.146" in s for s in sources), sources


@pytest.mark.integration
def test_answer_from_local_llm():
    from openai import APIConnectionError

    try:
        result = rag.ask("Which standard covers head protection?")
    except APIConnectionError:
        pytest.skip("Ollama is not running")
    assert result["answer"].strip() and result["sources"]
