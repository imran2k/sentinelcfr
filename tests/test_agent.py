import json

from app import agent
from tests.fakes import FakeMessage, FakeToolCall, fake_completion

RULE_TEXT = "(a) Each affected employee shall wear a protective helmet. 29 CFR 1910.135"


def fake_retrieve(query, k=4):
    return [(RULE_TEXT, {"source": "29_CFR_1910.135_head_protection.pdf", "page": 1})]


def test_empty_list_needs_no_llm(monkeypatch):
    monkeypatch.setattr(agent.llm, "chat", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("LLM called")))
    assert agent.write_report([])["report"] == "No violations detected."


def test_tool_loop_searches_then_reports(monkeypatch):
    replies = iter([
        FakeMessage(tool_calls=[FakeToolCall("call-1", "search_rules", json.dumps({"query": "helmet"}))]),
        FakeMessage(content="Violation: helmet missing. Regulation: 29 CFR 1910.135 "
                            "[29_CFR_1910.135_head_protection.pdf p.1]"),
    ])
    sent = []

    def fake_chat(messages, **kwargs):
        sent.append(list(messages))
        return fake_completion(next(replies))

    monkeypatch.setattr(agent.llm, "chat", fake_chat)
    monkeypatch.setattr(agent.rag, "retrieve", fake_retrieve)

    result = agent.write_report([{"person": 0, "missing": "helmet"}])

    assert "1910.135" in result["report"]
    assert result["unsupported_cfr"] == []
    assert result["sources"] == [{"source": "29_CFR_1910.135_head_protection.pdf", "page": 1}]
    tool_reply = sent[1][-1]
    assert tool_reply["role"] == "tool" and "protective helmet" in tool_reply["content"]


def test_report_flags_invented_standard(monkeypatch):
    replies = iter([
        FakeMessage(tool_calls=[FakeToolCall("call-1", "search_rules", '{"query": "vest"}')]),
        FakeMessage(content="High-visibility vests are required by 29 CFR 1926.201."),
    ])
    monkeypatch.setattr(agent.llm, "chat", lambda messages, **kw: fake_completion(next(replies)))
    monkeypatch.setattr(agent.rag, "retrieve", fake_retrieve)

    assert agent.write_report([{"missing": "vest"}])["unsupported_cfr"] == ["1926.201"]


def test_bad_tool_arguments_do_not_crash(monkeypatch):
    replies = iter([
        FakeMessage(tool_calls=[FakeToolCall("call-1", "search_rules", "not json")]),
        FakeMessage(content="No rule found in the local index."),
    ])
    monkeypatch.setattr(agent.llm, "chat", lambda messages, **kw: fake_completion(next(replies)))
    assert agent.write_report([{"missing": "helmet"}])["report"] == "No rule found in the local index."
