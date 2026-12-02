"""
Compliance agent: turns a list of PPE violations into an incident report.

The local LLM decides what to look up and calls the `search_rules` tool, which searches only
the local document index. The loop ends when the model answers without asking for a tool.
The finished report is then checked: any standard number it mentions that the retrieved text
does not contain is returned in `unsupported_cfr`, so a reviewer can spot it.
"""
import json

from app import grounding, llm, rag

TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_rules",
        "description": "Search the local OSHA documents for the rules about a safety topic.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look up, e.g. 'hard hat requirements'"}},
            "required": ["query"],
        },
    },
}]

# Extra search words per PPE item. Every standard listed here is covered by a document in docs/
# (1910.138 hand protection is covered inside the OSHA 3151 PPE guide).
QUERY_HINTS = {
    "helmet": "head protection hard hat 29 CFR 1910.135 1926.100",
    "head": "head protection hard hat 29 CFR 1910.135 1926.100",
    "goggle": "eye and face protection 29 CFR 1910.133",
    "glasses": "eye and face protection 29 CFR 1910.133",
    "eye": "eye and face protection 29 CFR 1910.133",
    "shoe": "foot protection safety shoes 29 CFR 1910.136",
    "boot": "foot protection safety shoes 29 CFR 1910.136",
    "footwear": "foot protection safety shoes 29 CFR 1910.136",
    "glove": "hand protection gloves 29 CFR 1910.138",
    "hand": "hand protection gloves 29 CFR 1910.138",
    "mask": "respiratory protection respirator 29 CFR 1910.134",
    "respirator": "respiratory protection respirator 29 CFR 1910.134",
    "vest": "personal protective equipment hazard assessment 29 CFR 1910.132",
}

SYSTEM_PROMPT = (
    "You are SentinelCFR, an offline industrial safety compliance agent. "
    "For each reported violation, call search_rules to find the relevant rule in the local documents, "
    "then write a markdown incident report.\n\n"
    "Rules:\n"
    "1. Quote only standard numbers that appear in the search results, and cite sources as [file p.N].\n"
    "2. Explain in plain words why the violation is dangerous for the worker.\n"
    "3. If the search results do not cover a violation, say that the document is not in the local index. "
    "Never invent standard numbers or citations.\n\n"
    "For each violation write these sections:\n"
    "- **Violation**\n"
    "- **Applicable Regulation**\n"
    "- **Source Citation**\n"
    "- **Hazard and Corrective Action**\n\n"
    "If the list is empty, state that no violations were detected."
)


def search_rules(query: str, k: int = 3) -> list[dict]:
    """The agent's only tool: search the local index, with PPE-specific search words added."""
    hints = [hint for keyword, hint in QUERY_HINTS.items() if keyword in query.lower()]
    search_text = " ".join([query, *dict.fromkeys(hints)])
    return [
        {"text": text[:600], "source": meta["source"], "page": meta["page"]}
        for text, meta in rag.retrieve(search_text, k)
    ]


def write_report(violations: list[dict], max_steps: int = 6) -> dict:
    """Run the tool-calling loop and return the report plus its grounding checks."""
    if not violations:
        return {"report": "No violations detected.", "sources": [], "unsupported_cfr": []}

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Violations detected: " + json.dumps(violations)},
    ]
    retrieved: list[dict] = []

    for _ in range(max_steps):
        message = llm.chat(messages, tools=TOOLS, temperature=0).choices[0].message

        assistant_turn = {"role": "assistant", "content": message.content or ""}
        if message.tool_calls:
            assistant_turn["tool_calls"] = [call.model_dump() for call in message.tool_calls]
        messages.append(assistant_turn)

        if not message.tool_calls:  # the model has finished writing
            report = message.content or "No report was produced."
            source_texts = [r["text"] for r in retrieved] + [r["source"] for r in retrieved]
            sources = list({(r["source"], r["page"]): {"source": r["source"], "page": r["page"]}
                            for r in retrieved}.values())
            return {
                "report": report,
                "sources": sources,
                "unsupported_cfr": grounding.unsupported_cfr_numbers(report, source_texts),
            }

        for call in message.tool_calls:
            try:
                query = str(json.loads(call.function.arguments or "{}").get("query", "")).strip()
            except (json.JSONDecodeError, AttributeError):
                query = ""
            if call.function.name != "search_rules" or not query:
                result = {"error": "Call search_rules with a non-empty 'query' string."}
            else:
                result = search_rules(query)
                retrieved.extend(result)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

    return {
        "report": f"Stopped: the agent used all {max_steps} steps without finishing the report.",
        "sources": [],
        "unsupported_cfr": [],
    }

