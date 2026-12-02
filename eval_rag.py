"""
Measure how well SentinelCFR finds and cites the right OSHA rules.

    python eval_rag.py                 # retrieval + answer checks (needs Ollama)
    python eval_rag.py --skip-answers  # retrieval only (no LLM needed)

Questions live in data/eval_qa.json. Each has the standard that should be found and a style:
    "named"        the question names the standard (easy: the number itself helps the search)
    "paraphrased"  plain-language question with no standard number (closer to real use)

Retrieval metrics (per style and overall):
    hit@1, hit@k  share of questions where a top-1 / top-k chunk contains the expected standard,
                  either in its file name or in its text
    MRR           mean reciprocal rank of the first relevant chunk (1.0 = always first)

Answer metrics (questions answered by the local LLM):
    cited          share of answers with at least one [file p.N] citation
    valid_cites    share of answers whose every citation points at a retrieved page
    unsupported    share of answers that mention a standard number missing from the retrieved text
"""
import argparse
import json
from datetime import date
from pathlib import Path

from app import config, grounding, rag

ROOT_DIR = Path(__file__).resolve().parent
QA_FILE = ROOT_DIR / "data" / "eval_qa.json"
RESULTS_FILE = ROOT_DIR / "data" / "eval_results.json"


def first_relevant_rank(expected: str, hits: list[tuple[str, dict]]) -> int | None:
    """1-based rank of the first chunk that contains the expected standard, or None."""
    for rank, (text, meta) in enumerate(hits, start=1):
        if expected in grounding.cfr_numbers(meta["source"]) or expected in grounding.cfr_numbers(text):
            return rank
    return None


def summarise(rows: list[dict], k: int) -> dict:
    n = len(rows)
    ranks = [r["rank"] for r in rows]
    return {
        "questions": n,
        "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
        f"hit@{k}": round(sum(r is not None for r in ranks) / n, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
    }


def evaluate(k: int, skip_answers: bool) -> dict:
    questions = json.loads(QA_FILE.read_text(encoding="utf-8"))

    retrieval = []
    for item in questions:
        hits = rag.retrieve(item["query"], k=k)
        retrieval.append({
            "query": item["query"],
            "style": item.get("style", "named"),
            "expected_standard": item["expected_standard"],
            "rank": first_relevant_rank(item["expected_standard"], hits),
            "retrieved": [f"{m['source']} p.{m['page']}" for _, m in hits],
        })

    styles = sorted({r["style"] for r in retrieval})
    summary = {
        "date": date.today().isoformat(),
        "embedding_model": config.EMBEDDING_MODEL_DIR.name,
        "chunks_indexed": rag.get_collection().count(),
        "k": k,
        "retrieval": {"overall": summarise(retrieval, k),
                      **{s: summarise([r for r in retrieval if r["style"] == s], k) for s in styles}},
        "answers": None,
    }

    answers = []
    if not skip_answers:
        for item in questions:
            result = rag.ask(item["query"])
            cites = result["citations"]
            answers.append({
                "query": item["query"],
                "answer": result["answer"],
                "cited": bool(cites["valid"] or cites["invalid"]),
                "all_cites_valid": bool(cites["valid"]) and not cites["invalid"],
                "unsupported_cfr": result["unsupported_cfr"],
            })
        n = len(answers)
        summary["answers"] = {
            "llm_model": config.LLM_MODEL,
            "questions": n,
            "cited": round(sum(a["cited"] for a in answers) / n, 3),
            "valid_cites": round(sum(a["all_cites_valid"] for a in answers) / n, 3),
            "unsupported": round(sum(bool(a["unsupported_cfr"]) for a in answers) / n, 3),
        }

    RESULTS_FILE.write_text(json.dumps({**summary, "retrieval_details": retrieval, "answer_details": answers},
                                       indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SentinelCFR retrieval and answers.")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="chunks retrieved per question")
    parser.add_argument("--skip-answers", action="store_true", help="only test retrieval (no LLM needed)")
    args = parser.parse_args()
    result = evaluate(args.k, args.skip_answers)
    print(json.dumps({key: result[key] for key in ("retrieval", "answers")}, indent=2))
    print(f"Details saved to {RESULTS_FILE}")
