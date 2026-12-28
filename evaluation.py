"""Repeatable 20-question evaluation of two prompt styles."""
from pathlib import Path
from dataclasses import asdict
import argparse
import json
import re
import pandas as pd
from data_loader import demo_files, load_documents
from rag_engine import RAGAssistant, Settings, support_ratio, language_model

BASE = Path(__file__).resolve().parent

def gold_match(answer, groups, forbidden=(), exact_aliases=()):
    # Each group represents alternative accepted phrases for one required concept.
    if any(re.search(r"(?<![\w])" + re.escape(word.lower()) + r"(?![\w])",
                     answer.lower()) for word in forbidden):
        return False
    if answer.strip().lower().rstrip(".") in exact_aliases:
        return True
    return all(any(re.search(r"(?<![\w])" + re.escape(word.lower()) + r"(?![\w])",
                             answer.lower()) for word in group) for group in groups)

def run_evaluation(assistant, modes=("Zero-shot", "Few-shot"), callback=None, settings=None):
    cases = json.loads((BASE / "tests/questions.json").read_text())
    rows = []
    language_model()  # Warm model before accuracy/time comparison.
    total = len(cases) * len(modes)
    for mode in modes:
        for case in cases:
            cfg = Settings(**asdict(settings or Settings()))
            cfg.prompt = mode
            result = assistant.ask(case["question"], cfg)
            in_scope = case["source"] is not None
            cited = [s for s in result.sources if s.get("cited")]
            correct = (not result.refused and gold_match(result.raw_answer, case["keywords"], case.get("forbidden", []), case.get("exact_aliases", []))
                       and any(s["source"] == case["source"] for s in cited)) if in_scope else result.refused
            retrieved = any(s["source"] == case["source"] for s in result.sources) if in_scope else None
            # Proxy only: checks a cited passage contains most answer content words.
            faithfulness = max((support_ratio(result.raw_answer, s["text"]) for s in cited), default=None)
            rows.append({
                "id": case["id"], "prompt": mode, "question": case["question"],
                "expected": case["expected"], "expected_source": case["source"] or "",
                "answer": result.answer, "raw_model_answer": result.raw_answer,
                "cited_source": "; ".join(s["source"] + " / " + s["section"] for s in cited),
                "in_scope": in_scope, "refused": result.refused, "correct": bool(correct),
                "retrieved_expected_source": retrieved, "faithfulness_proxy": faithfulness,
                "guard_rejected_generation": result.verification == "Generated answer failed the evidence check",
                "top_similarity": round(result.top_score, 4),
                "response_seconds": round(result.response_time, 4),
                "input_tokens": result.prompt_tokens, "output_tokens": result.output_tokens,
                "model_called": result.model_called, "verification": result.verification,
            })
            if callback:
                callback(len(rows), total)
    return pd.DataFrame(rows)

def summarize(df):
    rows = []
    for mode, part in df.groupby("prompt", sort=False):
        inside, outside = part[part.in_scope], part[~part.in_scope]
        answered = part[~part.refused]
        rows.append({
            "Prompt": mode, "Questions": len(part),
            "Accuracy (%)": round(100 * part.correct.mean(), 1),
            "In-scope accuracy (%)": round(100 * inside.correct.mean(), 1),
            "Refusal accuracy (%)": round(100 * outside.refused.mean(), 1),
            "Retrieval recall@k (%)": round(100 * inside.retrieved_expected_source.astype(float).mean(), 1),
            "Faithfulness proxy (%)": round(100 * answered.faithfulness_proxy.mean(), 1) if len(answered) else None,
            "Guard-rejected outputs": int(part.guard_rejected_generation.sum()),
            "Avg response (s)": round(part.response_seconds.mean(), 3),
        })
    return pd.DataFrame(rows)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(BASE / "outputs"))
    args = parser.parse_args()
    chunks, errors = load_documents(demo_files())
    if errors:
        raise RuntimeError(errors)
    assistant = RAGAssistant(chunks)
    df = run_evaluation(assistant, callback=lambda i,n: print(f"Completed {i}/{n}", flush=True))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    df.to_csv(output / "evaluation_details.csv", index=False)
    summary = summarize(df)
    summary.to_csv(output / "evaluation_summary.csv", index=False)
    print(summary.to_string(index=False))
