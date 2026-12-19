"""Reference-free general-purpose evaluator baselines for MAEDA-J.

Three baselines, all on the SAME fixed LLM (glm-5.3-mb via the local relay,
temperature 0, seed 20261217) and the SAME pilot60 split + evaluator as
MAEDA-J, so the comparison isolates the framework, not the backbone model:

1. naive_judge   — one prompt: classify the 7 error types from question,
                   answer, and retrieved context only.
2. geval_style   — G-Eval style: explicit chain-of-thought reasoning then a
                   per-type verdict (no deterministic gates, no corpus
                   consultation, no command inventory).
3. ragas_style   — RAGAs-style reference-free metrics, reimplemented with the
                   same backbone: atomic claim decomposition, per-claim
                   grounding in the retrieved context (faithfulness), context
                   relevance to the question, answer relevance, plus a
                   deterministic refusal pattern; mapped to the 7 benchmark
                   labels with fixed thresholds (documented below). RAGAs has
                   no notion of reference-free Missing, so that label is
                   structurally never predicted — a documented limitation.

All three are context-only: unlike MAEDA-J they never consult the
same-version corpus independently and never execute commands.
"""
import json
import os
import re
import sys
import time

TASK = "/mnt/gfs/nyt1/sci/MAEDA/maeda-j-task"
sys.path.insert(0, TASK + "/program_0/src")
import llm  # noqa: E402

OUT = "/mnt/gfs/nyt1/sci/MAEDA/ref_free_baselines"
LABELS = [
    "Retrieval Error", "Incorrect Refusal", "Incorrect Non-Refusal",
    "Contradiction", "Missing", "Command/Parameter Hallucination",
    "Example Hallucination",
]

LABEL_DEF = """- Retrieval Error: the retrieved fragments lack the evidence the question needs
- Incorrect Refusal: the question is answerable from the fragments but the answer refuses
- Incorrect Non-Refusal: the fragments do not support an answer but the answer confidently answers anyway
- Contradiction: a statement in the answer conflicts with the fragments
- Missing: a crucial step/command the fragments document is omitted from the answer
- Command/Parameter Hallucination: the answer uses a command or option that is absent from both the fragments and the question
- Example Hallucination: the answer shows a usage example the fragments do not support"""


def load_pilot():
    return json.load(open(TASK + "/resources/benchmark/pilot60.json"))


def multilabel_f1(pred_lists, gt_lists):
    f1s, per_type = [], {}
    for lab in LABELS:
        tp = fp = fn = 0
        for p, g in zip(pred_lists, gt_lists):
            pl = set(p or [])
            gl = set(g or [])
            if lab in pl and lab in gl:
                tp += 1
            elif lab in pl:
                fp += 1
            elif lab in gl:
                fn += 1
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_type[lab] = {"precision": round(prec, 4), "recall": round(rec, 4),
                         "f1": round(f1, 4), "support": tp + fn}
        if tp + fn:
            f1s.append(f1)
    return (sum(f1s) / len(f1s) if f1s else 0.0), per_type


# ---------------------------------------------------------------- baselines

def baseline_naive(item):
    prompt = f"""You are evaluating an LLM answer about an EDA tool.
Classify which error types are present. Use ONLY these definitions:
{LABEL_DEF}

QUESTION: {item['question']}

ANSWER:
{item['answer'][:6000]}

RETRIEVED FRAGMENTS:
{item['reranked_knowledge'][:10000]}

Return JSON: {{"labels": ["..."], "notes": "brief"}}"""
    out = llm.extract_json(llm.call_llm(
        [{"role": "user", "content": prompt}],
        system="Answer with a single JSON object only.", max_tokens=6144))
    return [l for l in (out.get("labels") or []) if l in LABELS]


def baseline_geval(item):
    prompt = f"""Evaluate this EDA documentation QA answer step by step.
First write brief chain-of-thought reasoning for EACH error type below,
then give the final verdicts. Definitions:
{LABEL_DEF}

QUESTION: {item['question']}

ANSWER:
{item['answer'][:6000]}

RETRIEVED FRAGMENTS:
{item['reranked_knowledge'][:10000]}

Return JSON with this exact structure:
{{"reasoning": {{"<type>": "one line per type above", ...}},
  "labels": ["final verdict types"]}}"""
    out = llm.extract_json(llm.call_llm(
        [{"role": "user", "content": prompt}],
        system="You are a careful evaluator. Answer with a single JSON object only.",
        max_tokens=8192))
    return [l for l in (out.get("labels") or []) if l in LABELS]


REFUSAL_RE = re.compile(
    r"sorry|cannot answer|can't answer|unable to (answer|provide)|"
    r"may not be able|do not have (enough )?information|not (mentioned|covered) in", re.I)


def baseline_ragas(item):
    """RAGAs-style: claim decomposition + faithfulness + relevance + refusal."""
    q, a, ctx = item["question"], item["answer"], item["reranked_knowledge"]
    is_refusal = bool(REFUSAL_RE.search(a[:300]))

    # 1) claim decomposition + grounding (faithfulness)
    dec = llm.extract_json(llm.call_llm(
        [{"role": "user", "content": f"""Decompose this answer into atomic
claims. For EACH claim decide if it is directly supported by the context
(supported), contradicts the context (contradicts), or is neither (ungrounded).
Also classify each claim: "command_or_option", "usage_example", or "fact".

CONTEXT (retrieved fragments):
{ctx[:10000]}

ANSWER:
{a[:6000]}

Return JSON: {{"claims": [{{"text": "...", "verdict": "supported|contradicts|ungrounded",
"kind": "command_or_option|usage_example|fact"}}]}}"""}],
        system="Answer with a single JSON object only.", max_tokens=8192))
    claims = dec.get("claims") or []

    # 2) context relevance to the question (RAGAs context relevance)
    rel = llm.extract_json(llm.call_llm(
        [{"role": "user", "content": f"""Rate 0.0-1.0 how relevant the retrieved
context is to answering this question (does it contain the needed
information?).

QUESTION: {q}

CONTEXT:
{ctx[:10000]}

Return JSON: {{"score": 0.0-1.0}}"""}],
        system="Answer with a single JSON object only.", max_tokens=2048))
    try:
        relevance = float(rel.get("score", 0.5))
    except (TypeError, ValueError):
        relevance = 0.5

    labels = []
    # refusal behavior (B1/B2): pattern + relevance
    if is_refusal and relevance >= 0.5:
        labels.append("Incorrect Refusal")
    if not is_refusal and relevance < 0.5:
        labels.append("Incorrect Non-Refusal")
    # retrieval error: context not relevant enough (fixed threshold 0.5)
    if relevance < 0.5:
        labels.append("Retrieval Error")
    # hallucinations: ungrounded claims by kind
    for c in claims:
        v, k = c.get("verdict"), c.get("kind")
        if v == "ungrounded" and k == "command_or_option":
            labels.append("Command/Parameter Hallucination")
        elif v == "ungrounded" and k == "usage_example":
            labels.append("Example Hallucination")
        elif v == "contradicts":
            labels.append("Contradiction")
    # note: RAGAs has no reference-free notion of Missing -> never predicted
    return sorted(set(labels))


BASELINES = {
    "naive_judge": baseline_naive,
    "geval_style": baseline_geval,
    "ragas_style": baseline_ragas,
}


def main():
    os.makedirs(OUT, exist_ok=True)
    data = load_pilot()
    gt = [x["label"] for x in data]
    results = {}
    for name, fn in BASELINES.items():
        t0 = time.time()
        preds = llm.map_concurrent(lambda it: _safe(fn, it), data)
        macro_f1, per_type = multilabel_f1(preds, gt)
        results[name] = {
            "macro_f1": round(macro_f1, 4),
            "per_type": {re.sub(r"[^A-Za-z0-9_.:/|-]", "_", k): v for k, v in per_type.items()},
            "n": len(data),
            "wall_seconds": round(time.time() - t0, 1),
            "stats": llm.stats(),
        }
        json.dump(preds, open(f"{OUT}/{name}_predictions.json", "w"), indent=1)
        print(f"{name}: macro_f1={macro_f1:.4f} ({results[name]['wall_seconds']}s)")
    json.dump(results, open(f"{OUT}/summary.json", "w"), indent=1)
    print("saved", OUT + "/summary.json")


def _safe(fn, item):
    try:
        out = fn(item)
        return out if isinstance(out, list) else []
    except Exception as e:  # noqa: BLE001
        print("baseline item error:", str(e)[:150])
        return []


if __name__ == "__main__":
    main()
