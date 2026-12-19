"""Option B: full (diagnosis + repair) comparison for the reference-free baselines.

Extends naive_judge and geval_style with the generic-repair cell of the
journal's 2x2 design:
  - generic rewrite prompt, retrieved fragments as reference (context-only);
  - "keep the original answer" option (model-level, same as all four cells);
  - up to 3 revision rounds with the baseline's OWN judge for re-diagnosis;
  - NO type-specific strategies, NO same-version corpus re-retrieval,
    NO strict-subset revert guard, NO execution evidence (MAEDA-J's
    contributions, deliberately absent here).

The offline before/after scoring reuses the control bundle's judge module
(same prompts, same LLM, same temperature) for fairness. Also runs the two
baselines' diagnosis on the Yosys split for the tool-transfer comparison.
"""
import json
import os
import sys
import time

TASK = "/mnt/gfs/nyt1/sci/MAEDA/maeda-j-task"
CTRL = ("/mnt/gfs/nyt1/sci/auto-sci/results/maeda-j-task/claude/20261217_101741/"
        "ablations/variants/control_best/task_bundle/program_0/src")
sys.path.insert(0, TASK + "/program_0/src")
sys.path.insert(0, CTRL)
import llm  # noqa: E402
import judge as ctrl_judge  # noqa: E402  (control bundle's offline judge)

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
        per_type[lab] = round(f1, 4)
        if tp + fn:
            f1s.append(f1)
    return (sum(f1s) / len(f1s) if f1s else 0.0), per_type


def diagnose(item, mode):
    if mode == "naive_judge":
        prompt = f"""You are evaluating an LLM answer about an EDA tool.
Classify which error types are present. Use ONLY these definitions:
{LABEL_DEF}

QUESTION: {item['question']}

ANSWER:
{item['answer'][:6000]}

RETRIEVED FRAGMENTS:
{item['reranked_knowledge'][:10000]}

Return JSON: {{"labels": ["..."], "notes": "brief"}}"""
    else:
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
        system="Answer with a single JSON object only.", max_tokens=8192))
    return [l for l in (out.get("labels") or []) if l in LABELS]


def generic_repair(item, answer):
    prompt = f"""You are repairing an LLM answer about an EDA tool.
Rewrite the answer so it is correct and complete according to the fragments
below. If the original answer is already correct, keep it unchanged.

QUESTION: {item['question']}

CURRENT ANSWER:
{answer[:6000]}

RETRIEVED FRAGMENTS:
{item['reranked_knowledge'][:12000]}

Return JSON: {{"revised_answer": "...", "changed": true/false}}"""
    out = llm.extract_json(llm.call_llm(
        [{"role": "user", "content": prompt}],
        system="You are an expert EDA documentation assistant. "
               "Answer with a single JSON object only.", max_tokens=8192))
    rev = out.get("revised_answer") or answer
    return rev if rev.strip() else answer


def repair_loop(item, mode, max_rounds=3):
    answer = item["answer"]
    labels = diagnose(item, mode)
    rounds = 0
    for rnd in range(1, max_rounds + 1):
        if not labels:
            break
        rounds = rnd
        new = generic_repair(item, answer)
        if not new.strip() or new.strip() == answer.strip():
            break
        answer = new
        probe = dict(item)
        probe["answer"] = answer
        labels = diagnose(probe, mode)
    return answer, rounds


def _correct(j):
    return isinstance(j, dict) and bool(j.get("correct"))


def run_repair_comparison():
    data = json.load(open(TASK + "/resources/benchmark/pilot60.json"))
    results = {}
    for mode in ("naive_judge", "geval_style"):
        t0 = time.time()

        def one(item):
            try:
                return repair_loop(item, mode)
            except Exception:  # noqa: BLE001
                return item["answer"], 0

        repaired = llm.map_concurrent(one, data)
        revised_map = {item["query_id"]: ans
                       for item, (ans, _) in zip(data, repaired)}
        rounds = [r for _, r in repaired]

        def _judge(item, ans):
            try:
                return ctrl_judge.judge_item(item["question"], ans,
                                              item.get("gt_answer_points", []))
            except Exception:  # noqa: BLE001
                return {"correct": False, "coverage": 0.0}

        before = dict(llm.map_concurrent(
            lambda x: (x["query_id"], _judge(x, x["answer"])), data))
        after = dict(llm.map_concurrent(
            lambda x: (x["query_id"], _judge(x, revised_map[x["query_id"]])), data))
        n = len(data)
        fixed = sum(1 for x in data
                    if not _correct(before[x["query_id"]]) and _correct(after[x["query_id"]]))
        broken = sum(1 for x in data
                     if _correct(before[x["query_id"]]) and not _correct(after[x["query_id"]]))
        nrb = sum(1 for j in before.values() if _correct(j))
        results[mode] = {
            "net_improvement": round((fixed - broken) / n, 4),
            "fixed": fixed, "broken": broken,
            "n_right_before": nrb,
            "n_right_after": sum(1 for j in after.values() if _correct(j)),
            "misfix_rate": round(broken / nrb, 4) if nrb else 0.0,
            "mean_rounds": round(sum(rounds) / n, 2),
            "wall_seconds": round(time.time() - t0, 1),
        }
        json.dump(revised_map, open(f"{OUT}/{mode}_repaired.json", "w"), indent=1)
        print(f"{mode} repair: net={results[mode]['net_improvement']} "
              f"fixed={fixed} broken={broken} misfix={results[mode]['misfix_rate']} "
              f"rounds={results[mode]['mean_rounds']} ({results[mode]['wall_seconds']}s)")
    return results


def run_yosys_transfer():
    yosys = json.load(open(TASK + "/resources/benchmark/maeda-yosys-100.json"))
    yosys = [dict(x, reranked_knowledge=x.get("reranked_knowledge", "")) for x in yosys]
    gt = [x["label"] for x in yosys]
    out = {}
    for mode in ("naive_judge", "geval_style"):
        def one(item):
            try:
                return diagnose(item, mode)
            except Exception:  # noqa: BLE001
                return []
        preds = llm.map_concurrent(one, yosys)
        f1, per = multilabel_f1(preds, gt)
        out[mode] = {"macro_f1": round(f1, 4), "per_type": per, "n": len(yosys)}
        print(f"{mode} yosys: macro_f1={f1:.4f}")
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    print("== repair comparison on pilot60 ==")
    rep = run_repair_comparison()
    print("== yosys transfer ==")
    yos = run_yosys_transfer()
    prev = json.load(open(f"{OUT}/summary.json"))
    for mode in ("naive_judge", "geval_style"):
        prev[mode].update(rep[mode])
        prev[mode]["yosys_macro_f1"] = yos[mode]["macro_f1"]
        prev[mode]["yosys_per_type"] = yos[mode]["per_type"]
    json.dump(prev, open(f"{OUT}/summary.json", "w"), indent=1)
    json.dump(yos, open(f"{OUT}/yosys_transfer.json", "w"), indent=1)
    print("saved", OUT + "/summary.json")


if __name__ == "__main__":
    main()
