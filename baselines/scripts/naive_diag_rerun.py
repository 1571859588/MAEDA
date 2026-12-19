"""Recompute naive_judge pilot diagnosis F1 with the tool-agnostic prompt."""
import json, sys
sys.path.insert(0, "/mnt/gfs/nyt1/sci/MAEDA/maeda-j-task/program_0/src")
sys.path.insert(0, "/mnt/gfs/nyt1/sci/MAEDA")
import llm
from ref_free_baselines_full import diagnose, multilabel_f1

data = json.load(open("/mnt/gfs/nyt1/sci/MAEDA/maeda-j-task/resources/benchmark/pilot60.json"))
gt = [x["label"] for x in data]
def one(item):
    try:
        return diagnose(item, "naive_judge")
    except Exception:
        return []
preds = llm.map_concurrent(one, data)
f1, per = multilabel_f1(preds, gt)
print(f"naive_judge (tool-agnostic) pilot macro_f1={f1:.4f}")
s = json.load(open("/mnt/gfs/nyt1/sci/MAEDA/ref_free_baselines/summary.json"))
s["naive_judge"]["macro_f1_tool_agnostic"] = round(f1, 4)
s["naive_judge"]["per_type_tool_agnostic"] = per
json.dump(preds, open("/mnt/gfs/nyt1/sci/MAEDA/ref_free_baselines/naive_judge_predictions_agnostic.json", "w"), indent=1)
json.dump(s, open("/mnt/gfs/nyt1/sci/MAEDA/ref_free_baselines/summary.json", "w"), indent=1)
print("updated summary")
