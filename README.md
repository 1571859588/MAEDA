# MAEDA: Public Benchmark and Reference-Free Baseline Results

This repository publishes the **public evaluation data and baseline results**
for the journal extension of MAEDA (DATE 2026):
reference-free error diagnosis, tool-state verification, and guarded repair
for EDA tool documentation question answering (QA).

All results below were produced on **public data only**, with a single fixed
LLM backend (GLM, temperature 0, seed 20261217) shared by every method, so the
comparison isolates the evaluation framework rather than the backbone model.

## 1. Benchmarks

### 1.1 OpenROAD documentation QA (public, from the conference version)

| File | Content |
|---|---|
| `benchmark/openroad/MAEDA-benchmark-300.json` | 300-question OpenROAD doc-QA benchmark (questions, RAG answers, retrieved fragments, expert ground-truth answers and points, human error labels) |
| `benchmark/openroad/pilot60.json` | Stratified 60-question development split (fixed seed) |
| `benchmark/openroad/holdout240.json` | The complementary 240-question held-out split, never used for any design or tuning decision |
| `benchmark/openroad/openroad_documentation.json` | The same-version documentation corpus (290 chunks over 32 doc sources) |

Error labels: `Retrieval Error`, `Incorrect Refusal`, `Incorrect Non-Refusal`,
`Contradiction`, `Missing`, `Command/Parameter Hallucination`,
`Example Hallucination` (multi-label), plus `Correct`.

### 1.2 Yosys documentation QA (constructed public benchmark)

The conference version's second dataset (a commercial timing-ECO tool, 205
questions) is not public. This repository publishes a **constructed public
surrogate** built with the same construction pipeline on the open-source Yosys
synthesis tool (docs from the Yosys repository):

| File | Content |
|---|---|
| `benchmark/yosys/maeda-yosys-100.json` | 99 questions over 8 balanced label types (construction-injected errors; labels known by construction) |
| `benchmark/yosys/yosys_documentation.json` | Yosys documentation corpus (365 chunks over 67 doc sources) |

## 2. Reference-free baselines

Three reference-free evaluator baselines, all context-only (they never consult
the corpus independently and never execute commands), run on the same pilot
split with the same offline before/after judge:

- **Naive LLM judge** — one tool-agnostic prompt with the 7 label
  definitions; question + answer + retrieved fragments in, labels out.
- **G-Eval-style** — chain-of-thought reasoning per error type, then verdicts.
- **RAGAs-style** (reimplemented with the same backbone) — atomic claim
  decomposition, per-claim grounding in the retrieved context (faithfulness),
  context relevance, deterministic refusal pattern, mapped to the 7 labels
  with fixed thresholds. Its reference-free variant structurally cannot
  predict `Missing`.

The baseline repair configuration is the generic-rewrite cell of the 2x2
design: generic rewrite against the retrieved fragments, keep-the-original
option, up to 3 revision rounds with the baseline's own judge, and none of
the hybrid's type-specific strategies, corpus re-retrieval, strict-subset
revert guard, or execution evidence.

Scripts: `baselines/scripts/` (deterministic, prompt-stable; the LLM endpoint
is injected via the environment, see the scripts' header comments).
Raw per-item outputs: `baselines/results/`
(`*_predictions.json`, `*_repaired.json`, `summary.json`, `yosys_transfer.json`).

### 2.1 Results (OpenROAD pilot60)

| Method | Diagnosis macro-F1 | Repair net improvement | fixed / broken | Mis-fix rate |
|---|---|---|---|---|
| Naive LLM judge | 0.7687 | +0.2833 | 21 / 4 | 0.1290 |
| G-Eval-style | 0.7614 | +0.2833 | 21 / 4 | 0.1290 |
| RAGAs-style | 0.5761 | — | — | — |
| MAEDA-J (hybrid) | 0.6725 | +0.2667 | 16 / 0 | 0.0000 |

### 2.2 Tool transfer (Yosys, 99 questions, tool-agnostic prompts)

| Method | Diagnosis macro-F1 |
|---|---|
| Naive LLM judge | 0.5044 |
| G-Eval-style | 0.5062 |
| MAEDA-J (hybrid) | 0.5078 |

### 2.3 Reading

1. Strong single-prompt judges rival the hybrid in raw diagnosis macro-F1 on
   this benchmark (whose negative samples are LLM-perturbed answers).
2. **Repair safety is the separating axis**: the baselines' generic repair
   breaks 4 of the 31 originally-correct answers (mis-fix 12.9%); the hybrid's
   guarded repair breaks none.
3. Transfer does not separate the frameworks (0.50-0.51 band).

## 3. Hybrid-method results (for context)

| File | Content |
|---|---|
| `results/component_study/run_summary.csv` | Six-configuration component study (control / seed / rules-only / three component removals) |
| `results/component_study/metric_values.csv` | All per-variant metrics (per-label precision/recall/F1, repair, mis-fix, cost) |
| `results/holdout/summary.json` | Held-out 240-question validation and full Yosys re-evaluation of the best configuration |

Headline held-out numbers: diagnosis macro-F1 0.5184, net improvement +0.1583
(46 fixed / 8 broken), mis-fix 0.0656, execution verification coverage 0.425.

## 4. Citation

The conference version is cited as: Z. Chen et al., "MAEDA: An LLM-Powered
Multi-Agent Evaluation Framework for EDA Tool Documentation QA", DATE 2026.
DOI 10.23919/DATE69613.2026.11539506.

## 5. License and provenance

- The OpenROAD benchmark and corpus are the public data of the DATE26 paper
  (originally at `Rayzzz14/MAEDA-DATE26`), redistributed here with the fixed
  pilot/holdout splits used by the journal version.
- The Yosys corpus is derived from the Yosys open-source repository
  documentation (BSD-3-Clause); the Yosys QA benchmark was constructed by the
  authors of the journal version with construction-injected error labels.
- Baseline and study scripts are provided for reproducibility as-is.
