# Answer Reliability Beyond Vote Counts in Multi-Agent Debate

A multi-agent debate can reach consensus after losing a correct answer that appeared earlier. Even when two answers receive the same number of votes, their histories can differ in when the votes arrived and who cast them. This project measures how often correct answers disappear and how much voting history adds to answer ranking at equal support.

**VORSA** (*Vote Origins and Round-wise Supporter Assignments*) retains the answers recovered across all rounds and ranks them using the recorded votes. Its probabilistic score separates total support, vote timing, and supporter assignments. Comparing the full score with its round-count version isolates what supporter identity adds under the same fitted model. Scoring archived debates requires no additional LLM calls.

[Manuscript](main.tex) · [VORSA workflow](figures/fig1_workflow_eggs.png) · [Interactive debate replay](demo/README.md) · [Reproduction guide](experiments/EAAI_RUN.md)

## Reasoning results

The archive contains **8,420 debates on 700 questions** from GSM8K, AQuA, StrategyQA, CommonsenseQA, BBH, MMLU, and ARC-Challenge. Five agent ensembles contribute uneven numbers of runs across benchmarks.

| Question | Finding |
| --- | --- |
| How often does debate lose a correct answer? | Under automated scoring, **969 debates** contained a correct answer in the history and none in the final round. History-pool recall was **91.13%**, compared with **79.62%** for the final pool, a gain of **11.51 percentage points** (95% CI [10.45, 12.56]). |
| Does keeping earlier answers improve top-1 accuracy? | With the same support-based ranking rule, expanding the candidate pool improved accuracy by **1.08 points** (95% CI [0.72, 1.44]). |
| Does support before discussion carry information? | Among **21,047 recovered candidates**, an additional round-zero vote was associated with roughly **75% higher odds of correctness** at equal cumulative support (log-odds coefficient 0.557, 95% CI [0.445, 0.677]). |
| What do supporter assignments add? | In benchmark holdout, VORSA improved ranking concordance over the round-count ablation by **5.96 points** (95% CI [3.56, 8.41]) on equal-support pairs. On **351 pairs tied in every round**, the gain was **14.67 points** (95% CI [9.08, 20.09]). |

The gain on pairs tied in every round was no longer evident after refitting with equal competence estimates. The difference against the competence-weighted baseline was also uncertain on equal-support pairs. Pooled top-1 accuracy was **73.25%** for VORSA and **73.74%** for trajectory boosting.

[Candidate recall and round-zero analysis](results/tables/e37_archive_diagnostics.json) · [Ranking results and paired intervals](results/tables/e53_archive.json) · [Equal-competence ablation](results/tables/e57_equal_competence.json)

## RCAEval incident review

With delayed metrics, debate can provide evidence for deciding which microservice incidents warrant review. The telemetry diagnosis stays fixed. Selective VORSA schedules debate for incidents near the review cutoff and uses their voting histories to update review priority.

At a **20% review budget**, selective and full VORSA flagged the same number of incorrect diagnoses in each held-out cohort (**20** of 61 on RE2 and **10** of 50 on RE3). Selective VORSA scheduled **396 versus 1,188 calls** on RE2 and **180 versus 540 calls** on RE3. These are retrospective replay results. The incremental benefit over selective voting remains uncertain.

![RCAEval results for unreviewed errors, scheduled model calls, and paired error differences](figures/fig5_incident_review.png)

[RE2 replay](results/rcaeval/re2-incomplete/review-triage/selective-replay.json) · [RE3 replay](results/rcaeval/re3-external/transfer/selective-external.json) · [Review budget sensitivity](figures/figA_review_risk_coverage.png)

## Reproduce the analysis

Run the following from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p results/reproduced
```

The reasoning and incident-review commands below use the stored transcripts and replay reports. They run on CPU without an Ollama server. The first command recomputes the archive diagnostics. The second runs the held-out benchmark comparisons. The third recomputes incident-review performance across review budgets.

```bash
python -m experiments.e37_eaai_suite \
  --policy archive --scheme diagnostics \
  --out results/reproduced/reasoning_diagnostics.json

python -m experiments.e53_provenance_validation \
  --policy archive \
  --out results/reproduced/benchmark_holdout.json

python -m experiments.e56_review_budget \
  --out results/reproduced/review_budgets.json \
  --figure results/reproduced/review_budget_sensitivity
```

Use `--policy strict-options` with a separate output path to repeat the reasoning analysis with stricter option extraction. For fresh transcripts and complete RCAEval setup, see the [reproduction guide](experiments/EAAI_RUN.md) and [external validation guide](experiments/E54_RUN.md).

## Repository layout

| Path | Contents |
| --- | --- |
| [`main.tex`](main.tex) and [`cas-refs.bib`](cas-refs.bib) | Manuscript, appendices, and references |
| [`data/debate_logs/`](data/debate_logs/) | Archived debate transcripts |
| [`experiments/`](experiments/) and [`scripts/`](scripts/) | Analysis, replay, and figure generation |
| [`results/tables/`](results/tables/) and [`results/rcaeval/`](results/rcaeval/) | Saved reasoning and incident-review reports |
| [`figures/`](figures/) | Manuscript figures |
| [`demo/`](demo/) | Browser-based replay of archived debates with an illustrative history-based score |

## Citation

Truc Nguyen Thi Le and Phuoc Nguyen T. H. *Answer Reliability Beyond Vote Counts in Multi-Agent Debate*. Manuscript.

## License

Repository code is released under the [MIT License](LICENSE).
