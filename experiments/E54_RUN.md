# Reproducing the manuscript checks

Run these commands from the repository root using the project virtual environment.

## Offline reanalysis

The archived-parser, strict-parser, and legacy GSM8K reports are already in
results/tables. Rebuilding these reports uses the stored transcripts and CPU.

~~~sh
../.venv/bin/python -m experiments.e53_provenance_validation --policy archive --out results/tables/e53_archive.json
../.venv/bin/python -m experiments.e53_provenance_validation --policy strict-options --out results/tables/e53_strict.json
../.venv/bin/python -m experiments.e53_provenance_validation --legacy-gsm8k --out results/tables/e53_legacy_gsm8k.json
../.venv/bin/python -m scripts.plot_paper_figures --only fig1_workflow_eggs
../.venv/bin/python -m experiments.e55_manuscript_figures
~~~

To compare the full trajectory and round-count readouts with equal slot competence on the same 351 identical-count pairs, use the archived E53 report as the pair reference. This replay uses the stored transcripts and requires no model calls.

~~~sh
../.venv/bin/python -m experiments.e57_equal_competence --out results/tables/e57_equal_competence.json
~~~

The two legacy GSM8K scripts use different answer recovery rules. Joining
their output by seed and question finds 44 raw-answer losses and 37 losses
with recovery and censoring. The 15 peer matches from the raw analysis are
shared. The recovered analysis also matches gsm8k_1122 in seed 44. These
legacy figures are separate from the seven-benchmark extinction results.

## External RCAEval validation

The test uses the 60 RE3 incidents with metrics, logs, and traces from Online
Boutique and Train Ticket. There are 18 fault-service groups with three to
six incidents each. The analysis reuses the frozen E51 models and the E52
gate. Routing keeps the E52 review fraction of one fifth and the debate
fraction of one third, so the new budgets are 12 review slots and 20 debates.
The primary practical contrast is selective VORSA versus telemetry alone.
Selective votes isolate the contribution of VORSA under the same gate, while
full VORSA shows the cost of requesting debate for every incident.

Start Ollama in a separate terminal if it is not running. Preparation
downloads the pinned event data on first run. Debate generates all 60
transcripts for paired comparison and takes 540 scheduled calls. Evaluation
uses the completed transcripts to simulate the 180-call selective policy.
The command can resume from the same output directory after interruption.

~~~sh
../.venv/bin/python -m experiments.e54_rcaeval_external_validation prepare &&
../.venv/bin/python -m experiments.e43_rcaeval_shortlist_rerank run \
  --directory results/rcaeval/re3-external/top3 \
  --split eval --stage debate --timeout 600 &&
../.venv/bin/python -m experiments.e54_rcaeval_external_validation evaluate
~~~

The report is results/rcaeval/re3-external/transfer/selective-external.json.
It includes comparisons and paired 95% intervals based on fault-service
groups within each system. Report the observed directions and intervals
regardless of the outcome.
