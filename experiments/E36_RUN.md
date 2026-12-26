# Conditional trajectory scoring

Run from the repository root with the project Python environment.

    ../.venv/bin/python -m experiments.e36_conditional_provenance

The archive run evaluates five-fold grouped core data, benchmark holdout, and joint roster and question holdout. The JSON includes absolute scores, paired bootstrap contrasts, matched-support concordance, and risks at four declared coverages. The candidate model and trajectory-based override use the same normalized answers from the original logs. The override is a local replay baseline inspired by the idea of gating majority overrides. It uses histogram gradient boosting and omits the published Minority Sentinel judge. A missing matched-support result means the test set contains no eligible pair.

The optional calibration experiment learns nonnegative weights for support, vote timing, and supporter assignments. Each outer training fold reserves 20% of its question groups for fitting the weights. The component models are fitted on the other groups to score that calibration set, then refitted on the full outer training fold before testing. The calibration fit minimizes summed log loss with a fixed quadratic penalty toward the original VORSA weights. Run all three archive splits with a separate report:

    ../.venv/bin/python -m experiments.e36_conditional_provenance --calibrate-pier --out results/tables/e36_pier_calibration.json

The exploratory combination starts from the trajectory-logistic score and estimates nonnegative weights for the VORSA timing and assignment terms on question-held-out training predictions. The quadratic penalty centers the added terms at zero. Use a separate output for this comparison. The TruthfulQA exclusion option removes those debates before constructing candidates and fitting any readout.

    ../.venv/bin/python -m experiments.e36_conditional_provenance --scheme core_question_folds --combine-logistic-pier --out /tmp/e36_logistic_pier_core.json
    ../.venv/bin/python -m experiments.e36_conditional_provenance --scheme core_question_folds --combine-logistic-pier --exclude-truthfulqa --out /tmp/e36_logistic_pier_core_without_truthfulqa.json
    ../.venv/bin/python -m experiments.e36_conditional_provenance --scheme leave_benchmark_out --exclude-truthfulqa --out /tmp/e36_pier_benchmark_without_truthfulqa.json

## Frozen plans for new inference

The plans are available in `results/e34/`. The compute comparison contains 90 benchmark items absent from the archive by question ID. It crosses all six model-to-persona assignments within each item. Debate, private revision, and independent sampling use nine calls per trial and the same backbones, temperature, and output cap. Realized prompt and completion tokens are logged. Private revision uses the debate template with the peer slots masked.

The fixed display plan varies the declared origin of two matching endorsements and crosses all six persona assignments on each of 120 new synthetic items. The evidence-overlap plan crosses overlap and visibility on 120 separate new synthetic items in the four-round plan. Twelve observed votes allow two answers to have equal cumulative support. The three plans account for 14,580, 8,640, and 8,640 logical calls, respectively. Start the local Ollama server before executing a plan.

    ../.venv/bin/python -m experiments.e34_collective_reliability run --plan results/e34/confirmatory-compute-plan.json --out results/e34/confirmatory-compute
    ../.venv/bin/python -m experiments.e34_collective_reliability analyze --plan results/e34/confirmatory-compute-plan.json --out results/e34/confirmatory-compute

The corresponding commands accept `confirmatory-display-plan.json` and `confirmatory-overlap-four-round-plan.json` with separate output directories. The runner resumes from completed trials. The primary inference comparisons are debate versus private revision for the compute study, the first-revision match rate for the display study, and the shared versus disjoint pre-exposure all-wrong rate for the overlap study. Interpret paired uncertainty at the item level. Model-to-persona assignments and treatments are repeated measurements within items.

Score new debate and private revision trials using the archive-fitted readouts:

    ../.venv/bin/python -m experiments.e36_conditional_provenance --live-plan results/e34/confirmatory-compute-plan.json --live-run results/e34/confirmatory-compute --out results/tables/e36_confirmatory_compute.json

This requires a completed real run with the matching plan fingerprint. The scoring code refuses overlapping archive question IDs unless the separate exploratory pilot option is given. Independent samples are summarized by the E34 inference comparison, where plurality pools all fresh calls. Freeze the readout and metrics before inspecting a new run.

## Review of extinct answers

`results/tables/e36_extinction_cases_review.csv` contains the raw stored answers and reasoning for the 325 automatically identified core extinction cases, plus reference answers and empty verdict fields. Give each reviewer a separate copy. Have them judge presence of any correct answer in all rounds and the final round independently, then mark uncertain cases and possible truncation. The frozen logs provide response text but do not always contain explicit stop metadata. Keep separate copies of the ratings and adjudicate disagreements before changing the scoring labels.
