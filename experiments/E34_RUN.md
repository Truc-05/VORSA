# E34 · Controlled provenance studies

Run from the repository root after installing the Python requirements and starting a local Ollama server. No paid API is used. Each plan prints the number of logical model calls before any model is contacted.

## Setup

If needed, install the project in a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

Pull the three default backbones:

    ollama pull qwen2.5:3b-instruct
    ollama pull phi4-mini:latest
    ollama pull llama3.2:3b

The five-agent topology study also needs:

    ollama pull mistral:7b
    ollama pull qwen2.5:7b

Alternately, pass distinct installed tags with --models when making a plan. The default is three agents except for topology, which uses five. Point the runner at another Ollama server with --ollama-url.

## Suggested run order

### 1. Factorial pilot

Cross disjoint, mixed, and shared evidence with masked or visible peer answers. With the commands below there are 20 questions, six arms, two seeds, and nine calls per debate for a total of 2,160 logical calls.

    python -m experiments.e34_collective_reliability plan --study factorial --questions 20 --seeds 42 43 --out results/e34/factorial-plan.json
    python -m experiments.e34_collective_reliability run --plan results/e34/factorial-plan.json --out results/e34/factorial
    python -m experiments.e34_collective_reliability analyze --plan results/e34/factorial-plan.json --out results/e34/factorial

Without --evidence, the plan uses a **synthetic evidence task with actual model inference**. A latent A/B outcome generates independent reports that are correct with probability 0.75. Each agent receives two reports. Report assignment is randomized within a question–seed block, with two shared reports in the shared arm and one in the mixed arm. This tests the treatment on a known data-generating process.

For an output-format pilot, add --answer-first when creating a **new** plan. This puts the answer before a one-sentence explanation. On the synthetic task it also specifies conditional source independence and asks for a forced choice on ties. Use a separate run directory to avoid combining the original and revised instructions. The summary reports missing answers and token-cap stops by model and round.

For a benchmark-based factorial run, pass --evidence path/to/packets.jsonl. Each JSONL row supplies benchmark, question_id, question, ground_truth, optional correct_answers, and packets. Each packet has a distinct id and nonempty text. Provide at least twice as many packets as agents per question. The runner checks the schema and assigns packets. Packet quality, source independence outside the assignment, and reference leakage need to be assessed when building the evidence set. Keep the pilot and confirmatory question sets disjoint and record the final choices before inspecting the confirmatory outcomes.

### 2. Fixed displayed support

Show two endorsements of the same assigned answer in either arm. In one arm both are labeled as their own answer. In the other the second is labeled as copied from the first. The nominated answer is drawn independently of the latent outcome and is shared across the two arms within a block.

    python -m experiments.e34_collective_reliability plan --study display --questions 20 --seeds 42 43 --out results/e34/display-plan.json
    python -m experiments.e34_collective_reliability run --plan results/e34/display-plan.json --out results/e34/display
    python -m experiments.e34_collective_reliability analyze --plan results/e34/display-plan.json --out results/e34/display

Interpret this as a test of displayed provenance at fixed endorsement count. The first-revision match endpoint counts switching to the nominated answer among eligible agents, with all assigned agents in its primary denominator.

### 3. Topology

Compare chain, star, directed sparse graph, random tree, and complete graph. The first four have the same directed message allowance per revision. Complete uses a larger allowance and is a separate budget comparison. Missing answer spans can reduce the number of usable messages.

    python -m experiments.e34_collective_reliability plan --study topology --benchmarks strategyqa bbh --questions 20 --seeds 42 --out results/e34/topology-plan.json
    python -m experiments.e34_collective_reliability run --plan results/e34/topology-plan.json --out results/e34/topology
    python -m experiments.e34_collective_reliability analyze --plan results/e34/topology-plan.json --out results/e34/topology

### 4. Fixed-call baselines

Compare debate with independent sampling on the same questions using the same backbones, temperatures, number of calls, and completion cap. Debate uses the revision template after round 0. The independent arm makes fresh calls using the round-0 template and votes across all samples.

    python -m experiments.e34_collective_reliability plan --study baselines --benchmarks gsm8k strategyqa bbh --questions 20 --seeds 42 --out results/e34/baselines-plan.json
    python -m experiments.e34_collective_reliability run --plan results/e34/baselines-plan.json --out results/e34/baselines
    python -m experiments.e34_collective_reliability analyze --plan results/e34/baselines-plan.json --out results/e34/baselines

The same debate logs yield round-0 and final plurality, history frequency, persistence, competence-weighted round-0 voting, and correlation-adjusted final voting. The overlap and topology studies also report these offline comparisons. Prompt and completion tokens are logged separately. Call count and completion caps are matched by design, while realized token usage may differ. Each revision prompt allocates the same number of answer slots per recipient, with masked fillers as needed. The logs record the token and stop fields from the [Ollama generate endpoint](https://docs.ollama.com/api/generate).

## Operation and output

- Run with --mock in a different output directory to check the pipeline without a server. Such summaries are flagged as mock. The synthetic evidence task without --mock calls real models and is a controlled pilot with synthetic questions.
- Plans freeze the data, design seed, inference settings, trial order, and model/persona assignments. Each question–seed block contains every arm. Persona assignments rotate across models and positions are permuted. The runner saves complete trials atomically; rerun the same command to resume after interruption. A failed partial trial restarts from round 0. The cost estimate counts logical calls for a complete run and excludes repeats after failures.
- Each run directory contains the plan fingerprint, one JSON file per trial, and summary.json after analysis. Analysis requires a complete plan. Trial files include assigned evidence IDs, directed exposure edges, raw responses, seeds, and reported token usage. The plan contains the question text and evidence packets.
- Paired contrasts use the question as the bootstrap cluster, retaining seed repeats and all arms together. Intervals are pointwise. The summary includes per-arm and per-benchmark endpoints, completeness, paired effects, co-errors, and observed matched-support strata. The latter condition on realized votes and are descriptive.
- The reliability comparison evaluates support-only, provenance, and dependence features. Question groups stay together in the outer folds. Competence and shrunken correlation estimates for the training candidates are produced in inner folds. The report gives candidate AUROC, AUPRC, Brier score, log loss, ten-bin ECE, and decision-level risk–coverage for the same fixed plurality decisions. The report separates these from the accuracy of choosing the highest-scoring candidate.
- Use --questions, --offset, --seeds, and --design-seed when planning a larger run. These examples are pilot sizes. Candidate recall supplies the oracle availability ceiling. For a separate external-judge comparison, add --judge-model with an installed Ollama tag to a new baseline plan. It adds at most one call per debate, presents a shuffled numbered list of candidates without votes or gold labels, and reports that cost separately.

## Real-task checks for the IEEE TAI manuscript

The two frozen plans below use 20 StrategyQA and 20 BBH items. Run the targeted peer test first. The highlighted outcome is a first-revision switch to a specific pre-exposure alternative. The nomination is the first different valid answer in the assigned peer order. The target-masked arm hides every peer slot carrying that alternative during the first revision, retains the other slots, and then returns to the visible template. The all-masked arm provides a control for private reconsideration. The analysis reports initial-answer agreement across arms and uses all assigned agents for the primary contrast. Review this agreement before interpreting the exposure effect. These plans are pilots and share benchmark items with the archive. They test changes to the generation protocol.

    ../.venv/bin/python -m experiments.e34_collective_reliability run --plan results/e34/matched-peer-20.json --out results/e34/matched-peer-20
    ../.venv/bin/python -m experiments.e34_collective_reliability analyze --plan results/e34/matched-peer-20.json --out results/e34/matched-peer-20

The five-round plan disables early stopping. It compares fresh independent samples and debate with 15 calls per item per arm. The summary gives total input and output tokens and selector accuracy. It reports round-wise loss, reappearance, observed extinction, and a replay that would have stopped at the first unanimous complete vote. Round-specific coefficients use candidates from the initial pool only, at fixed cumulative support up to the specified round.

    ../.venv/bin/python -m experiments.e34_collective_reliability run --plan results/e34/baselines-five-rounds-20.json --out results/e34/baselines-five-rounds-20
    ../.venv/bin/python -m experiments.e34_collective_reliability analyze --plan results/e34/baselines-five-rounds-20.json --out results/e34/baselines-five-rounds-20

The [blinded TruthfulQA pair sample](../results/tables/e35_truthfulqa_pairs_blinded.csv) draws from adjacent rounds, stratified by automated same/different decisions that are hidden from annotators. Each annotator should independently mark yes, no, or unsure for whether both answers express the same substantive answer to the question. Ignore spelling and word order. Treat contradiction, added conflicting assertions, and genuinely different claims as no. Use unsure when a missing context or ambiguous claim prevents adjudication. Keep the pair IDs and save a separate annotated copy for each rater. Compute switch and extinction sensitivity after adjudicating equivalence within question. The balanced audit sample supports conditional error rates by match stratum; weighting by full-population stratum sizes would be needed for pooled prevalence.
