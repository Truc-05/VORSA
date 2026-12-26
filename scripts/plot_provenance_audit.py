"""Render manuscript figures from the frozen-log audits."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


BENCHMARKS = {
    "gsm8k": "GSM8K", "strategyqa": "StrategyQA", "commonsenseqa": "CommonsenseQA",
    "bbh": "BBH", "truthfulqa": "TruthfulQA", "aqua": "AQuA", "mmlu": "MMLU", "arc": "ARC-C",
}
BLUE = "#24638f"
ORANGE = "#bb591e"


def matched_support(data, output):
    fig, ax = plt.subplots(figsize=(3.5, 2.45), layout="constrained")
    markers = ["o", "s", "^", "D", "v"]
    for marker, support in zip(markers, range(2, 7)):
        stratum = data[str(support)]
        origins = list(range(min(support, 3) + 1))
        probabilities = [stratum.get(str(x), [np.nan])[0] for x in origins]
        ax.plot(origins, probabilities, marker=marker, markersize=4, label=str(support))
    ax.set(xlabel="Number of round-0 origins", ylabel="Candidate correctness",
           xticks=range(4), ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(title="Cumulative support", loc="upper left", ncols=2, fontsize=7, title_fontsize=7)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "tai_matched_support.pdf")
    plt.close(fig)


def error_dependence(data, output):
    fig, ax = plt.subplots(figsize=(3.5, 2.65), layout="constrained")
    for i, (key, name) in enumerate(BENCHMARKS.items()):
        values = data[key]
        reference, observed = values["null"], values["all_wrong"]
        ax.plot([reference, observed], [i, i], color="#aeb7bd", linewidth=1)
        ax.scatter(reference, i, marker="s", color=BLUE, s=20,
                   label="Independence reference" if i == 0 else None)
        ax.scatter(observed, i, marker="o", color=ORANGE, s=20,
                   label="Observed" if i == 0 else None)
    ax.set(xscale="log", xlabel="All agents wrong at round 0",
           yticks=range(len(BENCHMARKS)), yticklabels=list(BENCHMARKS.values()))
    ax.set_xticks([0.003, 0.01, 0.03, 0.1, 0.3, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.invert_yaxis()
    ax.grid(axis="x", which="major", alpha=0.2)
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    fig.savefig(output / "tai_error_dependence.pdf")
    plt.close(fig)



def transfer(data, output):
    rosters = {"E_orig": "Original", "E_7b": "7B/8B", "E_mixed": "Mixed",
               "E_strong": "Stronger", "E_n5": "Five agents"}
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.65), layout="constrained", sharex=True)
    settings = [
        ("leave_benchmark_out", "Held-out benchmark", BENCHMARKS),
        ("leave_ensemble_and_question_out", "Held-out roster and questions", rosters),
    ]
    for ax, (scheme, title, labels) in zip(axes, settings):
        group = data[scheme]
        settings_rows = [(name, group["by_setting"][key]) for key, name in labels.items()]
        settings_rows.append(("Pooled", group["pooled"]))
        for y, (label, result) in enumerate(settings_rows):
            paired = result["paired"]["provenance_history-vs-support_history"]
            point = 100 * paired["estimate"]
            lower, upper = [100 * value for value in paired["ci95"]]
            color = "#A9213C" if point < 0 else "#124C90"
            if label == "Pooled":
                ax.axhspan(y - .40, y + .40, color="#E5EDF9", zorder=0)
            ax.errorbar(point, y, xerr=[[point - lower], [upper - point]], color=color,
                        fmt="D" if label == "Pooled" else "o", ms=4, capsize=2, lw=1.3)
            ax.annotate(f"{point:+.2f}", (upper, y), xytext=(4, 0), textcoords="offset points",
                        va="center", color=color, fontsize=7)
        ax.axvline(0, color="#596274", lw=1, linestyle="--", zorder=0)
        ax.set(title=title, yticks=range(len(settings_rows)),
               yticklabels=[name for name, _ in settings_rows], xlabel="Accuracy difference (percentage points)")
        ax.set_xlim(-4.2, 5.1)
        ax.invert_yaxis()
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.savefig(output / "tai_transfer.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 8, "font.family": "DejaVu Sans", "axes.spines.right": False,
        "axes.spines.top": False, "pdf.fonttype": 42,
    })
    data = json.loads(Path("results/tables/e33_provenance_audit.json").read_text())
    output = Path("figures")
    matched_support(data["models"]["strata"], output)
    error_dependence(data["errors"], output)

    reviewer_audit = Path("results/tables/e35_reviewer_audit.json")
    if reviewer_audit.exists():
        transfer(json.loads(reviewer_audit.read_text()), output)
