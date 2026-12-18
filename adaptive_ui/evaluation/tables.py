import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .report import estimate, holm
from .. import ROOT


ALGORITHMS = ("cql", "iql")
SHUFFLES = tuple(f"shuffled_{i}" for i in range(3))


def pooled_shuffles(results, native):
    """Average shuffle differences and scale by the mean single-shuffle spread."""
    values = pd.read_csv(results / "native_participant_seed_values.csv")
    values = values[values.variant.isin(SHUFFLES)]
    means = values.groupby(
        ["variant", "policy", "participant_id"]
    ).value_total_mean.mean()
    rows = []
    for algorithm in ALGORITHMS:
        differences = pd.DataFrame(
            {
                variant: means.loc[variant, algorithm]
                - means.loc[variant, "always_noop"]
                for variant in SHUFFLES
            }
        ).sort_index()
        if len(differences) != 38 or not np.isfinite(differences.to_numpy()).all():
            raise ValueError("Shuffled comparisons require the same 38 participants.")
        # Pooling shuffles reduces spread, so retain the single-shuffle scale.
        scale = differences.std(ddof=1).mean()
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid shuffled-reward standard deviation.")
        statistics = estimate(differences.mean(axis=1).to_numpy())
        rates = native.loc[
            native.variant.isin(SHUFFLES) & native.algorithm.eq(algorithm),
            "adaptation_rate",
        ]
        if len(rates) != len(SHUFFLES):
            raise ValueError("Missing shuffled-reward adaptation rates.")
        rows.append(
            dict(
                variant="shuffled_pooled",
                algorithm=algorithm,
                standardized_difference=statistics["mean"] / scale,
                standardized_ci_low=statistics["ci_low"] / scale,
                standardized_ci_high=statistics["ci_high"] / scale,
                adaptation_rate=rates.mean(),
                sd_difference=scale,
                **statistics,
            )
        )
    return holm(pd.DataFrame(rows), ["variant"])


def format_row(table, variant, label):
    cells = [label]
    for algorithm in ALGORITHMS:
        row = table.loc[variant, algorithm]
        star = "^{*}" if row.p_holm < 0.05 else ""
        cells.extend(
            [
                f"${row.standardized_difference:.2f}\\,["
                f"{row.standardized_ci_low:.2f},{row.standardized_ci_high:.2f}]{star}$",
                f"{100 * row.adaptation_rate:.0f}\\%",
            ]
        )
    return " & ".join(cells) + r" \\"


def tabular(table, entries, heading=r"\textbf{Reward}"):
    start = r"""\begin{tabular}{@{}lcccc@{}}
\toprule
& \multicolumn{2}{c}{\textbf{CQL}} & \multicolumn{2}{c}{\textbf{IQL}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
"""
    columns = heading + r" & FQE [95\% CI] & Adapt. & FQE [95\% CI] & Adapt. \\"
    rows = "\n\\addlinespace[4pt]\n".join(
        format_row(table, variant, label) for variant, label in entries
    )
    return start + columns + "\n\\midrule\n" + rows + "\n\\bottomrule\n\\end{tabular}\n"


def generate(work, output):
    results = work / "results"
    native = pd.read_csv(results / "native_rewards.csv")
    if native.duplicated(["variant", "algorithm"]).any():
        raise ValueError("Duplicate reward summaries.")
    pooled = pooled_shuffles(results, native)
    table = pd.concat([native, pooled], ignore_index=True).set_index(
        ["variant", "algorithm"]
    )
    physiological = [
        ("pupil", "Pupil"),
        ("pupilcorr", "Corrected pupil"),
        ("eeg", "EEG"),
        ("fused", "EEG + pupil"),
        ("fusedcorr", "EEG + corrected pupil"),
    ]
    outcomes = [
        ("tlx", "NASA-TLX"),
        ("accuracy", "Success Rate"),
        ("time", "Completion Time"),
        ("shuffled_pooled", "Shuffled EEG + pupil"),
        ("combined_both_b1", r"Combined ($\beta=1$)"),
    ]
    costs = [
        ("fused", "0"),
        ("fused_cost_0p05", "0.05"),
        ("fused_cost_0p1", "0.10"),
        ("fused_cost_0p25", "0.25"),
        ("fused_cost_0p5", "0.50"),
    ]
    first = r"""\begin{table*}[t]
\centering
\begin{minipage}[t]{0.49\linewidth}
\vspace{0pt}\centering
\caption{Task-outcome rewards, shuffled controls, and the representative
combination: standardized FQE differences from \textsc{Noop} and adaptation
rates. $^{*}$Holm $p<.05$ within reward.}
\label{tab:outcomes}
\footnotesize
\setlength{\tabcolsep}{2pt}
"""
    second = r"""\end{minipage}\hfill
\begin{minipage}[t]{0.49\linewidth}
\vspace{0pt}\centering
\caption{Sensitivity to adaptation cost for EEG + pupil.
Statistics as in \autoref{tab:outcomes}.}
\label{tab:cost}
\footnotesize
\setlength{\tabcolsep}{2pt}
"""
    latex = (
        first
        + tabular(table, outcomes)
        + second
        + tabular(table, costs, "$c$")
        + "\\end{minipage}\n\\end{table*}\n"
    )
    physiological_latex = (
        "\\begin{minipage}{\\linewidth}\n\\centering\n\\footnotesize\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        + tabular(table, physiological)
        + "\\end{minipage}\n"
    )
    output.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(output / "pooled_shuffled.csv", index=False)
    (output / "outcomes_and_costs.tex").write_text(latex)
    (output / "physiological_rewards.tex").write_text(physiological_latex)
    print(f"Saved paper tables to {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    output = args.output_dir.resolve() if args.output_dir else work / "tables"
    generate(work, output)


if __name__ == "__main__":
    main()
