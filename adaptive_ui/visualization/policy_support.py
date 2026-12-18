from pathlib import Path
import argparse
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/iui-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import torch

from .. import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    WORK = args.work_dir.resolve()
    OUT = (args.output_dir or WORK / "figures").resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    # Show the representative combined reward used in the paper.
    VARIANT = "combined_both_b1"
    from ..evaluation.evaluate import fqe_core as fqe
    torch.set_num_threads(1)
    records = []
    for fold in range(5):
        folder = WORK / "data/common" / f"fold_{fold}"
        train = fqe.load_eval_arrays(folder, "train")
        test = fqe.load_eval_arrays(folder, "test")
        selection = pd.read_csv(
            WORK / "runs" / VARIANT / f"fold_{fold}" / "fqe/selected_checkpoints.csv"
        )
        assert len(selection) == 6
        for row in selection.itertuples():
            (policy, _) = fqe.load_learned_policy(
                Path(row.checkpoint_path), train, torch.device("cpu")
            )
            with torch.no_grad():
                probabilities = policy.probabilities(
                    torch.from_numpy(test.state),
                    torch.as_tensor(test.available_mask, dtype=torch.bool),
                )
                actions = probabilities.argmax(dim=1).cpu().numpy()
            assert test.available_mask[np.arange(len(actions)), actions].all()
            for participant in np.unique(test.participant_id):
                counts = np.bincount(
                    actions[test.participant_id == participant],
                    minlength=len(test.action_labels),
                )
                for label, rate in zip(test.action_labels, counts / counts.sum()):
                    records.append(
                        dict(
                            participant=participant,
                            algorithm=row.policy,
                            seed=row.policy_seed,
                            action=label,
                            rate=rate,
                        )
                    )
    raw = pd.DataFrame(records)
    assert raw.participant.nunique() == 38
    per = raw.groupby(
        ["participant", "algorithm", "action"], as_index=False
    ).rate.mean()
    summary = per.groupby(["algorithm", "action"]).rate.mean().unstack()
    assert np.allclose(summary.sum(axis=1), 1)
    native = (
        pd.read_csv(WORK / "results/native_rewards.csv")
        .query("variant == @VARIANT")
        .set_index("algorithm")
    )
    assert np.allclose(1 - summary.NOOP, native.loc[summary.index, "adaptation_rate"])
    support = pd.read_csv(WORK / "results/R3_action_support.csv")
    support = support[
        (support.variant == VARIANT)
        & (support.k == 50)
        & (support.scope == "adaptations")
        & (support.metric == "weak_support_rate")
        & support.policy.isin(["cql", "iql"])
    ].set_index("policy")
    actions = [
        "ADD_SHAPE",
        "REMOVE_SHAPE",
        "ADD_SIZE",
        "REMOVE_SIZE",
        "ADD_COLOR",
        "REMOVE_COLOR",
        "ADD_PROXIMITY",
        "REMOVE_PROXIMITY",
        "ADD_ALL",
        "REMOVE_ALL",
        "NOOP",
    ]
    colors = [
        "#4e79a7",
        "#a0cbe8",
        "#f28e2b",
        "#ffbe7d",
        "#59a14f",
        "#a8d59f",
        "#af7aa1",
        "#d4a6c8",
        "#e15759",
        "#f3a5a5",
        "#d4d4d4",
    ]
    labels = [
        "Add Shape",
        "Remove Shape",
        "Add Size",
        "Remove Size",
        "Add Color",
        "Remove Color",
        "Add Proximity",
        "Remove Proximity",
        "Add All",
        "Remove All",
        "Noop",
    ]
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    (fig, (ax, bx)) = plt.subplots(
        1, 2, figsize=(11.8, 3.2), gridspec_kw={"width_ratios": [2.4, 1]}
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.78, bottom=0.4, wspace=0.23)
    for y, algorithm in enumerate(["cql", "iql"]):
        start = 0
        for action, color in zip(actions, colors):
            width = 100 * summary.loc[algorithm, action]
            ax.barh(
                y,
                width,
                left=start,
                height=0.46,
                color=color,
                edgecolor="white",
                linewidth=0.6,
            )
            start += width
        s = support.loc[algorithm]
        bx.barh(y, s["mean"] * 100, height=0.46, color="#af4b4b")
        bx.errorbar(
            s["mean"] * 100,
            y,
            xerr=[[100 * (s["mean"] - s.ci_low)], [100 * (s.ci_high - s["mean"])]],
            fmt="none",
            ecolor="#222222",
            capsize=3,
            linewidth=1,
        )
        bx.text(45, y, f"{s['mean'] * 100:.1f}%", va="center", ha="right", fontsize=10)
    for panel in (ax, bx):
        panel.set_yticks([0, 1], ["CQL", "IQL"])
        panel.set_ylim(1.6, -0.6)
        panel.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        panel.set_axisbelow(True)
        panel.grid(axis="x", color="#e8e8e8", linewidth=0.6)
        for side in ["top", "right", "left"]:
            panel.spines[side].set_visible(False)
        panel.tick_params(axis="y", length=0)
    ax.set_xlim(0, 30)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_title("(a) Selected actions", loc="left", fontsize=11, pad=12)
    ax.set_xlabel("Mean proportion of held-out decisions")
    bx.set_xlim(0, 46)
    bx.set_xticks([0, 10, 20, 30, 40])
    bx.set_title("(b) Weak local support", loc="left", fontsize=11, pad=12)
    bx.set_xlabel("Among selected adaptations")
    fig.legend(
        handles=[Patch(facecolor=c, label=l) for (c, l) in zip(colors, labels)],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=6,
        frameon=False,
        handlelength=1.1,
        columnspacing=1.2,
        fontsize=9,
    )
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"policy_support.{extension}", dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved policy and support figures to {OUT}")


if __name__ == "__main__":
    main()
