from pathlib import Path
import hashlib
import json
import os
import argparse

os.environ.setdefault("MPLCONFIGDIR", "/tmp/iui-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    DATA = args.work_dir.resolve() / "data"
    OUT = (args.output_dir or args.work_dir / "figures").resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA / "manifest.json").read_text())
    cohort = pd.read_csv(DATA / "cohort.csv")
    assert cohort.participant_id.nunique() == 38 and cohort.episode_id.nunique() == 183
    assert manifest["excluded_participant"] not in set(cohort.participant_id)
    window_path = args.data_dir.resolve() / "poster/poster_window_table.csv"
    assert hashlib.sha256(window_path.read_bytes()).hexdigest() == next(
        (
            value
            for (key, value) in manifest["source_sha256"].items()
            if key.endswith("poster/poster_window_table.csv")
        )
    )
    w = pd.read_csv(window_path, low_memory=False)
    w = (
        w[w.episode_id.isin(cohort.episode_id)]
        .sort_values(["episode_id", "step_index"])
        .reset_index(drop=True)
    )
    assert set(w.participant_id) == set(cohort.participant_id)
    assert w.condition.isin(["Partial", "Full"]).all()
    from ..preprocessing import signals as b
    b.EWMA_ALPHA = 1.0
    eeg_z = (w.eeg_tar - w.eeg_tar_baseline_mean) / np.fmax(
        w.eeg_tar_baseline_std, 0.05
    )
    eeg_z = eeg_z.where(
        ~b.flagged(w, ["eeg_window_missing", "eeg_window_low_coverage"])
        & np.isfinite(eeg_z)
    )
    pupil_z = (w.eye_mean_pupil - w.eye_mean_pupil_baseline_mean) / np.fmax(
        w.eye_mean_pupil_baseline_std, 0.05 * w.eye_mean_pupil_baseline_mean.abs()
    )
    pupil_z = pupil_z.where(
        ~b.flagged(w, ["eye_window_missing", "eye_window_low_coverage"])
        & np.isfinite(pupil_z)
    )
    w["test_fold"] = -1
    w["offset_z"] = np.nan
    seen = set()
    # Each participant uses the offset from their held-out fold.
    for saved in manifest["folds"]:
        fold = saved["fold"]
        split = json.loads(
            (DATA / "common" / f"fold_{fold}" / "fold_manifest.json").read_text()
        )["participants"]
        (train, validation, test) = map(
            set, (split["train"], split["validation"], split["test"])
        )
        assert not train & (test | validation) and (not test & validation)
        assert not seen & test
        seen |= test
        fit = w.episode_id.isin(saved["fit_episodes"])
        assert (
            set(w.loc[fit, "participant_id"]) == train == set(saved["fit_participants"])
        )
        reconstructed = float(
            pupil_z[fit].groupby(w.loc[fit, "participant_id"]).mean().mean()
        )
        np.testing.assert_allclose(
            reconstructed, saved["pupil_offset_z"], rtol=0, atol=1e-12
        )
        heldout = w.participant_id.isin(test)
        w.loc[heldout, "test_fold"] = fold
        w.loc[heldout, "offset_z"] = saved["pupil_offset_z"]
        fw = w.loc[heldout]
        comp = pd.DataFrame(
            {
                "eeg": np.tanh(eeg_z[heldout] / 2),
                "pupil": np.tanh(pupil_z[heldout] / 2),
                "pupilcorr": np.tanh((pupil_z[heldout] - saved["pupil_offset_z"]) / 2),
            }
        )
        for signal in ["pupil", "pupilcorr", "eeg"]:
            features = b.signal_features(fw, comp, signal).set_index(
                ["episode_id", "step_index"]
            )
            reconstructed_reward = (0.5 - (features.w_next - 0.5).abs()).fillna(0.0)
            archived = pd.read_parquet(DATA / signal / f"fold_{fold}" / "test.parquet")
            ix = pd.MultiIndex.from_frame(archived[["episode_id", "step_index"]])
            assert ix.isin(reconstructed_reward.index).all()
            observed = reconstructed_reward.reindex(ix).to_numpy()
            observed[archived.done.to_numpy(bool)] = 0.0
            np.testing.assert_allclose(
                observed, archived.reward_total, atol=1e-07, rtol=0
            )
    assert seen == set(cohort.participant_id)
    assert w.test_fold.ge(0).all() and w.offset_z.notna().all()
    w["Pupil"] = (1 + np.tanh(pupil_z / 2)) / 2
    w["Corrected pupil"] = (1 + np.tanh((pupil_z - w.offset_z) / 2)) / 2
    w["EEG"] = (1 + np.tanh(eeg_z / 2)) / 2
    signals = ["Pupil", "Corrected pupil", "EEG"]
    episode = (
        w.groupby(
            ["participant_id", "condition", "episode_id", "test_fold", "offset_z"]
        )[signals]
        .mean()
        .reset_index()
    )
    person = (
        episode.groupby(["participant_id", "condition", "test_fold", "offset_z"])[
            signals
        ]
        .mean()
        .reset_index()
    )
    assert len(person) == 38
    assert person[signals].stack().between(0, 1).all()
    summary = []
    for signal in signals:
        values = person[signal].dropna().to_numpy()
        rng = np.random.default_rng(20261215)
        bootstrap = rng.choice(values, (10000, len(values)), replace=True).mean(axis=1)
        summary.append(
            dict(
                signal=signal,
                participants=len(values),
                mean=values.mean(),
                ci_low=np.quantile(bootstrap, 0.025),
                ci_high=np.quantile(bootstrap, 0.975),
            )
        )
    summary = pd.DataFrame(summary).set_index("signal")
    plt.rcParams.update(
        {
            "font.family": "Liberation Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#555555",
            "axes.labelcolor": "#222222",
            "xtick.color": "#555555",
            "ytick.color": "#555555",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    (fig, ax) = plt.subplots(figsize=(3.3, 1.75))
    rng = np.random.default_rng(7)
    colors = {"Partial": "#1f6f9f", "Full": "#c8553d"}
    for i, signal in enumerate(signals):
        for condition, color in colors.items():
            values = (
                person.loc[person.condition.eq(condition), signal].dropna().to_numpy()
            )
            ax.scatter(
                i - 0.12 + rng.uniform(-0.1, 0.1, len(values)),
                values,
                s=10,
                color=color,
                alpha=0.5,
                linewidths=0,
                zorder=2,
                label=condition if i == 0 else None,
            )
        s = summary.loc[signal]
        ax.errorbar(
            i + 0.18,
            s["mean"],
            yerr=[[s["mean"] - s.ci_low], [s.ci_high - s["mean"]]],
            fmt="o",
            color="#222222",
            ms=4.5,
            mec="white",
            mew=0.8,
            capsize=0,
            elinewidth=1.3,
            zorder=3,
        )
    ax.axhline(0.5, color="#555555", lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(
        2.48, 0.503, "reference", color="#555555", fontsize=7, ha="right", va="bottom"
    )
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.set_xticks(range(3), signals)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("Normalized signal (0–1)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="upper right",
        ncol=2,
        columnspacing=0.8,
        frameon=False,
        fontsize=7,
        handletextpad=0.1,
        borderaxespad=0.2,
        markerscale=1.3,
    )
    for extension in ["pdf", "png", "svg"]:
        fig.savefig(
            OUT / f"signals.{extension}",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor="white",
        )
    plt.close(fig)
    print(f"Saved signal figures to {OUT}")


if __name__ == "__main__":
    main()
