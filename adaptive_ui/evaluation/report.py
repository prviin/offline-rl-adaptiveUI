from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests
from ..workflow import (
    SPECS,
    POLICY_SEEDS,
    EXCLUDED,
    selection,
    evaluation_jobs,
    write_json,
)


def estimate(x):
    """Bootstrap paired participant means and run a two-sided sign-flip test."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(
            n_participants=0, mean=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan
        )
    rng = np.random.default_rng(20261215)
    means = rng.choice(x, (10000, len(x)), replace=True).mean(axis=1)
    observed = abs(x.mean())
    exceed = 0
    for _ in range(20):
        null = (rng.choice([-1.0, 1.0], (5000, len(x))) * x).mean(axis=1)
        exceed += int((abs(null) >= observed - 1e-15).sum())
    return dict(
        n_participants=len(x),
        mean=float(x.mean()),
        ci_low=float(np.quantile(means, 0.025)),
        ci_high=float(np.quantile(means, 0.975)),
        p=(1 + exceed) / 100001,
    )


def holm(table, groups):
    """Correct p-values within each specified comparison family."""
    table = table.copy()
    table["p_holm"] = np.nan
    for _, ix in table.groupby(groups, dropna=False).groups.items():
        good = table.loc[ix, "p"].dropna()
        if len(good):
            table.loc[good.index, "p_holm"] = multipletests(good, method="holm")[1]
    return table


def support(work, out):
    """Measure how often nearby training states contain each selected action."""
    from .evaluate import fqe_core as fqe
    torch.set_num_threads(1)
    device = torch.device("cpu")
    records = []
    checkpoints = []
    for fold in range(5):
        folder = work / "data/common" / f"fold_{fold}"
        train = fqe.load_eval_arrays(folder, "train")
        test = fqe.load_eval_arrays(folder, "test")
        assert not set(train.participant_id) & set(test.participant_id)
        manifest = json.loads((folder / "fold_manifest.json").read_text())
        groups = manifest["state_feature_groups"]
        # Compare states using task context, interface state, and adaptation history.
        features = sum((groups[g] for g in ("context", "interface", "history")), [])
        ix = [train.feature_names.index(s) for s in features]
        neighbors = (
            NearestNeighbors(n_neighbors=100, algorithm="brute", n_jobs=1)
            .fit(train.state[:, ix])
            .kneighbors(test.state[:, ix], return_distance=False)
        )
        neighbor_actions = train.action[neighbors]
        for variant in SPECS:
            policies = [("logged", -1, None), ("always_noop", -1, None)]
            for row in selection(work, variant, fold).itertuples():
                (policy, _) = fqe.load_learned_policy(
                    Path(row.checkpoint_path), train, device
                )
                policies.append((row.policy, row.policy_seed, policy))
                checkpoints.append(
                    dict(
                        variant=variant,
                        fold=fold,
                        algorithm=row.policy,
                        policy_seed=row.policy_seed,
                        checkpoint_step=row.checkpoint_step,
                        validation_selection_score=row.selection_score,
                    )
                )
            for name, seed, policy in policies:
                if name == "logged":
                    actions = test.action
                elif name == "always_noop":
                    actions = np.full(len(test.state), test.noop_action_id)
                else:
                    with torch.no_grad():
                        probabilities = policy.probabilities(
                            torch.from_numpy(test.state),
                            torch.as_tensor(test.available_mask, dtype=torch.bool),
                        )
                    actions = probabilities.argmax(dim=1).cpu().numpy()
                    assert test.available_mask[np.arange(len(actions)), actions].all()
                for k in (25, 50, 100):
                    local = (neighbor_actions[:, :k] == actions[:, None]).mean(axis=1)
                    d = pd.DataFrame(
                        dict(
                            participant_id=test.participant_id,
                            local=local,
                            weak=local < 0.05,
                            zero=local == 0,
                            adapt=actions != test.noop_action_id,
                        )
                    )
                    for scope, selected in [("all", d), ("adaptations", d[d.adapt])]:
                        for participant, g in selected.groupby("participant_id"):
                            records.append(
                                dict(
                                    variant=variant,
                                    fold=fold,
                                    policy=name,
                                    policy_seed=seed,
                                    k=k,
                                    scope=scope,
                                    participant_id=participant,
                                    decisions=len(g),
                                    weak_support_rate=g.weak.mean(),
                                    zero_support_rate=g.zero.mean(),
                                    mean_support=g.local.mean(),
                                    adaptation_rate=g.adapt.mean(),
                                )
                            )
        print(f"Support diagnostics complete for fold {fold}", flush=True)
    detail = pd.DataFrame(records)
    detail.to_csv(out / "R3_action_support_participant_seeds.csv", index=False)
    metrics = [
        "weak_support_rate",
        "zero_support_rate",
        "mean_support",
        "adaptation_rate",
    ]
    per = (
        detail.groupby(["variant", "policy", "k", "scope", "participant_id"])[metrics]
        .mean()
        .reset_index()
    )
    summaries = []
    for key, g in per.groupby(["variant", "policy", "k", "scope"]):
        rng = np.random.default_rng(20261215)
        for metric in metrics:
            x = g[metric].to_numpy()
            boot = rng.choice(x, (10000, len(x)), replace=True).mean(axis=1)
            summaries.append(
                dict(
                    zip(["variant", "policy", "k", "scope"], key),
                    metric=metric,
                    n_participants=len(x),
                    mean=x.mean(),
                    ci_low=np.quantile(boot, 0.025),
                    ci_high=np.quantile(boot, 0.975),
                )
            )
    pd.DataFrame(summaries).to_csv(out / "R3_action_support.csv", index=False)
    selected = pd.DataFrame(checkpoints)
    selected.to_csv(out / "R4_selected_checkpoints.csv", index=False)
    selected.assign(final_step=selected.checkpoint_step.eq(3000)).groupby(
        ["variant", "algorithm"]
    ).agg(
        selected_runs=("checkpoint_step", "size"),
        median_step=("checkpoint_step", "median"),
        minimum_step=("checkpoint_step", "min"),
        maximum_step=("checkpoint_step", "max"),
        fraction_at_final_step=("final_step", "mean"),
    ).reset_index().to_csv(out / "R4_checkpoint_summary.csv", index=False)
    return per


def native_values(work, out):
    values = []
    changes = []
    for variant in SPECS:
        for fold in range(5):
            selection(work, variant, fold)
            path = (
                work / "runs" / variant / f"fold_{fold}/fqe/test_participant_values.csv"
            )
            d = pd.read_csv(path)
            d["variant"] = variant
            values.append(d)
    all_values = pd.concat(values, ignore_index=True)
    assert EXCLUDED not in set(all_values.participant_id)
    all_values.to_csv(out / "native_participant_seed_values.csv", index=False)
    per = (
        all_values.groupby(["variant", "policy", "participant_id"])
        .value_total_mean.mean()
        .reset_index()
    )
    for variant, d in per.groupby("variant"):
        wide = d.pivot(
            index="participant_id", columns="policy", values="value_total_mean"
        )
        assert len(wide) == 38
        for algo in ("cql", "iql"):
            diff = wide[algo] - wide.always_noop
            row = estimate(diff)
            sd = float(diff.std(ddof=1))
            changes.append(
                dict(
                    variant=variant,
                    algorithm=algo,
                    sd_difference=sd,
                    standardized_difference=row["mean"] / sd,
                    standardized_ci_low=row["ci_low"] / sd,
                    standardized_ci_high=row["ci_high"] / sd,
                    **row,
                )
            )
    table = holm(pd.DataFrame(changes), ["variant"])
    return (all_values, per, table)


def common_values(work, out):
    """Average evaluator seeds, episodes, and policy seeds within participant."""
    files = sorted((work / "evaluation").glob("*.csv"))
    jobs = evaluation_jobs(work)
    assert len(files) == len(jobs) == 4725, (
        f"Incomplete common evaluation: {len(files)}/4725"
    )
    all_values = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    assert EXCLUDED not in set(all_values.participant_id)
    keys = ["objective", "variant", "policy", "policy_seed", "fqe_seed", "episode_id"]
    assert not all_values.duplicated(keys).any()
    coverage = all_values.groupby(
        ["objective", "variant", "policy", "policy_seed", "fqe_seed"]
    ).agg(
        episodes=("episode_id", "nunique"), participants=("participant_id", "nunique")
    )
    assert coverage.episodes.eq(183).all() and coverage.participants.eq(38).all()
    per_seed = (
        all_values.groupby(
            [
                "objective",
                "variant",
                "policy",
                "policy_seed",
                "participant_id",
                "episode_id",
            ]
        )
        .value_total.mean()
        .groupby(["objective", "variant", "policy", "policy_seed", "participant_id"])
        .mean()
        .reset_index()
    )
    per_seed.to_csv(out / "common_participant_seed_values.csv", index=False)
    per = (
        per_seed.groupby(["objective", "variant", "policy", "participant_id"])
        .value_total.mean()
        .reset_index()
    )
    rows = []
    for objective, d in per.groupby("objective"):
        base = d[d.variant.eq("always_noop")].set_index("participant_id").value_total
        for (variant, algo), g in d[~d.variant.eq("always_noop")].groupby(
            ["variant", "policy"]
        ):
            v = g.set_index("participant_id").value_total
            assert len(v) == 38 and v.index.equals(base.index)
            rows.append(
                dict(
                    objective=objective,
                    variant=variant,
                    algorithm=algo,
                    **estimate(v - base),
                )
            )
    holm(pd.DataFrame(rows), ["objective"]).to_csv(
        out / "R1_R4_common_outcomes.csv", index=False
    )
    return (per_seed, per)


def algorithm_comparisons(native, common, support_per, out):
    rows = []
    for variant, d in native.groupby("variant"):
        wide = d.pivot(
            index="participant_id", columns="policy", values="value_total_mean"
        )
        rows.append(
            dict(
                objective="native_reward",
                variant=variant,
                **estimate(wide.cql - wide.iql),
            )
        )
    for (objective, variant), d in common[~common.variant.eq("always_noop")].groupby(
        ["objective", "variant"]
    ):
        wide = d.pivot(index="participant_id", columns="policy", values="value_total")
        rows.append(
            dict(objective=objective, variant=variant, **estimate(wide.cql - wide.iql))
        )
    holm(pd.DataFrame(rows), ["objective"]).to_csv(
        out / "R4_paired_CQL_minus_IQL.csv", index=False
    )
    rates = support_per[
        support_per.k.eq(50)
        & support_per.scope.eq("all")
        & support_per.policy.isin(["cql", "iql"])
    ]
    wide = rates.pivot(
        index="participant_id", columns=["variant", "policy"], values="adaptation_rate"
    )
    rows = []
    for outcome in ("accuracy", "tlx", "both"):
        (high, low) = (f"combined_{outcome}_b2", f"combined_{outcome}_b0p5")
        difference = (
            wide[high, "cql"]
            - wide[low, "cql"]
            - (wide[high, "iql"] - wide[low, "iql"])
        )
        rows.append(
            dict(
                outcome=outcome,
                family="three_adaptation_interactions",
                **estimate(difference),
            )
        )
    holm(pd.DataFrame(rows), ["family"]).to_csv(
        out / "R4_algorithm_by_weight_adaptation.csv", index=False
    )


def shuffled_comparisons(native, common, out):
    """Compare original and shuffled policies using paired participants."""
    rows = []
    original = native[native.variant.eq("fused")].pivot(
        index="participant_id", columns="policy", values="value_total_mean"
    )
    controls = {
        s: native[native.variant.eq(f"shuffled_{s}")].pivot(
            index="participant_id", columns="policy", values="value_total_mean"
        )
        for s in range(3)
    }
    for algo in ("cql", "iql"):
        real = original[algo] - original.always_noop
        shuffled = {s: d[algo] - d.always_noop for (s, d) in controls.items()}
        for s in (0, 1, 2, "pooled"):
            control = sum(shuffled.values()) / 3 if s == "pooled" else shuffled[s]
            rows.append(
                dict(
                    objective="native_rewards_diagnostic",
                    algorithm=algo,
                    control=str(s),
                    **estimate(real - control),
                )
            )
    for (objective, algo), d in common[common.policy.isin(["cql", "iql"])].groupby(
        ["objective", "policy"]
    ):
        wide = d.pivot(index="participant_id", columns="variant", values="value_total")
        for s in (0, 1, 2, "pooled"):
            control = (
                wide[[f"shuffled_{i}" for i in range(3)]].mean(axis=1)
                if s == "pooled"
                else wide[f"shuffled_{s}"]
            )
            rows.append(
                dict(
                    objective=objective,
                    algorithm=algo,
                    control=str(s),
                    **estimate(wide.fused - control),
                )
            )
    holm(pd.DataFrame(rows), ["objective"]).to_csv(
        out / "R1_original_vs_shuffled.csv", index=False
    )


def summarize(work):
    for v in SPECS:
        for f in range(5):
            selection(work, v, f)
    if len(list((work / "evaluation").glob("*.csv"))) != 4725:
        raise RuntimeError(
            "Common evaluations incomplete. Run evaluate before summarize."
        )
    out = work / "results"
    out.mkdir(exist_ok=True)
    (native_seed, native, native_summary) = native_values(work, out)
    (common_seed, common) = common_values(work, out)
    support_per = support(work, out)
    rates = (
        support_per[
            support_per.k.eq(50)
            & support_per.scope.eq("all")
            & support_per.policy.isin(["cql", "iql"])
        ]
        .groupby(["variant", "policy"])
        .adaptation_rate.mean()
        .rename("adaptation_rate")
        .reset_index()
        .rename(columns={"policy": "algorithm"})
    )
    native_summary = native_summary.merge(
        rates, on=["variant", "algorithm"], validate="one_to_one"
    )
    native_summary.to_csv(out / "native_rewards.csv", index=False)
    combo = native_summary[
        native_summary.variant.str.startswith("combined_")
        | native_summary.variant.eq("fused_cost_0p05")
    ].copy()
    assert len(combo) == 20
    combo.to_csv(out / "R4_all_ten_combinations.csv", index=False)
    seed_rows = []
    for variant, d in native_seed.groupby("variant"):
        base = (
            d[d.policy.eq("always_noop")]
            .groupby("participant_id")
            .value_total_mean.mean()
        )
        for (algo, seed), g in d[d.policy.isin(["cql", "iql"])].groupby(
            ["policy", "policy_seed"]
        ):
            diff = g.set_index("participant_id").value_total_mean - base
            seed_rows.append(
                dict(
                    variant=variant,
                    algorithm=algo,
                    policy_seed=seed,
                    mean_advantage=diff.mean(),
                    participant_sd=diff.std(ddof=1),
                )
            )
    pd.DataFrame(seed_rows).to_csv(out / "R4_seed_variation.csv", index=False)
    algorithm_comparisons(native, common, support_per, out)
    shuffled_comparisons(native, common, out)
    manifest = json.loads((work / "data/manifest.json").read_text())
    pd.DataFrame(
        [
            dict(
                fold=d["fold"],
                offset_z=d["pupil_offset_z"],
                fit_participants=len(d["fit_participants"]),
                fit_episodes=len(d["fit_episodes"]),
                heldout_used=False,
                unadjusted_z_at_adjusted_reference=d["pupil_offset_z"],
            )
            for d in manifest["folds"]
        ]
    ).to_csv(out / "R4_pupil_training_only.csv", index=False)
    write_json(
        out / "COMPLETE.json",
        dict(
            participants=38,
            episodes=183,
            unique_rewards=24,
            policy_seeds=list(POLICY_SEEDS),
            common_fqe_fits=4725,
        ),
    )
    print(f"Analysis complete: {out}", flush=True)
