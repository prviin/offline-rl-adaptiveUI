from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from . import ROOT

DATA_ROOT = Path(os.environ.get("IUI_DATA_DIR", ROOT / "data")).resolve()
ROLES = ("train", "validation", "test")
ALGORITHMS = ("cql", "iql")
POLICY_SEEDS = (42, 43, 44)
FQE_SEEDS = (201, 202, 203)
EXCLUDED = "Lux_userP10_new"
# pupilcorr: pupil adjusted using a training-fold offset.
# fused: EEG + pupil. fusedcorr: EEG + adjusted pupil.
# fused_cost_0p05: fused reward with adaptation cost c=0.05 (p means decimal point).
# accuracy, tlx, time: terminal accuracy, reverse-coded NASA-TLX, and speed rewards.
# combined_both_b1: fused + equally weighted accuracy/TLX, beta=1 and c=0.05.
# shuffled_0, shuffled_1, shuffled_2: fused rewards shuffled with three seeds.
SPECS = {
    s: {"kind": "phys", "signal": s, "cost": 0.0}
    for s in ("pupil", "pupilcorr", "eeg", "fused", "fusedcorr")
}
SPECS.update(
    {
        f"fused_cost_{tag}": {"kind": "phys", "signal": "fused", "cost": cost}
        for (tag, cost) in [("0p05", 0.05), ("0p1", 0.1), ("0p25", 0.25), ("0p5", 0.5)]
    }
)
SPECS.update(
    {o: {"kind": "outcome", "outcome": o} for o in ("accuracy", "tlx", "time")}
)
SPECS.update(
    {
        f"combined_{o}_b{tag}": {"kind": "combined", "outcome": o, "beta": beta}
        for o in ("accuracy", "tlx", "both")
        for (tag, beta) in [("0p5", 0.5), ("1", 1.0), ("2", 2.0)]
    }
)
SPECS.update(
    {f"shuffled_{s}": {"kind": "shuffle", "shuffle_seed": s} for s in range(3)}
)
SOURCE_FILES = [
    "data/compact_v4/processed/transitions.parquet",
    "data/compact_v4/processed/dataset_manifest.json",
    "data/poster/poster_task_table.csv",
    "data/poster/poster_window_table.csv",
    *[f"data/compact_v4/splits/fold_{f}.json" for f in range(5)],
    "adaptive_ui/preprocessing/folds.py",
    "adaptive_ui/modeling/train.py",
    "adaptive_ui/evaluation/fqe.py",
    "adaptive_ui/evaluation/evaluate.py",
    "adaptive_ui/preprocessing/signals.py",
    "adaptive_ui/preprocessing/state.py",
    "adaptive_ui/preprocessing/history.py",
    "adaptive_ui/preprocessing/schema.py",
]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def configure_data(path=None):
    global DATA_ROOT
    if path is not None:
        DATA_ROOT = Path(path).resolve()
    os.environ["IUI_DATA_DIR"] = str(DATA_ROOT)


def source_path(path):
    return DATA_ROOT / path[5:] if path.startswith("data/") else ROOT / path


def fingerprint():
    missing = [
        str(source_path(p)) for p in SOURCE_FILES if not source_path(p).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing prepared inputs or source files:\n" + "\n".join(missing)
        )
    return {str(p): digest(source_path(p)) for p in SOURCE_FILES}


def verify_inputs(work):
    """Check that resumed runs use the same inputs and code."""
    manifest = json.loads((work / "data/manifest.json").read_text())
    if not (work / "data/COMPLETE").exists():
        raise RuntimeError("Run prepare first.")
    if manifest["source_sha256"] != fingerprint():
        raise RuntimeError(
            "Inputs or imported model code changed since preparation. Use a new work directory."
        )
    if manifest["workflow_sha256"] != digest(Path(__file__)):
        raise RuntimeError(
            "Workflow changed since preparation. Use a new work directory to avoid mixing versions."
        )
    return manifest


def prepare(work):
    """Build all reward variants using the fixed participant splits."""
    import numpy as np
    import pandas as pd

    data = work / "data"
    if (data / "COMPLETE").exists():
        verify_inputs(work)
        return
    if data.exists():
        raise FileExistsError(
            f"Incomplete preparation at {data}. Inspect it or use a new --work-dir."
        )
    from .preprocessing import folds as p
    from .preprocessing import signals as b
    b.EWMA_ALPHA = 1.0
    from .preprocessing import state as state_builder
    fingerprint()
    raw = p.read_transitions(source_path(SOURCE_FILES[0]))
    schema = json.loads(source_path(SOURCE_FILES[1]).read_text())
    tasks = pd.read_csv(DATA_ROOT / "poster/poster_task_table.csv").set_index(
        "episode_id"
    )
    if not tasks.index.is_unique:
        raise ValueError("Duplicate task episodes")
    # Keep the same complete-outcome cohort across reward comparisons.
    raw = raw[raw.participant_id.ne(EXCLUDED)].copy()
    assert (
        raw.participant_id.nunique() == 38
        and raw.episode_id.nunique() == 183
        and (len(raw) == 8392)
    )
    assert raw.condition.isin(["Partial", "Full"]).all()
    outcomes = tasks.loc[
        raw.episode_id, ["accuracy", "tlx_raw", "response_time_seconds"]
    ]
    assert np.isfinite(outcomes.to_numpy(float)).all()
    assert (
        outcomes.accuracy.isin([0, 0.5, 1]).all()
        and outcomes.tlx_raw.between(1, 10).all()
    )
    assert outcomes.response_time_seconds.ge(0).all()
    assert raw.groupby("episode_id").done.sum().eq(1).all()
    (family, exact, encoding, encoding_index) = p.manifest_action_schemas(schema)
    (features, groups) = p.manifest_state_columns(
        schema, raw, interface_encoding_ids=encoding, family_action_labels=family
    )
    reference = tasks[tasks.condition.eq("Baseline")]
    assert reference.participant_id.nunique() == 19
    assert not set(reference.participant_id) & set(raw.participant_id)
    eligible_episodes = set(raw.episode_id) | set(reference.index)
    w = pd.read_csv(DATA_ROOT / "poster/poster_window_table.csv", low_memory=False)
    w = (
        w[w.episode_id.isin(eligible_episodes)]
        .sort_values(["episode_id", "step_index"])
        .reset_index(drop=True)
    )
    assert EXCLUDED not in set(w.participant_id) and "Lux_userB1_new" not in set(
        w.participant_id
    )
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
    components = pd.DataFrame(
        {"eeg": np.tanh(eeg_z / 2), "pupil": np.tanh(pupil_z / 2)}
    )
    lookup = state_builder.state_lookup(w, components, b, 1.0)
    keys = pd.MultiIndex.from_frame(raw[["episode_id", "step_index"]])
    assert keys.isin(lookup.index).all()
    raw[lookup.columns] = lookup.reindex(keys).to_numpy()
    fused_features = b.signal_features(w, components, "fused")
    baseline = fused_features.condition.eq("Baseline") & fused_features.episode_id.isin(
        reference.index
    )
    # Baseline participants set the cost scale only.
    sigma = float(fused_features.loc[baseline, "raw_change"].std(ddof=1))
    assert np.isfinite(sigma) and sigma > 0
    raw[
        ["reward_workload_change", "cost_adaptation", "cost_magnitude", "reward_total"]
    ] = 0.0
    data.mkdir(parents=True)
    raw[["participant_id", "condition", "episode_id"]].drop_duplicates().to_csv(
        data / "cohort.csv", index=False
    )
    audit = {
        "participants": 38,
        "episodes": 183,
        "decisions": 8392,
        "baseline_reference_participants": 19,
        "baseline_sigma": sigma,
        "excluded_participant": EXCLUDED,
        "source_sha256": fingerprint(),
        "workflow_sha256": digest(Path(__file__)),
        "policy_seeds": list(POLICY_SEEDS),
        "fqe_seeds": list(FQE_SEEDS),
        "specs": SPECS,
        "combination_beta0_alias": "fused_cost_0p05",
        "folds": [],
        "notes": [
            "19 Baseline participants estimate the cost scale only, not policy/FQE training or evaluation.",
            "Existing participant fold assignments retained after exclusion.",
            "Every feature preprocessor and empirical support mask is refitted from retained training participants.",
            "Pupil offsets and combination scaling use training participants only.",
            "Shuffle follows the original within-participant, within-split recipe, including terminal positions.",
            "For adjusted pupil, 0.5 is the transformed reference, not the unadjusted resting value.",
        ],
    }
    heldout_people = []
    for fold in range(5):
        split = json.loads(
            (DATA_ROOT / f"compact_v4/splits/fold_{fold}.json").read_text()
        )
        people = {r: set(split[r]["participants"]) - {EXCLUDED} for r in ROLES}
        assert set.union(*people.values()) == set(raw.participant_id)
        assert all(
            (
                not people[a] & people[c]
                for (a, c) in [
                    ("train", "test"),
                    ("train", "validation"),
                    ("validation", "test"),
                ]
            )
        )
        heldout_people.extend(people["test"])
        train = raw[raw.participant_id.isin(people["train"])]
        stats = p.fit_preprocessor(train, features, p.feature_group_lookup(groups))
        counts = lambda series, n: (
            series.value_counts().reindex(range(n), fill_value=0).to_numpy(int)
        )
        family_counts = counts(train.family_action_id, len(family))
        exact_counts = counts(train.exact_action_id, len(exact))
        selector_train = train[p.as_bool_series(train.exact_selector_required)]
        selector_counts = counts(
            selector_train.exact_selector_target_encoding_index.astype(int),
            len(encoding),
        )
        assert family_counts[family.index("NOOP")] > 0
        base = data / "common" / f"fold_{fold}"
        base.mkdir(parents=True)
        role_audits = {}
        for role in ROLES:
            role_audits[role] = p.prepare_role(
                raw,
                fold,
                role,
                people[role],
                features,
                stats,
                family,
                exact,
                encoding,
                encoding_index,
                (family_counts > 0).astype("int8"),
                (exact_counts > 0).astype("int8"),
                (selector_counts > 0).astype("int8"),
                base,
            )
        preprocessor = dict(
            feature_order=features,
            feature_groups=groups,
            feature_stats=[asdict(s) for s in stats],
            fit_partition="training current states only",
        )
        manifest = dict(
            fold=fold,
            participants={r: sorted(v) for (r, v) in people.items()},
            state_dimension=49,
            state_schema_version=schema["state_schema_version"],
            state_feature_order=features,
            state_feature_groups=groups,
            family_action_labels=family,
            exact_action_labels=exact,
            selector_encoding_ids=encoding,
            role_audits=role_audits,
            support={
                "family_counts": family_counts.tolist(),
                "family_mask": (family_counts > 0).astype(int).tolist(),
                "exact_counts": exact_counts.tolist(),
                "selector_counts": selector_counts.tolist(),
            },
        )
        write_json(base / "preprocessor.json", preprocessor)
        write_json(base / "fold_manifest.json", manifest)
        fit = w.episode_id.isin(set(train.episode_id))
        assert set(w.loc[fit, "participant_id"]) == people["train"]
        # Average within participants first, using training data only.
        offset = float(pupil_z[fit].groupby(w.loc[fit, "participant_id"]).mean().mean())
        assert np.isfinite(offset)
        comps = components.copy()
        comps["pupilcorr"] = np.tanh((pupil_z - offset) / 2)
        physiological = {}
        for signal in ("pupil", "pupilcorr", "eeg", "fused", "fusedcorr"):
            f = b.signal_features(w, comps, signal).set_index(
                ["episode_id", "step_index"]
            )
            physiological[signal] = (0.5 - (f.w_next - 0.5).abs()).fillna(0.0)
        frames = {}
        for role in ROLES:
            d = pd.read_parquet(base / f"{role}.parquet")
            with np.load(base / f"{role}_arrays.npz") as z:
                payload = {k: z[k].copy() for k in z.files}
            assert d.groupby("episode_id").done.sum().eq(1).all()
            k = pd.MultiIndex.from_frame(d[["episode_id", "step_index"]])
            phys = {
                s: values.reindex(k).to_numpy(float)
                for (s, values) in physiological.items()
            }
            done = d.done.to_numpy(bool)
            for v in phys.values():
                v[done] = 0.0
                assert np.isfinite(v).all()
            t = tasks.loc[d.episode_id]
            term = {
                "accuracy": np.where(done, t.accuracy, 0.0),
                "tlx": np.where(done, (10 - t.tlx_raw) / 9, 0.0),
                "time": np.where(
                    done, 1 - t.response_time_seconds.clip(upper=300) / 300, 0.0
                ),
            }
            term["both"] = (term["accuracy"] + term["tlx"]) / 2
            adapt = d.family_action_label.ne("NOOP").to_numpy(float)
            frames[role] = (d, payload, phys, term, adapt)
        (tr, _, phys, term, _) = frames["train"]
        discount = 0.99 ** tr.groupby("episode_id", sort=False).cumcount().to_numpy()
        returns_sd = lambda r: (
            pd.Series(discount * r).groupby(tr.episode_id.to_numpy()).sum().std(ddof=1)
        )
        # Match outcome and physiological return spreads on training episodes.
        scales = {
            o: float(returns_sd(phys["fused"]) / returns_sd(term[o]))
            for o in ("accuracy", "tlx", "both")
        }
        assert all((np.isfinite(s) and s > 0 for s in scales.values()))
        fold_audit = dict(
            fold=fold,
            pupil_offset_z=offset,
            fit_participants=sorted(people["train"]),
            fit_episodes=sorted(train.episode_id.unique()),
            combination_scales=scales,
            role_audits=role_audits,
        )
        audit["folds"].append(fold_audit)
        for variant, spec in SPECS.items():
            target = data / variant / f"fold_{fold}"
            target.mkdir(parents=True)
            variant_audits = {}
            for role_index, role in enumerate(ROLES):
                (original, payload, phys, term, adapt) = frames[role]
                d = original.copy()
                cost = np.zeros(len(d))
                if spec["kind"] == "phys":
                    component = phys[spec["signal"]].copy()
                    cost = spec["cost"] * sigma * adapt
                elif spec["kind"] == "outcome":
                    component = term[spec["outcome"]].copy()
                elif spec["kind"] == "combined":
                    component = (
                        phys["fused"]
                        + spec["beta"] * scales[spec["outcome"]] * term[spec["outcome"]]
                    )
                    cost = 0.05 * sigma * adapt
                else:
                    component = phys["fused"].copy()
                    rng = np.random.default_rng(
                        100000 * fold + 100 * role_index + spec["shuffle_seed"]
                    )
                    # Shuffle within each participant and split.
                    for _, ix in d.groupby("participant_id", sort=True).groups.items():
                        ix = np.asarray(ix)
                        component[ix] = rng.permutation(component[ix])
                        np.testing.assert_array_equal(
                            np.sort(component[ix]), np.sort(phys["fused"][ix])
                        )
                reward = (component - cost).astype("float32")
                assert np.isfinite(reward).all()
                d["reward_workload_change"] = component
                d["cost_adaptation"] = cost
                d["cost_magnitude"] = 0.0
                d["reward_total"] = reward
                d.to_parquet(target / f"{role}.parquet", index=False)
                np.savez_compressed(
                    target / f"{role}_arrays.npz", **dict(payload, reward=reward)
                )
                variant_audits[role] = dict(
                    role_audits[role],
                    reward_mean=float(reward.mean()),
                    reward_std=float(reward.std(ddof=1)),
                )
            write_json(target / "preprocessor.json", preprocessor)
            write_json(
                target / "fold_manifest.json",
                dict(
                    manifest,
                    role_audits=variant_audits,
                    reward_spec=spec,
                    training_only_parameters=fold_audit,
                ),
            )
            write_json(target / "audit.json", variant_audits)
    assert len(heldout_people) == 38 and len(set(heldout_people)) == 38
    write_json(data / "manifest.json", audit)
    (data / "COMPLETE").write_text(
        "38 participants, 183 episodes, 8392 decisions. All fold preprocessing rebuilt.\n"
    )
    print(
        "Prepared 24 unique reward configurations. The combination beta=0 reference reuses fused_cost_0p05.",
        flush=True,
    )


def native_job(work, variant, fold, device):
    """Train one reward/fold combination and evaluate its selected policies."""
    import pandas as pd

    dest = work / "runs" / variant / f"fold_{fold}"
    if (dest / "COMPLETE").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    folds = work / "data" / variant
    commands = [
        [
            sys.executable,
            "-m",
            "adaptive_ui.modeling.train",
            "--folds-dir",
            str(folds),
            "--output-dir",
            str(dest / "policies"),
            "--folds",
            str(fold),
            "--algorithms",
            "cql,iql",
            "--seeds",
            "42,43,44",
            "--training-steps",
            "3000",
            "--device",
            device,
        ],
        [
            sys.executable,
            "-m",
            "adaptive_ui.evaluation.evaluate",
            "--folds-dir",
            str(folds),
            "--policies-dir",
            str(dest / "policies"),
            "--output-dir",
            str(dest / "fqe"),
            "--folds",
            str(fold),
            "--algorithms",
            "cql,iql",
            "--policy-seeds",
            "42,43,44",
            "--selection-fqe-seeds",
            "101,102",
            "--final-fqe-seeds",
            "201,202,203",
            "--gamma",
            ".99",
            "--selection-rule",
            "mean",
            "--reliability-mode",
            "report",
            "--device",
            device,
        ],
    ]
    write_json(dest / "commands.json", commands)
    with (dest / "run.log").open("a") as log:
        if not (dest / "TRAIN_COMPLETE").exists():
            subprocess.run(
                commands[0], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True
            )
            (dest / "TRAIN_COMPLETE").touch()
        subprocess.run(
            commands[1], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    selected = pd.read_csv(dest / "fqe/selected_checkpoints.csv")
    assert len(selected) == 6 and set(selected.policy_seed) == set(POLICY_SEEDS)
    values = pd.read_csv(dest / "fqe/test_participant_values.csv")
    assert EXCLUDED not in set(values.participant_id)
    (dest / "COMPLETE").touch()
    print(f"Completed {variant}, fold {fold}", flush=True)


def selection(work, variant, fold):
    import pandas as pd

    root = work / "runs" / variant / f"fold_{fold}"
    if not (root / "COMPLETE").exists():
        raise RuntimeError(f"Native evaluation incomplete: {root}")
    return pd.read_csv(root / "fqe/selected_checkpoints.csv")


def evaluation_jobs(work):
    """List common-outcome evaluations without changing selected checkpoints."""
    jobs = []
    for objective in ("accuracy", "tlx", "fused"):
        variants = (
            list(SPECS)
            if objective != "fused"
            else ["fused", "shuffled_0", "shuffled_1", "shuffled_2"]
        )
        for fold in range(5):
            for fqe_seed in FQE_SEEDS:
                jobs.append(
                    dict(
                        objective=objective,
                        fold=fold,
                        variant="always_noop",
                        algorithm="always_noop",
                        policy_seed=-1,
                        fqe_seed=fqe_seed,
                        checkpoint="",
                    )
                )
            for variant in variants:
                for row in selection(work, variant, fold).itertuples():
                    for fqe_seed in FQE_SEEDS:
                        jobs.append(
                            dict(
                                objective=objective,
                                fold=fold,
                                variant=variant,
                                algorithm=row.policy,
                                policy_seed=int(row.policy_seed),
                                fqe_seed=fqe_seed,
                                checkpoint=row.checkpoint_path,
                            )
                        )
    assert len(jobs) == 4725
    return jobs


def common_worker(work, index, count, device_name):
    """Evaluate assigned policies under shared reward definitions."""
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from .evaluation.evaluate import fqe_core as fqe
    device = fqe.resolve_device(device_name)
    config = fqe.FQEConfig(
        (256, 256),
        0.0003,
        0.0001,
        512,
        1000,
        0.99,
        0.005,
        10.0,
        "participant_balanced",
        250,
    )
    dest = work / "evaluation"
    dest.mkdir(exist_ok=True)
    cache = {}
    for number, job in enumerate(evaluation_jobs(work)):
        if number % count != index:
            continue
        tag = f"{job['objective']}__{job['variant']}__f{job['fold']}__{job['algorithm']}__p{job['policy_seed']}__q{job['fqe_seed']}"
        out = dest / f"{tag}.csv"
        if out.exists():
            continue
        key = (job["objective"], job["fold"])
        if key not in cache:
            folder = work / "data" / job["objective"] / f"fold_{job['fold']}"
            cache[key] = (
                fqe.load_eval_arrays(folder, "train"),
                fqe.load_eval_arrays(folder, "test"),
            )
        (train, test) = cache[key]
        assert not set(train.participant_id) & set(test.participant_id)
        if job["variant"] == "always_noop":
            policy = fqe.AlwaysNoopPolicy(train.noop_action_id)
        else:
            (policy, _) = fqe.load_learned_policy(
                Path(job["checkpoint"]), train, device
            )
        (q, history) = fqe.train_fqe(train, policy, config, job["fqe_seed"], device)
        (rows, metrics) = fqe.evaluate_initial_values(
            q, policy, test, job["fold"], job["fqe_seed"], device
        )
        rows["variant"] = job["variant"]
        rows["objective"] = job["objective"]
        assert np.isfinite(rows.value_total).all()
        diagnostics = fqe.bellman_rmse(q, policy, test, 0.99, device)
        write_json(
            dest / f"{tag}.json",
            dict(
                job,
                history=history,
                metrics=metrics,
                heldout_bellman=diagnostics,
                device=str(device),
                checkpoint_sha256=digest(job["checkpoint"])
                if job["checkpoint"]
                else None,
            ),
        )
        tmp = out.with_suffix(".tmp")
        rows.to_csv(tmp, index=False)
        tmp.replace(out)
        print(f"Evaluated {tag}", flush=True)


def launch(work, stage, workers, device, gpus):
    verify_inputs(work)
    logs = work / "logs"
    logs.mkdir(exist_ok=True)
    gpu_ids = [s for s in gpus.split(",") if s]
    if gpu_ids and len(gpu_ids) != workers:
        raise ValueError("Supply one GPU ID per worker.")
    processes = []
    try:
        for index in range(workers):
            env = dict(
                os.environ,
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                PYTHONUNBUFFERED="1",
            )
            if gpu_ids:
                env["CUDA_VISIBLE_DEVICES"] = gpu_ids[index]
            log = (logs / f"{stage}_worker{index}.log").open("a")
            cmd = [
                sys.executable,
                "-m",
                "adaptive_ui.workflow",
                "_" + stage,
                "--work-dir",
                str(work),
                "--device",
                device,
                "--worker-index",
                str(index),
                "--workers",
                str(workers),
            ]
            processes.append(
                (
                    subprocess.Popen(
                        cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
                    ),
                    log,
                )
            )
        errors = []
        for index, (process, log) in enumerate(processes):
            code = process.wait()
            log.close()
            if code:
                errors.append(index)
        if errors:
            raise RuntimeError(
                f"{stage} workers failed: {errors}. Inspect logs. No incomplete results are reported."
            )
    finally:
        for process, log in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
            if not log.closed:
                log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "stage",
        choices=[
            "plan",
            "prepare",
            "train",
            "evaluate",
            "summarize",
            "all",
            "_train",
            "_evaluate",
        ],
    )
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gpus", default="")
    parser.add_argument("--worker-index", type=int, default=0)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    configure_data(args.data_dir)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not 0 <= args.worker_index < args.workers:
        parser.error("Invalid worker index")
    if args.stage == "plan":
        print(
            json.dumps(
                {
                    "participants": 38,
                    "episodes": 183,
                    "baseline_reference": 19,
                    "unique_training_rewards": len(SPECS),
                    "native_fold_jobs": 120,
                    "policy_training_runs": 720,
                    "common_evaluator_fits": 4725,
                    "policy_seeds": POLICY_SEEDS,
                    "reward_specs": SPECS,
                },
                indent=2,
            )
        )
        return
    if args.stage in ("prepare", "all"):
        prepare(work)
    if args.stage in ("train", "all"):
        launch(work, "train", args.workers, args.device, args.gpus)
    if args.stage in ("evaluate", "all"):
        launch(work, "evaluate", args.workers, args.device, args.gpus)
    if args.stage in ("summarize", "all"):
        from .evaluation.report import summarize

        verify_inputs(work)
        summarize(work)
    if args.stage == "_train":
        verify_inputs(work)
        for index, (variant, fold) in enumerate(
            ((v, f) for v in SPECS for f in range(5))
        ):
            if index % args.workers == args.worker_index:
                native_job(work, variant, fold, args.device)
    if args.stage == "_evaluate":
        verify_inputs(work)
        common_worker(work, args.worker_index, args.workers, args.device)


if __name__ == "__main__":
    main()
