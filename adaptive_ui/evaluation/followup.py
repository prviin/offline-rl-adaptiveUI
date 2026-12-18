from __future__ import annotations
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from ..workflow import (
    ROOT,
    SPECS,
    POLICY_SEEDS,
    FQE_SEEDS,
    EXCLUDED,
    digest,
    verify_inputs,
    write_json,
    configure_data,
)

SCOPES = ("native", "accuracy", "tlx")
ALGORITHMS = ("cql", "iql")
FINAL_STEP = 3000
FQE_CONFIG = dict(
    hidden_sizes=(256, 256),
    learning_rate=0.0003,
    weight_decay=0.0001,
    batch_size=512,
    training_steps=1000,
    gamma=0.99,
    target_tau=0.005,
    gradient_clip_norm=10.0,
    sampling="participant_balanced",
    log_every=250,
)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def tag(job):
    return f"{job['objective']}__{job['variant']}__f{job['fold']}__{job['algorithm']}__p{job['policy_seed']}__q{job['fqe_seed']}"


def make_plan(work):
    verify_inputs(work)
    if not (work / "results/COMPLETE.json").exists():
        raise RuntimeError("Complete the original workflow and summary first.")
    checkpoints = []
    files = {
        work / "results/common_participant_seed_values.csv",
        work / "results/COMPLETE.json",
        work / "data/cohort.csv",
    }
    jobs = []
    for variant in SPECS:
        for fold in range(5):
            native = work / "runs" / variant / f"fold_{fold}"
            if not (native / "COMPLETE").exists():
                raise RuntimeError(f"Incomplete native evaluation: {native}")
            selection_path = native / "fqe/selected_checkpoints.csv"
            files.update([selection_path, native / "fqe/test_episode_values.csv"])
            selected = read_csv(selection_path)
            identities = {(r["policy"], int(r["policy_seed"])) for r in selected}
            if len(selected) != 6 or identities != set(
                itertools.product(ALGORITHMS, POLICY_SEEDS)
            ):
                raise ValueError(f"Incomplete policy selections: {selection_path}")
            for row in selected:
                checkpoint = Path(row["checkpoint_path"])
                final = checkpoint.with_name("checkpoint_step_003000.pt")
                if not final.exists():
                    raise FileNotFoundError(final)
                files.update([checkpoint, final])
                record = dict(
                    variant=variant,
                    fold=fold,
                    algorithm=row["policy"],
                    policy_seed=int(row["policy_seed"]),
                    selected_step=int(row["checkpoint_step"]),
                    selected_checkpoint=str(checkpoint),
                    final_checkpoint=str(final),
                )
                record["reuse_selected"] = record["selected_step"] == FINAL_STEP
                if record["reuse_selected"] and checkpoint.resolve() != final.resolve():
                    if digest(checkpoint) != digest(final):
                        raise ValueError(
                            "Selected final checkpoint differs from final checkpoint file."
                        )
                checkpoints.append(record)
                for objective in dict.fromkeys((variant, "accuracy", "tlx")):
                    for seed in FQE_SEEDS:
                        job = dict(record, objective=objective, fqe_seed=seed)
                        if not record["reuse_selected"]:
                            jobs.append(job)
                        if objective in ("accuracy", "tlx"):
                            files.update(
                                [
                                    work / "evaluation" / (tag(job) + ".csv"),
                                    work / "evaluation" / (tag(job) + ".json"),
                                ]
                            )
                for objective in ("accuracy", "tlx"):
                    for seed in FQE_SEEDS:
                        base = dict(
                            objective=objective,
                            variant="always_noop",
                            fold=fold,
                            algorithm="always_noop",
                            policy_seed=-1,
                            fqe_seed=seed,
                        )
                        files.add(work / "evaluation" / (tag(base) + ".csv"))
    designs = [v for (v, s) in SPECS.items() if s["kind"] != "shuffle"]
    return dict(
        checkpoints=checkpoints,
        jobs=jobs,
        input_files=sorted(map(str, files)),
        reward_designs=designs,
        new_fqe_fits=len(jobs),
        selected_already_final=sum((r["reuse_selected"] for r in checkpoints)),
        total_selected_policies=len(checkpoints),
        paired_design_tests=2
        * len(ALGORITHMS)
        * len(list(itertools.combinations(designs, 2))),
        config=FQE_CONFIG,
    )


def bind(work, out):
    """Record input hashes so resumed comparisons use the same models and data."""
    plan = make_plan(work)
    files = plan.pop("input_files")
    files.extend([str(Path(__file__)), str(Path(__file__).with_name("report.py"))])
    binding = dict(
        plan=plan,
        original_manifest_sha256=digest(work / "data/manifest.json"),
        source_sha256={p: digest(p) for p in files},
    )
    manifest = out / "manifest.json"
    binding = json.loads(json.dumps(binding))
    if manifest.exists():
        if json.loads(manifest.read_text()) != binding:
            raise RuntimeError(
                "Follow-up inputs or code changed. Use a new --output-dir."
            )
    else:
        if out.exists() and any(out.iterdir()):
            raise RuntimeError(f"Nonempty follow-up folder without manifest: {out}")
        write_json(manifest, binding)
    return binding["plan"]


def paired_series(left, right):
    """Align values by participant identity before subtracting them."""
    import numpy as np

    if not left.index.is_unique or not right.index.is_unique:
        raise ValueError("Duplicate participant identifiers in a paired comparison.")
    if set(left.index) != set(right.index):
        raise ValueError("Different participant sets in a paired comparison.")
    difference = left.sort_index() - right.reindex(left.sort_index().index)
    if not np.isfinite(difference.to_numpy()).all():
        raise ValueError("Nonfinite paired values.")
    return difference


def check_seed_values(frame, variants, objectives):
    import numpy as np

    keys = ["objective", "variant", "policy", "policy_seed", "participant_id"]
    if frame.duplicated(keys).any() or EXCLUDED in set(frame.participant_id):
        raise ValueError("Duplicate seed values or excluded participant found.")
    if not np.isfinite(frame.value_total.to_numpy()).all():
        raise ValueError("Nonfinite policy values.")
    wanted = set(itertools.product(objectives, variants, ALGORITHMS, POLICY_SEEDS))
    seen = set()
    people = None
    for identity, group in frame.groupby(keys[:-1]):
        seen.add(identity)
        current = set(group.participant_id)
        if len(current) != 38 or (people is not None and current != people):
            raise ValueError("Every comparison must contain the same 38 participants.")
        people = current
    if seen != wanted:
        raise ValueError(
            "Missing or unexpected objective/design/algorithm/seed groups."
        )


def reward_pairs(work, out, plan):
    """Compare reward designs under common accuracy and workload outcomes."""
    import pandas as pd
    from .report import estimate, holm

    source = pd.read_csv(work / "results/common_participant_seed_values.csv")
    designs = sorted(plan["reward_designs"])
    source = source[
        source.objective.isin(["accuracy", "tlx"])
        & source.variant.isin(designs)
        & source.policy.isin(ALGORITHMS)
    ].copy()
    check_seed_values(source, designs, ["accuracy", "tlx"])
    per = source.groupby(
        ["objective", "variant", "policy", "participant_id"]
    ).value_total.mean()
    rows = []
    seed_rows = []
    for objective, algorithm in itertools.product(("accuracy", "tlx"), ALGORITHMS):
        for left, right in itertools.combinations(designs, 2):
            identity = dict(
                objective=objective, algorithm=algorithm, design_a=left, design_b=right
            )
            difference = paired_series(
                per.loc[objective, left, algorithm],
                per.loc[objective, right, algorithm],
            )
            rows.append(dict(identity, **estimate(difference)))
            for seed in POLICY_SEEDS:
                group = source[
                    source.objective.eq(objective)
                    & source.policy.eq(algorithm)
                    & source.policy_seed.eq(seed)
                ]
                a = (
                    group[group.variant.eq(left)]
                    .set_index("participant_id")
                    .value_total
                )
                b = (
                    group[group.variant.eq(right)]
                    .set_index("participant_id")
                    .value_total
                )
                seed_rows.append(
                    dict(
                        identity,
                        policy_seed=seed,
                        mean_difference=float(paired_series(a, b).mean()),
                    )
                )
        print(f"Paired reward comparisons: {objective}, {algorithm}", flush=True)
    result = holm(pd.DataFrame(rows), ["objective"])
    result["direction"] = "no_adjusted_difference"
    result.loc[result.p_holm.lt(0.05) & result["mean"].gt(0), "direction"] = (
        "design_a_higher"
    )
    result.loc[result.p_holm.lt(0.05) & result["mean"].lt(0), "direction"] = (
        "design_b_higher"
    )
    result.to_csv(out / "paired_reward_designs.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(
        out / "paired_reward_design_seed_differences.csv", index=False
    )
    write_json(
        out / "REWARD_PAIRS_COMPLETE.json",
        dict(
            tests=len(result),
            participants=38,
            correction="Holm per objective across both algorithms",
        ),
    )
    print(
        f"Reward-design comparisons complete: {out / 'paired_reward_designs.csv'}",
        flush=True,
    )


def evaluate_worker(work, out, plan, index, workers, device_name):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from .evaluate import fqe_core as fqe
    device = fqe.resolve_device(device_name)
    config = fqe.FQEConfig(**FQE_CONFIG)
    dest = out / "final_evaluation"
    dest.mkdir(parents=True, exist_ok=True)
    cache = {}
    for number, job in enumerate(plan["jobs"]):
        if number % workers != index:
            continue
        path = dest / (tag(job) + ".csv")
        meta = path.with_suffix(".json")
        if path.exists():
            if not meta.exists():
                raise RuntimeError(
                    f"Missing provenance for completed evaluation: {path}"
                )
            continue
        identity = (job["objective"], job["fold"])
        if identity not in cache:
            cache.clear()
            folder = work / "data" / job["objective"] / f"fold_{job['fold']}"
            cache[identity] = (
                fqe.load_eval_arrays(folder, "train"),
                fqe.load_eval_arrays(folder, "test"),
            )
        (train, test) = cache[identity]
        if set(train.participant_id) & set(test.participant_id):
            raise ValueError("Training and test participants overlap.")
        (policy, _) = fqe.load_learned_policy(
            Path(job["final_checkpoint"]), train, device
        )
        if policy.checkpoint_step != FINAL_STEP:
            raise ValueError(
                "Sensitivity comparator is not the final 3000-step checkpoint."
            )
        (q, history) = fqe.train_fqe(train, policy, config, job["fqe_seed"], device)
        (rows, metrics) = fqe.evaluate_initial_values(
            q, policy, test, job["fold"], job["fqe_seed"], device
        )
        if not np.isfinite(rows.value_total).all():
            raise ValueError("Nonfinite final-checkpoint estimates.")
        rows["variant"] = job["variant"]
        rows["objective"] = job["objective"]
        write_json(
            meta,
            dict(
                job=job,
                history=history,
                metrics=metrics,
                device=str(device),
                heldout_bellman=fqe.bellman_rmse(q, policy, test, 0.99, device),
                checkpoint_sha256=digest(job["final_checkpoint"]),
            ),
        )
        tmp = path.with_suffix(".tmp")
        rows.to_csv(tmp, index=False)
        tmp.replace(path)
        print(
            f"Final-checkpoint FQE {number + 1}/{len(plan['jobs'])}: {tag(job)}",
            flush=True,
        )


def launch(work, out, plan, args):
    gpu_ids = [s for s in args.gpus.split(",") if s]
    if gpu_ids and len(gpu_ids) != args.workers:
        raise ValueError("Supply one GPU ID per worker.")
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    processes = []
    try:
        for index in range(args.workers):
            env = dict(
                os.environ,
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                PYTHONUNBUFFERED="1",
            )
            if gpu_ids:
                env["CUDA_VISIBLE_DEVICES"] = gpu_ids[index]
            stream = (logs / f"checkpoint_worker{index}.log").open("a")
            command = [
                sys.executable,
                "-m",
                "adaptive_ui.evaluation.followup",
                "_evaluate",
                "--work-dir",
                str(work),
                "--output-dir",
                str(out),
                "--device",
                args.device,
                "--workers",
                str(args.workers),
                "--worker-index",
                str(index),
            ]
            processes.append(
                (
                    subprocess.Popen(
                        command,
                        cwd=ROOT,
                        env=env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    ),
                    stream,
                )
            )
        errors = []
        for index, (process, stream) in enumerate(processes):
            if process.wait():
                errors.append(index)
            stream.close()
        if errors:
            raise RuntimeError(
                f"Checkpoint workers failed: {errors}. Inspect {logs}. Completed fits can resume."
            )
    finally:
        for process, stream in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
            if not stream.closed:
                stream.close()
    for job in plan["jobs"]:
        if not (out / "final_evaluation" / (tag(job) + ".csv")).exists():
            raise RuntimeError("Missing final-checkpoint evaluation.")
    write_json(
        out / "CHECKPOINT_EVALUATION_COMPLETE.json",
        dict(new_fqe_fits=len(plan["jobs"])),
    )


def read_values(path, job, checkpoint_step, baseline=False):
    import numpy as np
    import pandas as pd

    d = pd.read_csv(path)
    policy = "always_noop" if baseline else job["algorithm"]
    seed = -1 if baseline else job["policy_seed"]
    d = d[
        d.policy.eq(policy)
        & d.policy_seed.eq(seed)
        & d.fqe_seed.eq(job["fqe_seed"])
        & d.fold.eq(job["fold"])
    ].copy()
    if (
        d.empty
        or d.episode_id.duplicated().any()
        or (not np.isfinite(d.value_total).all())
    ):
        raise ValueError(f"Invalid or missing evaluation rows: {path}")
    if EXCLUDED in set(d.participant_id):
        raise ValueError("Excluded participant found.")
    if not baseline and (not d.checkpoint_step.eq(checkpoint_step).all()):
        raise ValueError(f"Unexpected checkpoint step: {path}")
    return d[["participant_id", "episode_id", "value_total"]]


def checkpoint_summary(work, out, plan):
    """Compare validation-selected and final checkpoints on the same participants."""
    import pandas as pd
    from .report import estimate, holm

    for job in plan["jobs"]:
        if not (out / "final_evaluation" / (tag(job) + ".csv")).exists():
            raise RuntimeError(
                "Run checkpoint-evaluate to completion before checkpoint-summarize."
            )
    records = []
    for checkpoint in plan["checkpoints"]:
        for scope in SCOPES:
            objective = checkpoint["variant"] if scope == "native" else scope
            native = (
                work
                / "runs"
                / checkpoint["variant"]
                / f"fold_{checkpoint['fold']}/fqe/test_episode_values.csv"
            )
            for seed in FQE_SEEDS:
                job = dict(checkpoint, objective=objective, fqe_seed=seed)
                if scope == "native":
                    selected_path = baseline_path = native
                else:
                    selected_path = work / "evaluation" / (tag(job) + ".csv")
                    base_job = dict(
                        job,
                        variant="always_noop",
                        algorithm="always_noop",
                        policy_seed=-1,
                    )
                    baseline_path = work / "evaluation" / (tag(base_job) + ".csv")
                selected = read_values(selected_path, job, checkpoint["selected_step"])
                baseline = read_values(baseline_path, job, -1, baseline=True)
                final_path = (
                    selected_path
                    if checkpoint["reuse_selected"]
                    else out / "final_evaluation" / (tag(job) + ".csv")
                )
                final = read_values(final_path, job, FINAL_STEP)
                index = ["participant_id", "episode_id"]
                a = selected.set_index(index).value_total
                b = final.set_index(index).value_total
                base = baseline.set_index(index).value_total
                paired_series(a, b)
                paired_series(a, base)
                frame = pd.DataFrame(
                    dict(
                        selected=a, final=b.reindex(a.index), noop=base.reindex(a.index)
                    )
                ).reset_index()
                frame["scope"] = scope
                frame["variant"] = checkpoint["variant"]
                frame["algorithm"] = checkpoint["algorithm"]
                frame["policy_seed"] = checkpoint["policy_seed"]
                frame["fqe_seed"] = seed
                frame["fold"] = checkpoint["fold"]
                records.append(frame)
    episodes = pd.concat(records, ignore_index=True)
    group = ["scope", "variant", "algorithm", "policy_seed", "fqe_seed"]
    coverage = episodes.groupby(group).agg(
        episodes=("episode_id", "nunique"), participants=("participant_id", "nunique")
    )
    if (
        len(coverage) != 3 * len(SPECS) * 2 * 3 * 3
        or not coverage.episodes.eq(183).all()
        or (not coverage.participants.eq(38).all())
    ):
        raise ValueError("Incomplete checkpoint-comparison coverage.")
    if episodes.duplicated(group + ["participant_id", "episode_id"]).any():
        raise ValueError("Duplicated checkpoint-comparison episodes.")
    metrics = ["selected", "final", "noop"]
    identity = ["scope", "variant", "algorithm", "policy_seed", "participant_id"]
    per_seed = (
        episodes.groupby(identity + ["episode_id"])[metrics]
        .mean()
        .groupby(identity)
        .mean()
        .reset_index()
    )
    per_seed.to_csv(out / "checkpoint_participant_seed_values.csv", index=False)
    per = (
        per_seed.groupby(["scope", "variant", "algorithm", "participant_id"])[metrics]
        .mean()
        .reset_index()
    )
    rows = []
    for (scope, variant, algorithm), g in per.groupby(
        ["scope", "variant", "algorithm"]
    ):
        difference = g.selected - g.final
        choices = [
            c
            for c in plan["checkpoints"]
            if c["variant"] == variant and c["algorithm"] == algorithm
        ]
        rows.append(
            dict(
                scope=scope,
                variant=variant,
                algorithm=algorithm,
                selected_mean=g.selected.mean(),
                final_mean=g.final.mean(),
                selected_minus_noop=(g.selected - g.noop).mean(),
                final_minus_noop=(g.final - g.noop).mean(),
                selected_already_final=sum((c["reuse_selected"] for c in choices)),
                selected_policies=len(choices),
                **estimate(difference),
            )
        )
    summary = holm(pd.DataFrame(rows), ["scope"])
    summary.to_csv(out / "checkpoint_selected_minus_final.csv", index=False)
    algorithm_rows = []
    for (scope, variant), g in per.groupby(["scope", "variant"]):
        wide = g.pivot(index="participant_id", columns="algorithm", values=metrics)
        selected_gap = wide["selected"]["cql"] - wide["selected"]["iql"]
        final_gap = wide["final"]["cql"] - wide["final"]["iql"]
        algorithm_rows.append(
            dict(
                scope=scope,
                variant=variant,
                selected_cql_minus_iql=selected_gap.mean(),
                final_cql_minus_iql=final_gap.mean(),
                **estimate(selected_gap - final_gap),
            )
        )
    interaction = holm(pd.DataFrame(algorithm_rows), ["scope"])
    interaction.to_csv(out / "checkpoint_algorithm_interaction.csv", index=False)
    seed_rows = []
    for identity, group in per_seed.groupby(
        ["scope", "variant", "algorithm", "policy_seed"]
    ):
        seed_rows.append(
            dict(
                zip(["scope", "variant", "algorithm", "policy_seed"], identity),
                selected_minus_final=(group.selected - group.final).mean(),
            )
        )
    pd.DataFrame(seed_rows).to_csv(out / "checkpoint_seed_differences.csv", index=False)
    pd.DataFrame(plan["checkpoints"]).to_csv(
        out / "checkpoint_inventory.csv", index=False
    )
    write_json(
        out / "CHECKPOINT_SUMMARY_COMPLETE.json",
        dict(
            contrasts=len(summary),
            algorithm_interactions=len(interaction),
            participants=38,
        ),
    )
    print(f"Checkpoint sensitivity complete: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument(
        "stage",
        choices=[
            "plan",
            "reward-pairs",
            "checkpoint-evaluate",
            "checkpoint-summarize",
            "_evaluate",
        ],
    )
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gpus", default="")
    parser.add_argument("--worker-index", type=int, default=0)
    args = parser.parse_args()
    configure_data(args.data_dir)
    if args.workers < 1 or not 0 <= args.worker_index < args.workers:
        parser.error("Invalid worker count or worker index.")
    work = args.work_dir.resolve()
    out = args.output_dir.resolve() if args.output_dir else work / "followup"
    if out == work or out in [
        work / "data",
        work / "runs",
        work / "evaluation",
        work / "results",
    ]:
        parser.error("Use a separate follow-up output directory.")
    if args.stage == "plan":
        plan = make_plan(work)
        print(
            json.dumps(
                {
                    k: plan[k]
                    for k in [
                        "new_fqe_fits",
                        "selected_already_final",
                        "total_selected_policies",
                        "paired_design_tests",
                        "reward_designs",
                    ]
                },
                indent=2,
            )
        )
        return
    if args.stage == "_evaluate":
        verify_inputs(work)
        binding = json.loads((out / "manifest.json").read_text())
        for path in (Path(__file__), Path(__file__).with_name("report.py")):
            if binding["source_sha256"][str(path.resolve())] != digest(path):
                raise RuntimeError("Follow-up code changed since preparation.")
        evaluate_worker(
            work, out, binding["plan"], args.worker_index, args.workers, args.device
        )
        return
    plan = bind(work, out)
    if args.stage == "reward-pairs":
        reward_pairs(work, out, plan)
    elif args.stage == "checkpoint-evaluate":
        launch(work, out, plan, args)
    elif args.stage == "checkpoint-summarize":
        checkpoint_summary(work, out, plan)


if __name__ == "__main__":
    main()
