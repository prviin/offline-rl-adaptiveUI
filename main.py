import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from adaptive_ui import ROOT

STAGES = (
    "all",
    "prepare",
    "train",
    "evaluate",
    "summarize",
    "reward-pairs",
    "checkpoint-evaluate",
    "checkpoint-summarize",
    "tables",
    "figures",
)


def build_commands(args):
    """Build stage commands in the order required by their inputs."""
    work = ["--work-dir", str(args.output_dir.resolve())]
    data = ["--data-dir", str(args.data_dir.resolve())]
    execution = ["--device", args.device, "--workers", str(args.workers)]
    if args.gpus:
        execution += ["--gpus", args.gpus]
    commands = []
    if args.stage in ("all", "prepare", "train", "evaluate", "summarize"):
        commands.append(["adaptive_ui.workflow", args.stage, *data, *work, *execution])
    # These comparisons need the completed primary evaluation.
    for stage in ("reward-pairs", "checkpoint-evaluate", "checkpoint-summarize"):
        if args.stage in ("all", stage):
            commands.append(
                ["adaptive_ui.evaluation.followup", stage, *data, *work, *execution]
            )
    if args.stage in ("all", "tables"):
        commands.append(["adaptive_ui.evaluation.tables", *work])
    if args.stage in ("all", "figures"):
        commands.append(["adaptive_ui.visualization.signals", *data, *work])
        commands.append(["adaptive_ui.visualization.policy_support", *work])
    return [
        [sys.executable, "-m", module, *options] for module, *options in commands
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Prepared RL input directory.",
    )
    parser.add_argument(
        "--output-dir",
        "--work-dir",
        dest="output_dir",
        type=Path,
        default=ROOT / "work",
        help="Directory for models, evaluations, tables, and figures.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training and evaluation device.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel training/evaluation workers.",
    )
    parser.add_argument(
        "--gpus", default="", help="Comma-separated GPU IDs, one per worker."
    )
    parser.add_argument(
        "--stage",
        choices=STAGES,
        default="all",
        help="Run the full pipeline or one stage.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without reading data or running the pipeline.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.gpus and (
        args.device == "cpu" or len(args.gpus.split(",")) != args.workers
    ):
        parser.error("--gpus requires GPU execution and one GPU ID per worker")
    if not args.dry_run and args.stage != "tables":
        from adaptive_ui.workflow import configure_data, fingerprint

        configure_data(args.data_dir)
        try:
            fingerprint()
        except FileNotFoundError as error:
            parser.error(str(error))
    for command in build_commands(args):
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            try:
                subprocess.run(command, cwd=ROOT, check=True)
            except subprocess.CalledProcessError as error:
                raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
