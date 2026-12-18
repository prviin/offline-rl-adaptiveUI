# An Empirical Comparison of Workload and Task-aware Rewards for RL-based Adaptive Interfaces

1. PARVIN EMAMI
2. NUWAN T. ATTYGALLE
3. SARAVANAKUMAR DURAISAMY
4. JEAN VANDERDONCKT
5. LUIS A. LEIVA

Adapting user interfaces with reinforcement learning (RL) can provide users with the right information at the right moment, yet deciding when to adapt is an open question. We compare continuous EEG and pupil rewards with rewards based on perceived workload, task accuracy, and completion time in offline RL. We train Conservative Q-Learning (CQL) and Implicit Q-Learning (IQL) policies using 183 episodes from 38 participants of an adaptive dashboard study. We examine how the choice of reward, the cost of adaptation, and the combination of physiological workload and task outcomes affect the learned policies. Physiological, workload, and accuracy rewards produced positive estimated advantages over a non-adaptive baseline. Completion time rewards showed a clear estimated advantage only for CQL. Adaptation costs generally reduced adaptation rates, while the effect of combining physiological and task-outcome rewards depended on the learning algorithm. Reward choices shaped learned adaptation behavior, but positive offline estimates (including those from shuffled rewards) did not show improvements in users' workload or task performance.

Link to the paper: [An Empirical Comparison of Workload and Task-aware Rewards for RL-based Adaptive Interfaces](https://doi.org/10.1145/3817121.3874928) — IUI Companion 2027.

## Install libraries

Use Python 3.10 or later, preferably in a virtual environment.

```bash
pip install -r requirements.txt
```

## Data

See [Real-time_AdaptiveUI](https://github.com/prviin/Real-time_AdaptiveUI) for study data and download information.

## Run

From this folder, run the full analysis with one command:

```bash
python main.py --data-dir /path/to/data --workers 4
```

This prepares the analysis inputs, trains the models, runs evaluation and additional comparisons, and creates the paper tables and figures. The full experiment trains 720 policies and fits several thousand evaluators.

Models, evaluations, tables, and figures are saved under `work/` by default.

```text
--data-dir PATH        Prepared RL data folder (default: data/)
--output-dir PATH      Output folder (default: work/; alias: --work-dir)
--workers INT          Parallel training/evaluation workers (default: 1)
--device TEXT          auto, cpu, or cuda (default: auto)
--gpus TEXT            Comma-separated GPU IDs, one per worker
--stage TEXT           all or one stage (default: all)
--dry-run              Show commands without running them
```

Use a new output folder for a full run. To redraw the figures from a completed analysis:

```bash
python main.py --stage figures --data-dir /path/to/data --output-dir work
```

Run `python main.py --help` to see the available stages. Individual stages use the files produced by earlier stages in the same output folder.

## Code

```text
offline-rl-adaptiveUI/
├── main.py
├── adaptive_ui/
│   ├── __init__.py
│   ├── workflow.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── folds.py
│   │   ├── schema.py
│   │   ├── signals.py
│   │   ├── state.py
│   │   └── history.py
│   ├── modeling/
│   │   ├── __init__.py
│   │   └── train.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluate.py
│   │   ├── fqe.py
│   │   ├── report.py
│   │   ├── followup.py
│   │   └── tables.py
│   └── visualization/
│       ├── __init__.py
│       ├── signals.py
│       └── policy_support.py
├── .gitignore
├── CITATION.cff
├── requirements.txt
└── README.md
```

`main.py` is the command-line entry point; `adaptive_ui/workflow.py` coordinates preparation, training, and evaluation. The package groups reusable code by its role in the analysis. Local inputs (`data/`) and generated results (`work/`) are excluded from Git.

To inspect an individual module's options, use module execution, for example:

```bash
python -m adaptive_ui.modeling.train --help
python -m adaptive_ui.evaluation.followup --help
```

Completed runs record source paths and hashes. Keep runs created before this layout change with their original code; use a fresh output directory for the reorganized code.

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{emami2027rewards,
  author    = {Emami, Parvin and Attygalle, Nuwan T. and Duraisamy, Saravanakumar and Vanderdonckt, Jean and Leiva, Luis A.},
  title     = {An Empirical Comparison of Workload and Task-aware Rewards for {RL}-based Adaptive Interfaces},
  booktitle = {Companion Proceedings of the 32nd International Conference on Intelligent User Interfaces},
  series    = {IUI Companion '27},
  year      = {2027},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3817121.3874928},
  url       = {https://doi.org/10.1145/3817121.3874928}
}
```
