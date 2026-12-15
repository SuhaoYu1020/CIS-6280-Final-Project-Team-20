# World Model Gym

This repository contains the MuJoCo dexterous manipulation simulator and the **CIS 6280 course assignment on four-box stacking with a latent world model**. A simulated 22-joint Sharpa Wave five-finger hand mounted on a 3-DoF wrist stage must grasp and stack four boxes (two 55 mm and two 85 mm tall) in a goal zone using only two wrist-camera RGB views.

## Team 20: Final System (Training Track)

A diffusion policy on the frozen world-model encoder, trained with three frames of history and self-imitation, plus a camera-only controller that adapts each grasp to the box. On the 300 validation scenes with the course evaluator it stacks **3.990 boxes on average (four boxes in 297 of 300 scenes)** for sample seeds 0, 2 and 3, at 0.29 times the agent time of the course planner.

### Code

| Part | Files |
|---|---|
| Final agent (`planners.grasp:Planner`) and the agents of the earlier stages | [`colab/planners/`](colab/planners/) |
| Course evaluator, with an added `--agent module:Class` option | [`assignment/training/planning/evaluate.py`](assignment/training/planning/evaluate.py) |
| Policy training (`--context 3`, `--min-placed 4`, extra input columns) | [`assignment/training/training/train_policy.py`](assignment/training/training/train_policy.py) |
| Self-imitation rounds | [`cluster/self_chain.sh`](cluster/self_chain.sh), [`cluster/self_round.sh`](cluster/self_round.sh) |
| SceneNet, PropsNet, ReachNet and the grasp table | [`night/scene.py`](night/scene.py), [`night/props.py`](night/props.py), [`night/reach.py`](night/reach.py), [`night/grip.py`](night/grip.py) |
| Batched rollouts for data collection and development evaluation | [`night/fastsim.py`](night/fastsim.py) |
| Policy updates on corrected rollouts and the distilled policy | [`night/scene_round.sh`](night/scene_round.sh), [`night/rsi2_collect.sh`](night/rsi2_collect.sh), [`night/rsi2_learn.sh`](night/rsi2_learn.sh), [`night/rsi3_collect.sh`](night/rsi3_collect.sh), [`night/rsi3_round.sh`](night/rsi3_round.sh) |
| Launchers of the reported runs | [`night/official_final_dgx004.sh`](night/official_final_dgx004.sh), [`night/official_rubric_dgx004.sh`](night/official_rubric_dgx004.sh), [`night/official_rubric2.sh`](night/official_rubric2.sh) |

The launchers read their paths from [`night/env.sh`](night/env.sh) and [`cluster/env.sh`](cluster/env.sh). By default everything is expected inside this checkout; set `SRC` if the course assets and released checkpoints live elsewhere. Trained checkpoints and datasets are not part of the repository.

### Evaluation

After the course setup (`bash scripts/setup.sh`) and with the checkpoints in `checkpoints/`:

```bash
bash night/official_final_dgx004.sh      # final agent, seeds 0 2 3, and the course planner for timing
bash night/official_rubric_dgx004.sh     # Experiments A and B
```

Each run writes one JSON report per sample seed to `runs/official/<name>/`.

### Reported runs

The evaluator's JSON reports for every run in the report are in [`experiments/grasp-by-width/results/evaluate/`](experiments/grasp-by-width/results/evaluate/) (300 validation scenes, horizon 1795, target count 4).

| Folder | Run | Seeds | Mean boxes |
|---|---|---|---|
| `final` | Final agent | 0, 2, 3 | 3.990, 3.990, 3.990 |
| `baseline-goal` | Course planner, 16 candidates (timing reference) | 0 | 1.440 |
| `one-t05` | Experiment A: one sample at start noise 0.5 | 0, 2, 3 | 3.967, 3.997, 3.987 |
| `wm16-t05` | Experiment A: 16 samples ranked by the world model | 0, 2, 3 | 3.987, 3.990, 3.967 |
| `selfb2` | Experiment B: two self-imitation rounds | 0 | 3.097 |
| `scene-p1` | Experiment B: + scene inputs and placement feedback | 0 | 3.313 |
| `v1-scene` | Experiment B: + training on corrected rollouts | 0 | 3.337 |
| `v1-width` | Experiment B: + wrist and fingers adapted to box width | 0 | 3.940 |
| `v1-order` | Experiment B: + short boxes first | 0 | 3.973 |
| `grp-r4-told`, `grp-r4-position` | Distilled policy without and with the hand position steered | 0 | 3.723, 3.753 |

The last Experiment B row, the firmer grasp for 60 mm boxes, is the `final` run.

## Course Assignment

Start with **[`assignment/README.md`](assignment/README.md)** for an overview of the task. The assignment offers two tracks:

- **[Planning Track (`assignment/planning/`)](assignment/planning/README.md)** — Keep our pretrained latent world model and action-chunk policy frozen, and design a test-time planner that scores candidate action chunks against visual subgoals. You can run and edit the entire baseline in Google Colab through [`assignment/planning/colab.ipynb`](assignment/planning/colab.ipynb) without local setup.
- **[Training Track (`assignment/training/`)](assignment/training/README.md)** — Build the five-stage pipeline from scratch, covering demonstration collection, world-model pretraining, diffusion-forcing policy training, on-policy predictor finetuning, and parallel closed-loop evaluation. Every stage has a pretrained artifact on Hugging Face so that you can start at whichever stage you want to explore.

## Local Installation

If you are running the training track or evaluating planners locally on Linux or macOS, create the Python environment and download the Sharpa Wave hand meshes with the setup script:

```bash
bash scripts/setup.sh
```

For headless GPU rendering on Linux servers, set `export MUJOCO_GL=egl` before running data collection or evaluation. Interactive viewer scripts and the full simulator specification are documented in:

- **[Simulator Guide (`docs/SIMULATOR.md`)](docs/SIMULATOR.md)** — Local installation, interactive macOS and Linux playback, observation and action spaces, and offscreen rendering.
- **Task and Data Specification ([`docs/SHARPA_BOX_STACKING.md`](docs/SHARPA_BOX_STACKING.md), [`docs/SHARPA_VARIED_BOXES.md`](docs/SHARPA_VARIED_BOXES.md))** — Scene generation, 25-DoF action semantics, support-graph tower scoring, and per-step contact labels.
