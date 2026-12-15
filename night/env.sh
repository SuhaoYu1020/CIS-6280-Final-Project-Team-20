# Environment for the team scripts in night/. Source it from any script.
# REPO: this checkout (code and outputs). SRC: where the venv, the demonstrations and the released checkpoints
# live, if not in this checkout. Both can be set before sourcing.
export REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export SRC=${SRC:-$REPO}
export PY=${PY:-$SRC/.venv/bin/python}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl NVIDIA_DRIVER_CAPABILITIES=all
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$REPO/runs/setup/hf-cache
export WORLD_MODEL=$SRC/checkpoints/jepa/smwm-c3/model.pt
export GOALS=${GOALS_OVERRIDE:-$SRC/dataset/goals/scripted-val300-every80/goals.npz}   # GOALS_OVERRIDE: another scene set
export CACHE=$SRC/dataset/derived/jepa-cache-4cube-20k
export LATENTS=$SRC/dataset/derived/latents-smwm-c3
export TEACHER=$SRC/checkpoints/bc/step-050000.pt
cd "$REPO"
