# Environment for the team scripts in cluster/: paths, caches and headless rendering.
# REPO: this checkout; it can be set before sourcing.
export REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export PY=${PY:-$REPO/.venv/bin/python}
export HF_HOME=$REPO/runs/setup/hf-cache
export PIP_CACHE_DIR=$REPO/runs/setup/pip-cache
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export POLICY_DF=$REPO/checkpoints/policy/df-smwm-c1-sigma04/policy.pt
export WORLD_MODEL=$REPO/checkpoints/jepa/smwm-c3/model.pt
export GOALS=$REPO/dataset/goals/scripted-val300-every80/goals.npz
cd "$REPO"
