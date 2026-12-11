#!/bin/bash
# One pipeline stage as a SLURM job. Resources and dependencies come from bender/submit.py.
set -euo pipefail
: "${BIORED_RUN:?}" "${BIORED_ENV:?}" "${BIORED_MODEL:?}" "${BIORED_TRAIN:?}"
stage="$1"; kind="$2"; seed="$3"; epoch="$4"
echo "stage=$stage kind=$kind seed=$seed epoch=$epoch host=$(hostname) job=${SLURM_JOB_ID:-} gpus=${CUDA_VISIBLE_DEVICES:-none}"
module purge
module load CUDA/12.4.0 2>/dev/null || true
module load Python
unset PYTHONPATH PYTHONHOME
# AMD (A100) nodes use the environment built there by setup_a100.sh; versions are identical.
if lscpu | grep -qi 'AuthenticAMD'; then
  amd="${BIORED_ENV_A100:-$HOME/biored_bender_env_a100}"
  [ -f "$amd/biored_runtime/completed.json" ] || { echo "AMD node but no A100 environment: run setup_a100.sh"; exit 1; }
  export BIORED_ENV="$amd"
fi
echo "environment $BIORED_ENV"
source "$BIORED_ENV/bin/activate"
for dir in "$BIORED_ENV"/lib/python3.*/site-packages/nvidia/*/lib; do [ -d "$dir" ] && export LD_LIBRARY_PATH="$dir:${LD_LIBRARY_PATH:-}"; done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$BIORED_RUN/hf" XDG_CACHE_HOME="$BIORED_RUN/cache"
export PYTHONPYCACHEPREFIX="$BIORED_RUN/pycache" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$BIORED_RUN/code"
python - <<'PY'
import os
from pathlib import Path
from fresh_reasoning.contracts import load, require, sha
run = Path(os.environ['BIORED_RUN'])
for name, digest in load(run / 'code/UPLOAD_SHA256.json').items():
    require(sha(run / 'code' / name) == digest, 'Run code changed: ' + name)
require(sha(run / 'runtime/completed.json') == load(run / 'request.json')['runtime_receipt_sha256'], 'Runtime receipt changed')
env = Path(os.environ['BIORED_ENV']) / 'biored_runtime/completed.json'
require(load(env)['passed'] and load(env)['versions'] == load(run / 'runtime/completed.json')['versions'], 'Node environment versions differ')
PY
if [[ "$stage" == validate ]]; then
  exec python -u -m fresh_reasoning.full_pipeline.validate --run "$BIORED_RUN"
fi
exec python -u -m fresh_reasoning.full_pipeline.run "$stage" --run "$BIORED_RUN" --kind "$kind" --seed "$seed" --epoch "$epoch"
