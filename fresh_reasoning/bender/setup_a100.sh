#!/bin/bash
#SBATCH --job-name=biored_env_a100
#SBATCH --partition=A100short
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --output=biored_env_a100_%j.out
#SBATCH --error=biored_env_a100_%j.err
# One-time build of the pinned runtime on an AMD/A100 node (the login-built venv is Intel-compiled and gave
# "Illegal instruction" there in October). Submit from the unpacked package root:
#   sbatch fresh_reasoning/bender/setup_a100.sh
# Same versions as the A40 environment; reuses the downloaded model and BioRED data.
set -euo pipefail
ENV_DIR="${BIORED_ENV_A100:-$HOME/biored_bender_env_a100}"
REF="${BIORED_ENV:-$HOME/biored_bender_env}/biored_runtime/versions.json"
CODE_DIR="${SLURM_SUBMIT_DIR:?Submit with sbatch from the package root}"
echo "host $(hostname) cpu $(lscpu | grep -m1 'Model name')"
[ -e "$ENV_DIR" ] && { echo "exists: $ENV_DIR (delete it yourself to rebuild)"; exit 1; }
module purge
module load CUDA/12.4.0 2>/dev/null || true
module load Python
python3 --version
glibc=$(ldd --version | head -n 1 | awk '{print $NF}')
python3 -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --upgrade pip
wheels=$(mktemp -d)
python -m pip download vllm==0.12.0 --no-deps --only-binary=:all: --platform manylinux_2_31_x86_64 -d "$wheels"
whl=$(ls "$wheels"/vllm-0.12.0-*.whl)
if [[ "$whl" == *manylinux_2_31* ]] && python -c "import sys; v=tuple(map(int,'$glibc'.split('.'))); sys.exit(0 if v<(2,31) else 1)"; then
  mv "$whl" "${whl/manylinux_2_31/manylinux_2_28}"; whl="${whl/manylinux_2_31/manylinux_2_28}"
fi
python -m pip install "torch==2.9.0" "torchaudio==2.9.0" "torchvision==0.24.0"
python -m pip install "$whl" "torch==2.9.0" "transformers==4.57.6" "peft==0.19.1" "accelerate==1.15.0" \
  "trl==0.28.0" "numpy==2.2.6" "datasets==4.5.0" "huggingface_hub"
rm -rf "$wheels"
for dir in "$ENV_DIR"/lib/python3.*/site-packages/nvidia/*/lib; do [ -d "$dir" ] && export LD_LIBRARY_PATH="$dir:${LD_LIBRARY_PATH:-}"; done
runtime="$ENV_DIR/biored_runtime"; mkdir -p "$runtime"
python -m pip freeze --all > "$runtime/pip_freeze.txt"
cd "$CODE_DIR"
python - "$runtime" "$REF" <<'PY'
import sys, json
from pathlib import Path
from fresh_reasoning.contracts import save, sha, load
from fresh_reasoning.diagnostic_continuation.core import versions
import torch, vllm
runtime, ref = Path(sys.argv[1]), Path(sys.argv[2])
pins = versions()
if load(ref) != pins:
    print('A100 versions differ from the A40 environment:', pins, load(ref)); sys.exit(1)
if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
    print('No usable CUDA/BF16 GPU on this node'); sys.exit(1)
x = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16); float((x @ x).sum())
save(runtime / 'versions.json', pins)
save(runtime / 'completed.json', dict(passed=True, versions=pins, cluster='bender', architecture='AMD/A100',
     gpu=torch.cuda.get_device_name(0), files={p.name: sha(p) for p in sorted(runtime.iterdir()) if p.is_file() and p.name != 'completed.json'}))
print('A100_RUNTIME_READY', runtime, torch.cuda.get_device_name(0), pins)
PY
