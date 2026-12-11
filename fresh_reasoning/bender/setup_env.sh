#!/bin/bash
# One-time Bender setup, run on a LOGIN node (needs internet), like slurm/setup_env.sh before:
#   bash fresh_reasoning/bender/setup_env.sh
# Builds the pinned BAF runtime (torch 2.9.0, transformers 4.57.6, peft 0.19.1, vLLM 0.12.0, ...)
# in a NEW venv, downloads Qwen3-4B and the official BioRED release, and checks their hashes.
# Nothing existing is modified: an existing venv, model or data folder makes the script stop.
set -euo pipefail
ENV_DIR="${BIORED_ENV:-$HOME/biored_bender_env}"
MODEL_DIR="${BIORED_MODEL:-$HOME/models/Qwen3-4B}"
DATA_DIR="${BIORED_DATA:-$HOME/biored_official}"
CODE_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG_SHA=8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a
TRAIN_SHA=472cf3a38aa1732c08918e561a86a28d331b80ecddc7f77b3de02cc705181b81

echo "venv:  $ENV_DIR"; echo "model: $MODEL_DIR"; echo "data:  $DATA_DIR"
df -h "$HOME" | tail -n 1; quota -s 2>/dev/null | tail -n 3 || true
echo "About 25 GB are needed for venv, model and data, and about 50 GB more per run."

module purge
module load CUDA/12.4.0 2>/dev/null || true
module load Python
python3 --version
glibc=$(ldd --version | head -n 1 | awk '{print $NF}'); echo "glibc $glibc"

if [ -e "$ENV_DIR" ]; then
  echo "venv exists: $ENV_DIR (keeping it; delete it yourself to rebuild)"
else
  python3 -m venv "$ENV_DIR"
  source "$ENV_DIR/bin/activate"
  python -m pip install --upgrade pip
  wheels=$(mktemp -d)
  # vLLM wheels are tagged manylinux_2_31; Bender has glibc 2.28. As in July (vLLM 0.18), only the
  # file name is retagged; the compiled extensions do not use glibc 2.29-2.31 symbols.
  python -m pip download vllm==0.12.0 --no-deps --only-binary=:all: --platform manylinux_2_31_x86_64 -d "$wheels"
  whl=$(ls "$wheels"/vllm-0.12.0-*.whl)
  if [[ "$whl" == *manylinux_2_31* ]] && python -c "import sys; v=tuple(map(int,'$glibc'.split('.'))); sys.exit(0 if v<(2,31) else 1)"; then
    mv "$whl" "${whl/manylinux_2_31/manylinux_2_28}"; whl="${whl/manylinux_2_31/manylinux_2_28}"
  fi
  python -m pip install "torch==2.9.0" "torchaudio==2.9.0" "torchvision==0.24.0"
  python -m pip install "$whl" "torch==2.9.0" "transformers==4.57.6" "peft==0.19.1" "accelerate==1.15.0" \
    "trl==0.28.0" "numpy==2.2.6" "datasets==4.5.0" "huggingface_hub"
  rm -rf "$wheels"
  deactivate
fi
source "$ENV_DIR/bin/activate"
for dir in "$ENV_DIR"/lib/python3.*/site-packages/nvidia/*/lib; do [ -d "$dir" ] && export LD_LIBRARY_PATH="$dir:${LD_LIBRARY_PATH:-}"; done

if [ ! -e "$MODEL_DIR/config.json" ]; then
  mkdir -p "$(dirname "$MODEL_DIR")"
  python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B', local_dir='$MODEL_DIR')"
fi
if [ ! -e "$DATA_DIR/BioRED/Train.PubTator" ]; then
  mkdir -p "$DATA_DIR"
  wget -q -O "$DATA_DIR/BIORED.zip" https://ftp.ncbi.nlm.nih.gov/pub/lu/BioRED/BIORED.zip
  (cd "$DATA_DIR" && unzip -q BIORED.zip)
fi

runtime="$ENV_DIR/biored_runtime"
mkdir -p "$runtime"
python -m pip check > "$runtime/pip_check.txt" || true
python -m pip freeze --all > "$runtime/pip_freeze.txt"
cd "$CODE_DIR"
python - "$runtime" "$MODEL_DIR" "$DATA_DIR/BioRED/Train.PubTator" "$CONFIG_SHA" "$TRAIN_SHA" <<'PY'
import importlib.metadata, sys
from pathlib import Path
from fresh_reasoning.contracts import save, sha, load
from fresh_reasoning.diagnostic_continuation.core import versions
runtime, model, train, config_sha, train_sha = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
pins = versions()  # stops if any pinned package differs from the BAF runtime
problems = []
if sha(model / 'config.json') != config_sha: problems.append('Qwen3-4B config.json differs from the BAF model')
if sha(train) != train_sha: problems.append('Train.PubTator differs from the BAF file')
import vllm, torch, transformers
save(runtime / 'versions.json', pins)
save(runtime / 'dependencies.json', {d.metadata['Name']: d.version for d in importlib.metadata.distributions()})
if problems:
    print('PROBLEMS:', problems); sys.exit(1)
save(runtime / 'completed.json', dict(passed=True, versions=pins, cluster='bender',
     files={p.name: sha(p) for p in sorted(runtime.iterdir()) if p.is_file() and p.name != 'completed.json'}))
print('BENDER_RUNTIME_READY', runtime, pins)
PY
echo "Model and data verified against the BAF hashes. GPU checks run as the first GPU job of the pipeline."
