#!/bin/bash
set -euo pipefail
: "${RESTART_RUN:?}"
: "${RESTART_SUBMISSION:?}"
cd /jwd
unset PYTHONHOME PYTHONPATH
export HF_HUB_OFFLINE=1 HF_HOME=/jwd/hf PYTHONPYCACHEPREFIX=/jwd/pycache OMP_NUM_THREADS=4
export XDG_CACHE_HOME=/jwd/cache VLLM_WORKER_MULTIPROC_METHOD=spawn
python3 - <<'PY'
import hashlib,json,os
from pathlib import Path
run=Path(os.environ['RESTART_RUN']); sub=Path(os.environ['RESTART_SUBMISSION'])
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
s=json.loads((sub/'snapshot.json').read_text())
assert sha('code.tar.gz')==s['code_sha256']
assert sha(sub/'worker.sh')==s['worker_sha256']
assert sha(run/'request.json')==s['request_sha256']
request=json.loads((run/'request.json').read_text())
assert sha(run/'runtime/completed.json')==request['runtime_receipt_sha256']
proof=json.loads((run/'runtime/completed.json').read_text()); assert proof['passed']
for name,digest in proof['files'].items():assert sha(run/'runtime'/name)==digest, name
PY
tar -xzf "$RESTART_RUN/runtime/diagnostic-runtime.tar.gz"
tar -xzf code.tar.gz
PY=/jwd/refresh-runtime/venv/bin/python
mkdir -p "$RESTART_RUN/stage_locks"
exec 9>"$RESTART_RUN/stage_locks/${1}_${2}_${3}_${4}.lock"
flock -n 9
"$PY" - <<'PY'
import os
from pathlib import Path
from fresh_reasoning.contracts import load,require,sha,sources
for name,digest in load('/jwd/UPLOAD_SHA256.json').items():
    require(sha(Path('/jwd')/name)==digest,'Source changed: '+name)
require(load(Path(os.environ['RESTART_SUBMISSION'])/'snapshot.json')['sources']==sources(),'Source snapshot differs')
PY
if [[ "$1" == validate ]]; then
  exec "$PY" -u -m fresh_reasoning.full_pipeline.validate --run "$RESTART_RUN"
fi
if [[ "$1" == gpu_probe || "$1" == dev || "$1" == rl_dev || "$1" == rl_dev_step || "$1" == traces0 || "$1" == distill || "$1" == loop2_final || "$1" == r_probe || "$1" == convert_probe || "$1" == final_test || "$1" == final_bc8 || "$1" == signal_probe || "$1" == rl_train || "$1" == rl_train_pass || "$1" == plateau_probe || "$1" == plateau_dev || "$1" == plateau_final_test || "$1" == plateau_final_bc8 || "$1" == loop3_distill || "$1" == loop3_probe || "$1" == loop3_final_test || "$1" == loop3_final_bc8 || "$1" == loopn_distill || "$1" == loopn_probe || "$1" == loopn_final_test || "$1" == loopn_final_bc8 || "$1" == vote_final_test || "$1" == vote_final_bc8 || "$1" == zero_shot_dev || "$1" == dgrpo_probe || "$1" == dgrpo_final_test || "$1" == dgrpo_final_bc8 || "$1" == round1_final_test || "$1" == round1_final_bc8 ||"$1" == rl_smoke || "$1" == rl_smoke_part1 || "$1" == hist_distill || "$1" == hist_sft_dev || "$1" == hist_grpo_dev || "$1" == hist_grpo || "$1" == hist_grpo_smoke ]]; then
  "$PY" -u -m fresh_reasoning.fewshot_restart.gpu_uuid
fi
exec "$PY" -u -m fresh_reasoning.full_pipeline.run "$1" --run "$RESTART_RUN" --kind "$2" --seed "$3" --epoch "$4"
