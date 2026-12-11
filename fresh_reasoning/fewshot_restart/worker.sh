#!/bin/bash
set -euo pipefail
: "${RESTART_RUN:?}"
: "${RESTART_SUBMISSION:?}"
cd /jwd
unset PYTHONHOME PYTHONPATH
export HF_HUB_OFFLINE=1 HF_HOME=/jwd/hf PYTHONPYCACHEPREFIX=/jwd/pycache OMP_NUM_THREADS=4
export XDG_CACHE_HOME=/jwd/cache VLLM_WORKER_MULTIPROC_METHOD=spawn
# System Python checks archive bytes before executing the packaged runtime/source.
python3 - <<'PY'
import hashlib, json, os
from pathlib import Path
submission = Path(os.environ['RESTART_SUBMISSION'])
snapshot = json.loads((submission/'snapshot.json').read_text())
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
assert sha('code.tar.gz') == snapshot['code_sha256'], 'Source archive changed'
assert sha(submission/'worker.sh') == snapshot['worker_sha256'], 'Worker changed'
assert sha(snapshot['runtime_path']) == snapshot['runtime_sha256'], 'Runtime archive changed'
PY
if [[ "$1" == runtime ]]; then
  tar -xzf /cephfs/user/s07drexh/marked_refresh_runtime_v2.tar.gz
else
  python3 - <<'PYCODE'
import hashlib,json,os
from pathlib import Path
r=Path(os.environ['RESTART_RUN'])/'runtime'
receipt=json.loads((r/'completed.json').read_text())
assert receipt['passed']
for name,digest in receipt['files'].items():
    h=hashlib.sha256()
    with (r/name).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    assert h.hexdigest()==digest, 'Runtime file changed: '+name
PYCODE
  tar -xzf "$RESTART_RUN/runtime/diagnostic-runtime.tar.gz"
fi
tar -xzf code.tar.gz
PY=/jwd/refresh-runtime/venv/bin/python
# One writer per stage even if an operator accidentally submits a duplicate node.
mkdir -p "$RESTART_RUN/stage_locks"
exec 9>"$RESTART_RUN/stage_locks/${1}_${2}_${3}_${4}.lock"
flock -n 9
"$PY" - <<'PY'
import os
from pathlib import Path
from fresh_reasoning.contracts import load, require, sha, sources
root=Path('/jwd')
for name,digest in load(root/'UPLOAD_SHA256.json').items():
    require(sha(root/name)==digest,'Packaged file changed: '+name)
require(load(Path(os.environ['RESTART_SUBMISSION'])/'snapshot.json')['sources']==sources(),'Source snapshot differs')
PY
if [[ "$1" != runtime ]]; then
 "$PY" -u -m fresh_reasoning.fewshot_restart.gpu_uuid
fi
if [[ "$1" == runtime ]]; then
 export DIAGNOSTIC_RUN="$RESTART_RUN"
 exec bash fresh_reasoning/diagnostic_continuation/runtime.sh
elif [[ "$1" == validate ]]; then
 "$PY" -u -m fresh_reasoning.fewshot_restart.validate --run "$RESTART_RUN"
else
 exec "$PY" -u -m fresh_reasoning.fewshot_restart.run "$1" --run "$RESTART_RUN" --arm "$2" --seed "$3" --epoch "$4"
fi
