#!/bin/bash
# One SLURM job of the label-first loop on Bender: a list of pipeline stages run in order.
# Each stage is "stage,kind,seed,epoch,marker[|marker]"; a stage whose marker file exists is skipped.
#
# A job group has several attempts, chained so that each starts when the one before has ended for any reason
# (wall-time limit, node failure, pause). An attempt continues where the last one stopped:
# - GRPO and the SFT control save their full training state before the wall-time limit and exit with code 75;
# - evaluations continue from their saved answers; other stages start again.
# When all stages of the group are done, the remaining attempts are cancelled so that the next group starts at once.
# If the last attempt fails, an ABORT file stops every later job of the same seed; the other seed goes on.
set -uo pipefail
: "${BIORED_RUN:?}" "${BIORED_LF_ROOT:?}" "${BIORED_GROUP:?}" "${BIORED_ATTEMPT:?}" "${BIORED_ATTEMPTS:?}" "${BIORED_WALL_SECONDS:?}"
# Training stops and saves five minutes before the limit at the latest (see rltrain.out_of_time).
export BIORED_DEADLINE=$(( $(date +%s) + BIORED_WALL_SECONDS - 300 ))
JOB="$BIORED_RUN/code/fresh_reasoning/bender/job.sh"
JOBS="$BIORED_LF_ROOT/jobs.tsv"
SEED="${BIORED_GROUP%%_*}"
ABORT="$(dirname "$BIORED_RUN")/ABORT"
echo "group=$BIORED_GROUP attempt=$BIORED_ATTEMPT/$BIORED_ATTEMPTS run=$BIORED_RUN job=${SLURM_JOB_ID:-} host=$(hostname) $(date)"

if [ -e "$ABORT" ]; then
  echo "ABORT file present, nothing is run: $(cat "$ABORT")"
  exit 1
fi

is_done() {  # marker[|marker]: any of the alternatives exists
  local alternatives m
  IFS='|' read -ra alternatives <<< "$1"
  for m in "${alternatives[@]}"; do [ -e "$BIORED_RUN/$m" ] && return 0; done
  return 1
}

later_attempts() {  # job IDs of the later attempts of this group
  [ -f "$JOBS" ] && awk -F'\t' -v g="$BIORED_GROUP" -v a="$BIORED_ATTEMPT" '$2 == g && $3 + 0 > a + 0 {print $1}' "$JOBS"
}

later_jobs() {  # job IDs of every job of this seed submitted after this one
  [ -f "$JOBS" ] && awk -F'\t' -v me="${SLURM_JOB_ID:-0}" -v s="${SEED}_" 'found && index($2, s) == 1 {print $1} $1 == me {found = 1}' "$JOBS"
}

cancel() {  # best effort: without scancel the remaining jobs still end by themselves within minutes
  local ids
  ids=$(cat)
  [ -n "$ids" ] && command -v scancel >/dev/null && scancel $ids 2>/dev/null
  return 0
}

fail() {
  echo "STAGE FAILED: $1 (exit code $2)"
  if [ "$BIORED_ATTEMPT" -ge "$BIORED_ATTEMPTS" ]; then
    echo "group $BIORED_GROUP failed in its last attempt: stage $1, job ${SLURM_JOB_ID:-}, $(date)" > "$ABORT"
    echo "Last attempt: ABORT written, later jobs are cancelled."
    later_jobs | cancel
  fi
  exit 1
}

pending=0
for spec in "$@"; do
  IFS=, read -r stage kind seed epoch marker <<< "$spec"
  is_done "$marker" || pending=1
done
if [ "$pending" = 0 ]; then
  echo "All stages of $BIORED_GROUP are already done."
  later_attempts | cancel
  exit 0
fi

# GPU jobs: make sure the allocated GPU has no other process (wait up to 15 minutes, then fail clearly).
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null; then
  for i in $(seq 1 30); do
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
    [ "$busy" = 0 ] && break
    echo "GPU $CUDA_VISIBLE_DEVICES busy ($busy processes), waiting ($i/30)"; sleep 30
  done
  [ "$busy" = 0 ] || { echo "GPU still busy after 15 minutes"; exit 1; }
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
fi

for spec in "$@"; do
  IFS=, read -r stage kind seed epoch marker <<< "$spec"
  if is_done "$marker"; then echo "skip $stage $kind $seed $epoch"; continue; fi
  echo "=== $stage $kind $seed $epoch $(date)"
  bash "$JOB" "$stage" "$kind" "$seed" "$epoch"
  code=$?
  if [ "$code" = 75 ]; then
    echo "PAUSED before the wall-time limit: $stage $kind $seed. The next attempt continues. $(date)"
    exit 75
  fi
  [ "$code" = 0 ] || fail "$stage $kind $seed $epoch" "$code"
  is_done "$marker" || fail "$stage $kind $seed $epoch ended without its output $marker" 0
done
echo "ALL STAGES DONE $BIORED_GROUP $(date)"
later_attempts | cancel
exit 0
