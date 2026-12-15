#!/usr/bin/env bash
# Job queue for the Colab VM (runs ON the VM, normally started by scripts/colab/kernel_launcher.py).
#
# Processes $GENREC_CTL/queue/*.job in lexical order through scripts/cloud/run_pipeline.sh, packs the
# small results of every job into $GENREC_CTL/results/<RUN>.tar.gz, and picks up jobs added later.
#
# Job file: KEY=VALUE lines, '#' comments (a whitelist reader - nothing is sourced or eval'ed):
#   RUN (required)  CONFIG (required)  OVERRIDES  EFFECTIVE_BATCH [256]  EVAL_SPLITS [val test]
#   REUSE_STAGES_FROM  KEEP (last, stages and/or selected)  INFER_MAX_SAMPLES  DIAG_SAMPLES  NUM_BEAMS
#   SELECT_CHECKPOINT (none|epochs: validation-selected epoch, see scripts/cloud/run_pipeline.sh)
#   SELECT_METRIC (e.g. HR@10; only with SELECT_CHECKPOINT=epochs)
# The JOB decides about selection: a job without SELECT_CHECKPOINT / SELECT_METRIC runs the pipeline with
# both unset, whatever the queue's own environment says.  After a successful job <run>/selected/ is deleted
# unless KEEP contains 'selected' (needs SELECT_CHECKPOINT=epochs; the weights are hard links, so deleting
# epoch_* or last/ does not remove them while selected/ stays).
# Session file $GENREC_CTL/session.env (same reader): PER_DEVICE_BATCH [16]  INFER_BATCH  ON_FAIL [stop|continue]
#
# Markers next to each job: <job>.running | <job>.done | <job>.failed, content "<unix> <exit|-> <RUN>".
# Delete a .failed marker to retry the job.  Files: queue.pid, queue.log, queue.exit (JSON),
# results/<RUN>.tar.gz + results/<RUN>.tar.gz.sha256 (the checksum appears only once the archive is complete;
# a job whose pack or checksum fails is marked failed and leaves no archive).
# Environment: GENREC_REPO [/content/genrec_cloud]  GENREC_ENV [/content/genrec_env]
#              GENREC_CTL [/content/genrec_ctl]  HF_HOME [/content/hf_cache]
# Exit codes: 0 queue drained or stopped, 1 a job failed (ON_FAIL=stop), 2 bad setup, 4 already running.
set -euo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/opt/bin:/usr/local/nvidia/bin:${PATH:-}"

REPO="${GENREC_REPO:-/content/genrec_cloud}"
ENV_DIR="${GENREC_ENV:-/content/genrec_env}"
CTL="${GENREC_CTL:-/content/genrec_ctl}"
export HF_HOME="${HF_HOME:-/content/hf_cache}"
QDIR="$CTL/queue"
mkdir -p "$QDIR" "$CTL/results"
# env.sh is written by vm_setup.sh (PATH, LD_LIBRARY_PATH, ...); it is our own file, not user input
# shellcheck disable=SC1091
[ -f "$CTL/env.sh" ] && . "$CTL/env.sh"

VALUE_RE='^[A-Za-z0-9_./=+:,@ -]*$'
JOB_KEYS="RUN CONFIG OVERRIDES EFFECTIVE_BATCH EVAL_SPLITS REUSE_STAGES_FROM KEEP INFER_MAX_SAMPLES DIAG_SAMPLES NUM_BEAMS SELECT_CHECKPOINT SELECT_METRIC"
SESSION_KEYS="PER_DEVICE_BATCH INFER_BATCH ON_FAIL"

ts() { date +%s; }
log() { echo "[$(date +%H:%M:%S)] queue: $*"; }

pid_alive() {
  local pid="$1" state
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  if [ -r "/proc/$pid/stat" ]; then
    state="$(sed 's/^.*) //' "/proc/$pid/stat" | cut -c1)"
    [ "$state" != Z ] || return 1
  fi
  return 0
}

# parse_kv <file> <assoc-array-name> <allowed keys>: whitelist reader, returns 1 with a message on error
parse_kv() {
  local file="$1" out="$2" allowed=" $3 " line key value n=0
  local -n _kv="$out"
  while IFS= read -r line || [ -n "$line" ]; do
    n=$((n + 1))
    [[ "$line" == *$'\r'* ]] && { echo "$file:$n: carriage return" >&2; return 1; }
    [[ "$line" =~ ^[[:space:]]*(#.*)?$ ]] && continue
    if ! [[ "$line" =~ ^([A-Z][A-Z0-9_]*)=(.*)$ ]]; then
      echo "$file:$n: expected KEY=VALUE" >&2; return 1
    fi
    key="${BASH_REMATCH[1]}"
    value="${BASH_REMATCH[2]}"
    case "$allowed" in *" $key "*) ;; *) echo "$file:$n: unknown key $key" >&2; return 1 ;; esac
    [[ "$value" =~ $VALUE_RE ]] || { echo "$file:$n: value of $key has characters outside [A-Za-z0-9_./=+:,@ -]" >&2; return 1; }
    [ -z "${_kv[$key]+x}" ] || { echo "$file:$n: duplicate key $key" >&2; return 1; }
    # trim surrounding blanks
    value="${value#"${value%%[! ]*}"}"
    value="${value%"${value##*[! ]}"}"
    _kv[$key]="$value"
  done <"$file"
}

# at most 9 digits: bash arithmetic wraps silently beyond 2^63
is_int() { [[ "${1:-}" =~ ^[1-9][0-9]{0,8}$ ]]; }
safe_rel() { [[ "$1" != /* && "$1" != *..* && "$1" =~ ^[A-Za-z0-9_.][A-Za-z0-9_./+-]*$ ]]; }
# an override is KEY=VALUE (OmegaConf dotlist, optional leading + to add a key); nothing that argparse
# of a downstream tool could take for an option
OVERRIDE_RE='^[+]{0,2}[A-Za-z_][A-Za-z0-9_.-]*=[A-Za-z0-9_./+:,@-]*$'

# ---- single instance -----------------------------------------------------------------------------
PREVIOUS_QUEUE=""
if [ -f "$CTL/queue.pid" ]; then
  old="$(cat "$CTL/queue.pid" 2>/dev/null || true)"
  if pid_alive "$old" && [ "$old" != "$$" ]; then
    echo "queue already running (pid $old)" >&2
    exit 4
  fi
  PREVIOUS_QUEUE="$old"
fi
echo "$$" >"$CTL/queue.pid"
# from here on everything this script (and the pipeline it starts) prints goes to queue.log
exec >>"$CTL/queue.log" 2>&1
REASON=error
CODE=0
finish() {
  local rc=$?
  [ "$CODE" -ne 0 ] || CODE=$rc
  if [ "$(cat "$CTL/queue.pid" 2>/dev/null || true)" = "$$" ]; then rm -f "$CTL/queue.pid"; fi
  printf '{"code": %d, "reason": "%s", "at": %d}\n' "$CODE" "$REASON" "$(ts)" >"$CTL/queue.exit"
}
trap finish EXIT
trap 'REASON=killed; CODE=143; exit 143' TERM INT HUP

# A queue killed on its own (kill -9 of this script) leaves its job running in the old process group.
# That job would race the restarted one for the GPU and the output directory: end it first.  Only a
# group that still runs part of a pipeline is touched.
reap_stale_group() {
  local pgid="$1" mine i
  [[ "$pgid" =~ ^[0-9]+$ ]] || return 0
  mine="$(ps -o pgid= -p "$$" 2>/dev/null | tr -d ' ')"
  [ "$pgid" != "$mine" ] || return 0
  command -v pgrep >/dev/null 2>&1 || return 0
  pgrep -g "$pgid" -f 'run_pipeline[.]sh|genrec' >/dev/null 2>&1 || return 0
  log "the previous queue (pid $pgid) died but its job is still running: terminating its process group"
  kill -TERM -- "-$pgid" 2>/dev/null || true
  for i in $(seq 1 40); do
    pgrep -g "$pgid" >/dev/null 2>&1 || return 0
    sleep 0.5
  done
  kill -KILL -- "-$pgid" 2>/dev/null || true
  sleep 1
}
[ -z "${PREVIOUS_QUEUE:-}" ] || reap_stale_group "$PREVIOUS_QUEUE"

# a .running marker without a live queue (killed / VM restarted) means "not finished": run it again
shopt -s nullglob
for stale in "$QDIR"/*.job.running; do rm -f "$stale"; done
shopt -u nullglob
rm -f "$CTL/queue.exit"

# ---- one job ---------------------------------------------------------------------------------------
# run_job <job file>; returns the job's exit code (0 ok); never aborts the queue with set -e
run_job() {
  local job="$1" name marker
  name="$(basename "$job")"
  marker="$QDIR/$name"
  local -A J=() S=()
  RUN_OF_JOB=""
  if ! parse_kv "$job" J "$JOB_KEYS"; then echo "$name: invalid job file" >&2; echo "$(ts) 2 -" >"$marker.failed"; return 2; fi
  if [ -f "$CTL/session.env" ] && ! parse_kv "$CTL/session.env" S "$SESSION_KEYS"; then
    echo "$name: invalid session.env" >&2; echo "$(ts) 2 -" >"$marker.failed"; return 2
  fi
  local run="${J[RUN]:-}" config="${J[CONFIG]:-}" overrides="${J[OVERRIDES]:-}"
  local effective="${J[EFFECTIVE_BATCH]:-256}" splits="${J[EVAL_SPLITS]:-val test}" keep="${J[KEEP]:-}"
  local per_device="${S[PER_DEVICE_BATCH]:-16}"
  local select="${J[SELECT_CHECKPOINT]:-}" metric="${J[SELECT_METRIC]:-}" has_val=0
  RUN_OF_JOB="$run"
  local err=""
  [[ "$run" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] || err="RUN '$run' is missing or not a simple name"
  [ -n "$err" ] || { [ -n "$config" ] && safe_rel "$config" && [ -f "$REPO/$config" ]; } || err="CONFIG '$config' is missing, unsafe or not a file under the repository"
  [ -n "$err" ] || is_int "$effective" || err="EFFECTIVE_BATCH '$effective' is not a positive integer"
  [ -n "$err" ] || is_int "$per_device" || err="PER_DEVICE_BATCH '$per_device' is not a positive integer"
  local s k
  if [ -z "$err" ]; then
    for s in $splits; do case "$s" in val | test) ;; *) err="EVAL_SPLITS may only contain val and test, got '$s'" ;; esac; done
    for k in $keep; do case "$k" in last | stages | selected) ;; *) err="KEEP may only contain last, stages and selected, got '$k'" ;; esac; done
    case "$select" in
      "" | none | epochs) ;;
      *) err="SELECT_CHECKPOINT may only be none or epochs, got '$select'" ;;
    esac
    [ -z "$metric" ] || [[ "$metric" =~ ^[A-Za-z][A-Za-z0-9_]*(@[1-9][0-9]{0,3})?$ ]] || err="SELECT_METRIC '$metric' is not a metric name such as HR@10"
    if [ -z "$err" ]; then
      case " $splits " in *" val "*) has_val=1 ;; *) has_val=0 ;; esac
      if [ "$select" = epochs ] && [ "$has_val" -eq 0 ]; then err="SELECT_CHECKPOINT=epochs needs val in EVAL_SPLITS"; fi
      [ -n "$err" ] || [ -z "$metric" ] || [ "$select" = epochs ] || err="SELECT_METRIC needs SELECT_CHECKPOINT=epochs"
      case " $keep " in *" selected "*) [ -n "$err" ] || [ "$select" = epochs ] || err="KEEP=selected needs SELECT_CHECKPOINT=epochs (nothing would be there)" ;; esac
    fi
    [ -n "${J[REUSE_STAGES_FROM]:-}" ] && ! safe_rel "${J[REUSE_STAGES_FROM]}" && err="REUSE_STAGES_FROM '${J[REUSE_STAGES_FROM]}' is unsafe"
    for k in INFER_MAX_SAMPLES DIAG_SAMPLES NUM_BEAMS; do
      [ -z "${J[$k]:-}" ] || is_int "${J[$k]}" || err="$k '${J[$k]}' is not a positive integer"
    done
  fi
  local -a ov=()
  if [ -z "$err" ]; then
    read -r -a ov <<<"$overrides"
    for k in ${ov[@]+"${ov[@]}"}; do
      [[ "$k" =~ $OVERRIDE_RE ]] || { err="OVERRIDES token '$k' is not KEY=VALUE"; continue; }
      s="${k#"${k%%[!+]*}"}"   # the pipeline strips leading '+' from the key: so must the guard
      case "$s" in
        train.per_device_batch_size=* | train.grad_accum_steps=* | output_dir=*)
          err="OVERRIDES must not set '${s%%=*}' (the session decides the micro-batch, the queue the output directory)" ;;
      esac
    done
  fi
  local accum=0
  if [ -z "$err" ]; then
    if [ $((effective % per_device)) -ne 0 ]; then
      err="EFFECTIVE_BATCH $effective is not divisible by PER_DEVICE_BATCH $per_device"
    else
      accum=$((effective / per_device))
    fi
  fi
  if [ -n "$err" ]; then
    log "job $name rejected: $err"
    echo "$(ts) 2 ${run:--}" >"$marker.failed"
    return 2
  fi

  echo "$(ts) - $run" >"$marker.running"
  log "=== job $name | run $run | $config | per-device $per_device x accum $accum = $effective | selection ${select:-none}${metric:+ ($metric)}"
  local -a envv=("PYTHON=$ENV_DIR/bin/python" "HF_HOME=$HF_HOME" "EVAL_SPLITS=$splits" "INFER_BATCH=${S[INFER_BATCH]:-16}")
  [ -z "${J[REUSE_STAGES_FROM]:-}" ] || envv+=("REUSE_STAGES_FROM=${J[REUSE_STAGES_FROM]}")
  for k in INFER_MAX_SAMPLES DIAG_SAMPLES NUM_BEAMS; do
    [ -z "${J[$k]:-}" ] || envv+=("$k=${J[$k]}")
  done
  [ -z "$select" ] || envv+=("SELECT_CHECKPOINT=$select")
  [ -z "$metric" ] || envv+=("SELECT_METRIC=$metric")
  local rc=0
  (
    cd "$REPO"
    # the job decides: nothing about selection is inherited from the queue's own environment
    exec env -u SELECT_CHECKPOINT -u SELECT_METRIC "${envv[@]}" bash scripts/cloud/run_pipeline.sh "$config" "output_dir=outputs/sft/$run" \
      "train.per_device_batch_size=$per_device" "train.grad_accum_steps=$accum" ${ov[@]+"${ov[@]}"}
  ) || rc=$?
  log "job $name: pipeline exit code $rc"

  # pack the small results (also after a failure: the logs help diagnosis)
  # The checksum file is the "archive is complete" signal for the puller (the tar is written in place):
  # remove the old one first, write the new one (temporary name + rename) only after the archive is done.
  # An archive is never left without its checksum: when packing or checksumming fails the job fails and
  # the partial archive is removed (nothing could pull it, and the supervisor would wait for it).
  local pack_rc=0 arch="$CTL/results/$run.tar.gz" sum=""
  rm -f "$arch.sha256" "$arch.sha256.tmp"
  (
    cd "$REPO"
    RUN_NAMES="$run" OUT="$arch" bash scripts/cloud/collect_results.sh
  ) || pack_rc=$?
  if [ "$pack_rc" -eq 0 ]; then
    if [ -f "$arch" ] && sum="$(sha256sum "$arch" | cut -d' ' -f1)" && [ -n "$sum" ] &&
      printf '%s  %s\n' "$sum" "$run.tar.gz" >"$arch.sha256.tmp" && mv -f "$arch.sha256.tmp" "$arch.sha256"; then
      :
    else
      log "job $name: could not checksum $arch"
      pack_rc=1
    fi
  fi
  if [ "$pack_rc" -ne 0 ]; then
    rm -f "$arch" "$arch.sha256.tmp"
    log "job $name: packing the results failed (exit $pack_rc)"
    [ "$rc" -ne 0 ] || rc="$pack_rc"
  fi

  if [ "$rc" -eq 0 ]; then
    # free the disk: weights are kept only when the job asks for them
    local d="$REPO/outputs/sft/$run" p
    shopt -s nullglob
    for p in "$d"/ckpt_* "$d"/epoch_*; do rm -rf -- "$p"; done
    case " $keep " in *" last "*) ;; *) rm -rf -- "$d/last" ;; esac
    case " $keep " in *" selected "*) ;; *) rm -rf -- "$d/selected" ;; esac
    case " $keep " in *" stages "*) ;; *) for p in "$d"/stage_*; do rm -rf -- "$p"; done ;; esac
    shopt -u nullglob
    echo "$(ts) 0 $run" >"$marker.done"
  else
    echo "$(ts) $rc $run" >"$marker.failed"
  fi
  rm -f "$marker.running"
  return "$rc"
}

next_job() {
  local f
  shopt -s nullglob
  for f in "$QDIR"/*.job; do
    if [ ! -e "$f.running" ] && [ ! -e "$f.done" ] && [ ! -e "$f.failed" ]; then
      echo "$f"
      shopt -u nullglob
      return 0
    fi
  done
  shopt -u nullglob
  return 1
}

# ---- main loop ---------------------------------------------------------------------------------------
log "started (pid $$, repo $REPO, ctl $CTL)"
while true; do
  if [ -e "$CTL/STOP" ]; then REASON=stop; break; fi
  job="$(next_job)" || { REASON=empty; break; }
  declare -A _S=()
  ON_FAIL=stop
  if [ -f "$CTL/session.env" ] && parse_kv "$CTL/session.env" _S "$SESSION_KEYS" 2>/dev/null; then
    ON_FAIL="${_S[ON_FAIL]:-stop}"
  fi
  unset _S
  rc=0
  run_job "$job" || rc=$?
  if [ "$rc" -ne 0 ]; then
    log "job $(basename "$job") FAILED (exit $rc)"
    if [ "$ON_FAIL" != continue ]; then CODE="$rc"; REASON=failed; break; fi
  fi
done
log "finished: $REASON"
[ "$REASON" != failed ] || exit 1
exit 0
