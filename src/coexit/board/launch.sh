#!/bin/bash
# Board launcher (PLAN_v1 sec. 5.4 and 5.5): preflight in the foreground, then the run as a setsid nohup daemon
# with a memory watchdog. No docker. It never deletes anything.
#
# usage: [COEXIT_SUDO=nopasswd|stdin] bash src/coexit/board/launch.sh PLAN OUT [LIMIT_MB]
#
#   PLAN         plan.json from `python -m coexit plan` on the laptop.
#   OUT          run directory. Preflight refuses it unless it is absent, empty, or holds plan.json with the same
#                plan sha256 (then the run resumes and skips every condition with a valid manifest).
#   LIMIT_MB     watchdog limit; default session.memory_watchdog_mb of the plan. Below it the watchdog kills the
#                process group of the run (the board hung at MemAvailable of about 85 MB on 2026-10-20).
#   COEXIT_SUDO  nopasswd (default): one sudoers NOPASSWD line for the installed root helper.
#                stdin: only on an interactive terminal. `read -rs` takes the secret into a shell variable that
#                is never exported. printf (a bash builtin, so no argv) pipes it once into preflight and once into
#                the daemon, then it is unset. It never goes to a file, an argv, a log or the env.
#
# Paths come from configs/board_local.json (venv_python here; root_helper_path in preflight and run).
# The daemon and watchdog log is OUT.log, the daemon pid is in OUT.pid (both next to OUT, not inside it).
set -eu
if [ $# -lt 2 ]; then
  echo "usage: [COEXIT_SUDO=nopasswd|stdin] $0 PLAN OUT [LIMIT_MB]" >&2
  exit 2
fi
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
PLAN=$(realpath "$1")
OUT=$(realpath -m "${2%/}")
MODE=${COEXIT_SUDO:-nopasswd}
LOCAL="$ROOT/configs/board_local.json"
LOG="$OUT.log"
case "$MODE" in
  nopasswd | stdin) ;;
  *) echo "launch.sh: COEXIT_SUDO must be nopasswd or stdin, got '$MODE'" >&2; exit 2 ;;
esac
PY=$(/usr/bin/python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["venv_python"])' "$LOCAL")
LIMIT=${3:-$("$PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["session"]["memory_watchdog_mb"])' "$PLAN")}
ARGS=(--plan "$PLAN" --out "$OUT" --local "$LOCAL" --sudo "$MODE")
cd "$ROOT"
export PYTHONPATH="$ROOT/src" PYTHONDONTWRITEBYTECODE=1

if [ "$MODE" = stdin ]; then
  if [ ! -t 0 ]; then
    echo "launch.sh: COEXIT_SUDO=stdin needs an interactive terminal (agents and non-interactive ssh cannot type)" >&2
    exit 2
  fi
  IFS= read -rs -p "sudo password for the CoExit root helper (not stored) " pw
  echo >&2
  printf '%s\n' "$pw" | "$PY" -m coexit.board preflight "${ARGS[@]}"
  printf '%s\n' "$pw" | setsid nohup "$PY" -m coexit.board run "${ARGS[@]}" >> "$LOG" 2>&1 &
  PID=$!
  unset pw
else
  "$PY" -m coexit.board preflight "${ARGS[@]}" < /dev/null
  setsid nohup "$PY" -m coexit.board run "${ARGS[@]}" >> "$LOG" 2>&1 < /dev/null &
  PID=$!
fi
echo "$PID" > "$OUT.pid"

# Watchdog: setsid made the daemon a process group leader (pgid = PID), and its servers and the telemetry
# sampler stay in that group, so `kill -- -PID` reaches all of them.
setsid nohup bash -c '
  pid=$1 limit=$2 log=$3
  while kill -0 "$pid" 2>/dev/null; do
    m=$(awk "/MemAvailable/ {print int(\$2 / 1024)}" /proc/meminfo)
    if [ "$m" -lt "$limit" ]; then
      echo "$(date +%T) watchdog: MemAvailable $m MB < $limit MB, killing process group $pid" >> "$log"
      kill -TERM -- "-$pid" 2>/dev/null || true
      sleep 5
      kill -KILL -- "-$pid" 2>/dev/null || true
      exit 1
    fi
    sleep 1
  done' _ "$PID" "$LIMIT" "$LOG" > /dev/null 2>&1 < /dev/null &
echo "PID=$PID watchdog=$! limit=${LIMIT}MB mode=$MODE log=$LOG"
