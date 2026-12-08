#!/usr/bin/env bash
# Run one heavy command (nvcc/cicc/ptxas, a docker build, fencecut on large PTX) while holding one
# of two machine-wide slots, so that parallel agents never run more than 2 heavy jobs at once
# (CLAUDE.md, laptop memory). Waits for a free slot. The command still needs its own memory cap:
#   scripts/heavy.sh scripts/capped.sh -m 6G nvcc ...
#   scripts/heavy.sh docker run --rm --memory=6g --memory-swap=6g ...   (capped.sh does not cover containers)
set -u
# Default: one per-user directory that outlives sessions (session scratchpads did not).
LOCKS=${HEAVY_LOCK_DIR:-${XDG_RUNTIME_DIR:-/tmp}/fencecut-heavy-locks}
mkdir -p "$LOCKS"
while true; do
  for slot in 1 2; do
    exec 9>"$LOCKS/slot$slot"
    if flock -n 9; then
      echo "[heavy.sh] slot $slot: $*" >&2
      "$@"
      rc=$?
      flock -u 9
      exit $rc
    fi
    exec 9>&-
  done
  sleep 5
done
