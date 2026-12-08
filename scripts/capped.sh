#!/usr/bin/env bash
# Run a command in a memory-capped user cgroup scope, without swap, so that an overrun kills only
# that command and not the whole laptop (an uncapped 10 GB cicc crashed it on 2026-12-03).
#
#   scripts/capped.sh [-m 6G] <command> [args...]
#
# Default cap: $CAP_MEM or 6G.
set -euo pipefail
mem="${CAP_MEM:-6G}"
if [[ "${1:-}" == "-m" ]]; then mem="$2"; shift 2; fi
exec systemd-run --user --scope -q -p "MemoryMax=${mem}" -p MemorySwapMax=0 -- "$@"
