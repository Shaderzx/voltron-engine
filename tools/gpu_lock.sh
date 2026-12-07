#!/usr/bin/env bash
# Portable macOS GPU mutex serializer (no flock required; atomic mkdir lock with stale-PID cleanup)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCKDIR="${VOLTRON_GPU_LOCK:-$(dirname "$SCRIPT_DIR")/.gpu.lock}"
PIDFILE="$LOCKDIR/pid"
cleanup() { rm -rf "$LOCKDIR" 2>/dev/null || true; }
while ! mkdir "$LOCKDIR" 2>/dev/null; do
  if [[ -f "$PIDFILE" ]]; then
    old_pid=$(cat "$PIDFILE" 2>/dev/null || true)
    if [[ -n "$old_pid" ]] && ! kill -0 "$old_pid" 2>/dev/null; then
      rm -rf "$LOCKDIR" 2>/dev/null || true
      continue
    fi
  fi
  sleep 0.2
done
echo $$ > "$PIDFILE"
trap cleanup EXIT INT TERM
"$@"
