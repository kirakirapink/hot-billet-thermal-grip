#!/usr/bin/env bash
# Run on a dedicated X display, e.g. xvfb-run -a -s '-screen 0 1024x768x24' bash benchmarks/check_gui_linux.sh
# Requires Python dependency/GLX, xdotool, and xdotool; `live_capture.py` separately verifies rendered images.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DISPLAY:?Run on a dedicated X display with GPU or software-GL support}"
python="${PYTHON:-python}"
out="${1:-runs/gui_linux}"
mkdir -p "$out"
log="$out/viewer.log"
"$python" -m benchmarks.live_mujoco --viewer > "$log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
win=
for ((i=0;i<45;i++)); do
  win=$(xdotool search --onlyvisible --pid "$pid" --name MuJoCo 2>/dev/null | tail -1 || true)
  if [ -n "$win" ]; then break; fi
  if ! kill -0 "$pid" 2>/dev/null; then cat "$log"; exit 2; fi
  sleep .2
done
if [ -z "$win" ]; then cat "$log"; exit 2; fi
xdotool windowfocus --sync "$win"
xdotool key g
xdotool key --repeat 16 --delay 65 d
sleep 1.25
xdotool key --repeat 16 --delay 230 w
sleep 1.5
xdotool key --repeat 4 --delay 300 q
sleep 1.4
xdotool key o
sleep 2
"$python" -m benchmarks.gui_log_check "$log" --output "$out/summary.json"
