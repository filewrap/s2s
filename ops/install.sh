#!/usr/bin/env bash
# Run from a trusted checkout as the machine account that will train.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$PWD
work=${WORK:-$base/experiments/field}
until_hours=${1:-5}
mirror=${MIRROR:-}
owner=$(id -un)
py=$base/.venv/bin/python
case "$until_hours" in 5|25|100|300|500) ;; *) echo "Select 5, 25, 100, 300 or 500 audio hours." >&2; exit 2 ;; esac
for path in "$base" "$work" "${mirror:-/tmp}"; do
  [[ "$path" =~ ^/[a-zA-Z0-9._/-]+$ && "$path" != / ]] || { echo "Use absolute paths without spaces or special characters." >&2; exit 2; }
done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
unit() {
  local name=$1 module=$2 extra=$3 envfile=$4 mounts=$5
  cat > "$tmp/s2s-$name.service" <<EOF
[Unit]
Description=S2S $name
After=network-online.target
Wants=network-online.target
RequiresMountsFor=$base $work $mounts
StartLimitIntervalSec=900
StartLimitBurst=4

[Service]
Type=simple
User=$owner
WorkingDirectory=$base
$envfile
Environment=PYTHONUNBUFFERED=1
UMask=0077
ExecStart=$py -m voice.$module --work $work $extra
Restart=on-failure
RestartSec=45
TimeoutStopSec=300
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF
}
unit train pipeline "--until $until_hours${mirror:+ --mirror $mirror}" "EnvironmentFile=-$work/worker.env" "$mirror"
unit dashboard dashboard "" "" ""
if [[ -n "${RENDER_DIR:-}" ]]; then
  mkdir -p "$RENDER_DIR"
  cp "$tmp"/*.service "$RENDER_DIR/"
  exit
fi
[[ -d /run/systemd/system ]] || { echo 'This host needs systemd. See docs/CONTINUOUS.md for direct commands.' >&2; exit 1; }
admin=()
if (( EUID )); then admin=(sudo); fi
if systemctl is-active --quiet s2s-train.service; then
  echo 'Worker already active. Stop it with systemctl before changing the configuration.' >&2
  exit 1
fi
umask 077
mkdir -p "$work"
[[ ! -f "$work/PAUSE" ]] || { echo "Remove $work/PAUSE to resume." >&2; exit 1; }
if [[ -n "$mirror" && ( ! -d "$mirror" || ! -w "$mirror" ) ]]; then
  echo 'Mount the writable backup directory first.' >&2; exit 1
fi
if [[ ! -x "$py" ]]; then python3 -m venv --system-site-packages .venv; fi
"$py" -m pip install -r requirements.txt
"$py" -c 'import torch; print(torch.cuda.get_device_name(), torch.zeros(1, device="cuda"))' || {
  echo 'Set up the NVIDIA driver and a CUDA build of PyTorch first.' >&2; exit 1
}
if (( until_hours > 5 )) && [[ ! -s "$work/worker.env" ]]; then
  if [[ -t 0 || -n "${HF_TOKEN:-}" ]]; then
    WORK="$work" bash ops/authorize.sh
  else
    echo "Plan access with bash ops/authorize.sh before the second stage."
  fi
fi
if [[ -n "${BUDGET_HOURS:-}" ]]; then
  "$py" - "$work" "$BUDGET_HOURS" <<'PY'
import math,sys,time
from pathlib import Path
from voice.pipeline import atomic
hours=float(sys.argv[2])
if not math.isfinite(hours) or hours<0:
    sys.exit("Invalid BUDGET_HOURS")
atomic(Path(sys.argv[1])/"deadline.json", time.time()+hours*3600 if hours else None)
PY
fi
"${admin[@]}" install -m 0644 "$tmp"/*.service /etc/systemd/system/
"${admin[@]}" systemctl daemon-reload
"${admin[@]}" systemctl enable s2s-dashboard s2s-train
"${admin[@]}" systemctl restart s2s-dashboard
"${admin[@]}" systemctl start s2s-train
echo "Monitor via http://127.0.0.1:8765 over a private tunnel. Logs: journalctl -u s2s-train -f"
