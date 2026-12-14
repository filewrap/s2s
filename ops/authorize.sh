#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=${WORK:-$PWD/experiments/field}
umask 077
mkdir -p "$work"
if [[ -z "${HF_TOKEN:-}" ]]; then
  read -rsp 'Hugging Face read token (hidden): ' HF_TOKEN
  echo
fi
[[ "$HF_TOKEN" =~ ^hf_[a-zA-Z0-9_]+$ ]] || { echo 'Check token format.' >&2; exit 1; }
export HF_TOKEN
.venv/bin/python -m voice.access
tmp=$(mktemp "$work/.auth.XXXXXXXX")
trap 'rm -f "$tmp"' EXIT
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$tmp"
mv "$tmp" "$work/worker.env"
echo 'Checked both dataset permissions and saved the worker credential.'
