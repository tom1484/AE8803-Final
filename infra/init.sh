#!/usr/bin/env bash
# Project setup on the instance (ml-infra `remote.init`). ws-init runs it from the repo
# root (/workspace/project) with the ml-infra environment loaded, after every
# `gpu launch`, `gpu init` and `gpu start`, and on every boot. Idempotent, and quick
# when there is nothing to do.
set -euo pipefail

# 1. Python packages, whenever infra/requirements.txt changes. PyTorch comes with the image.
#    After editing it locally: gpu sync-up <alias> && gpu init <alias>
req=infra/requirements.txt
stamp=/workspace/runtime/requirements.sha256
if ! sha256sum --status -c "$stamp" 2>/dev/null; then
  echo "init: pip install -r $req"
  python3 -m pip install -q --no-cache-dir --root-user-action=ignore -r "$req"
  sha256sum "$req" > "$stamp"
fi

# 2. The pretrained Neural A* (an ml-infra asset, since *.ckpt files are never synced), linked
#    where risk_aware/evaluate.py and eval_sensors.py look for it.
. /opt/mlinfra/lib/common.sh
ckpt="model/mazes_032_moore_c8/lightning_logs/version_0/checkpoints/epoch=33-step=272.ckpt"
asset="$(asset_path pretrained_neural_astar)"
if [ -f "$asset" ] && [ ! -e "$ckpt" ]; then
  mkdir -p "$(dirname "$ckpt")"
  ln -sfn "$asset" "$ckpt"
  echo "init: linked the pretrained Neural A* checkpoint"
elif [ ! -e "$ckpt" ]; then
  echo "init: warning: no pretrained Neural A* checkpoint ($asset); evaluation scripts need it, training doesn't"
fi
