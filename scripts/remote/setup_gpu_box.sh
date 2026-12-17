#!/usr/bin/env bash
# One-shot setup on a rented Linux GPU box (run from the repo root, after `git clone`).
#   bash scripts/remote/setup_gpu_box.sh [/path/to/railsem19_train.tar]
#
# Defaults assume a persistent volume at /workspace (RunPod convention). Override with
#   WORKSPACE=/some/volume bash scripts/remote/setup_gpu_box.sh
# Set DATA_DIR to a local disk (e.g. DATA_DIR=/root/data) to read images from there
# instead of the network volume. Outputs always go to $WORKSPACE.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
TAR="${1:-$WORKSPACE/railsem19_train.tar}"
DATA_DIR="${DATA_DIR:-$WORKSPACE/data}"
OUT_DIR="$WORKSPACE/outputs"

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

step "tools (uv, tmux)"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v tmux >/dev/null || { apt-get update -qq && apt-get install -y -qq tmux; } || \
  echo "could not install tmux; use nohup or screen instead"

step "data"
mkdir -p "$DATA_DIR" "$OUT_DIR"
if [[ -d "$DATA_DIR/railsem19/jpgs/rs19_val" ]]; then
  echo "RailSem19 already extracted at $DATA_DIR/railsem19"
else
  [[ -f "$TAR" ]] || { echo "tarball not found: $TAR (upload it first)" >&2; exit 1; }
  tar -C "$DATA_DIR" -xf "$TAR"
fi
echo "images: $(ls "$DATA_DIR/railsem19/jpgs/rs19_val" | wc -l)"

step "environment variables (persisted to ~/.bashrc)"
for line in \
  "export PATH=\"\$HOME/.local/bin:\$PATH\"" \
  "export RAILVO_RAILSEM19=$DATA_DIR/railsem19" \
  "export RAILVO_OUTPUTS=$OUT_DIR"; do
  grep -qxF "$line" ~/.bashrc || echo "$line" >> ~/.bashrc
done
export RAILVO_RAILSEM19="$DATA_DIR/railsem19" RAILVO_OUTPUTS="$OUT_DIR"
echo "RAILVO_RAILSEM19=$RAILVO_RAILSEM19"
echo "RAILVO_OUTPUTS=$RAILVO_OUTPUTS"

step "python deps"
uv sync

step "checks"
uv run python scripts/check_env.py
uv run pytest -q

step "benchmark (mit-b2, 1024x576)"
uv run python scripts/bench_segformer.py --backbones nvidia/mit-b2 --batch-sizes 8 16 --workers 4 8

step "smoke training run"
uv run python scripts/train_segformer.py --smoke

cat <<EOF

Setup complete. Start the real run inside tmux so it survives disconnects:
  tmux new -s train
  uv run python scripts/train_segformer.py --name b2_full --batch-size 8 --num-workers 8
  (detach: Ctrl-b then d   |   reattach: tmux attach -t train)
Checkpoints and logs go to $OUT_DIR/segformer/<name>/
EOF
