#!/usr/bin/env bash
# Run train_patched.py until it reaches its last step, resuming from the run's checkpoint
# after a crash. Gives up after MAX_TRIES failures in a row without progress.
#
#   scripts/train_patched_loop.sh <config.yaml> run.name=<name> [overrides...]
#   TRAIN=train_trunk.py scripts/train_patched_loop.sh configs/patched/trunk.yaml run.name=<name>
#   TRAIN=train_trunk.py scripts/train_patched_loop.sh configs/patched/trunk_32k.yaml    (a config that names its run)
set -u
CONFIG=$1; shift
said() { python -c "from omegaconf import OmegaConf; print(OmegaConf.load('$CONFIG').run.get('$1') or '')"; }
NAME=$(printf '%s\n' "$@" | sed -n 's/^run\.name=//p' | tail -1)
OUT=$(printf '%s\n' "$@" | sed -n 's/^run\.out=//p' | tail -1)
NAME=${NAME:-$(said name)}; OUT=${OUT:-$(said out)}
[ -n "$NAME" ] || { echo "usage: $0 <config> [run.name=<name>] [overrides...]: the run has no name" >&2; exit 2; }
CKPT="$OUT/$NAME/$NAME.ckpt"
MAX_TRIES=${MAX_TRIES:-5}
TRAIN=${TRAIN:-train_patched.py}
step_of() { [ -f "$CKPT" ] && python -c "import torch; c = torch.load('$CKPT', map_location='cpu', weights_only=False); print(c.get('step', c.get('global_step')))" || echo 0; }
fails=0; last=$(step_of)
while true; do
  resume=(); [ -f "$CKPT" ] && resume=("run.resume=$CKPT")
  echo "$(date -u +%FT%TZ) start at step $last" >&2
  python "$(dirname "$0")/$TRAIN" --config "$CONFIG" "$@" "${resume[@]}" && exit 0
  now=$(step_of)
  if [ "$now" -gt "$last" ]; then fails=0; else fails=$((fails + 1)); fi
  last=$now
  [ "$fails" -ge "$MAX_TRIES" ] && { echo "no progress after $MAX_TRIES tries, stopping" >&2; exit 1; }
  sleep 60
done
