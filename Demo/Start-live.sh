#!/bin/sh
set -eu
demo=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project="$demo/../Food-101-Vision-Transformer"
if [ ! -f "$project/models.py" ]; then
    project="$demo/.."
fi
python="$project/.venv/bin/python"
if [ ! -x "$python" ]; then
    python=python3
fi
export HF_HUB_OFFLINE=1
exec "$python" -B "$demo/run.py" "$@"
