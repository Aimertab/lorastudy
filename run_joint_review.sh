#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
navila_python=/root/data1/envs/navila-eval/bin/python
"$navila_python" -u joint.py native/mixed.json train native/mixed_joint.json
"$navila_python" -u pair_review.py --build
CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD/training_deps${PYTHONPATH:+:$PYTHONPATH}"     "$navila_python" -u pair_review.py --validate navila
if [[ ! -s navila_memory_probe/memory.json ]]; then
    python -u gpu_job.py env PYTHONPATH="$PWD/training_deps${PYTHONPATH:+:$PYTHONPATH}"         "$navila_python" -u "$PWD/train.py" "$PWD/native/mixed_joint.json"         "$PWD/navila_memory_probe" --joint --memory-probe > navila-memory-probe.log 2>&1
fi
"$navila_python" -u pair_review.py --publish
