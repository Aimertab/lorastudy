#!/usr/bin/env bash
set -euo pipefail
study_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$study_dir"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
export KEEPER_PYTHON=/root/data1/envs/ew-m4/bin/python
navila_python=/root/data1/envs/navila-eval/bin/python
python -u /root/data1/ew-ops/qwen_session.py "$navila_python" -u "$study_dir/rewrite.py" "$study_dir/review_render" "$@"
"$navila_python" -u export.py review_render review_native --pilot
CUDA_VISIBLE_DEVICES= PYTHONPATH="$study_dir/training_deps${PYTHONPATH:+:$PYTHONPATH}"     "$navila_python" -u validate_pilot.py --render review_render --native review_native     --output review_native_validation.json --boundaries-and-endpoints
"$navila_python" -u review_report.py
