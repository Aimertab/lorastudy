#!/usr/bin/env bash
set -euo pipefail
study_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
qwen_python=/root/data1/venvs/qwen35/bin/python
navila_python=/root/data1/envs/navila-eval/bin/python
export TOKENIZERS_PARALLELISM=false
cd "$study_dir"

status() {
    python - "$1" "${2:-}" <<'PY'
from datetime import datetime
from pathlib import Path
import sys
from prepare import read,write
path=Path('qwen_status.json')
old=read(path) if path.exists() else {}
when=datetime.now().astimezone().isoformat(timespec='seconds')
stage,arm=sys.argv[1:]
write(path,dict(started=old.get('started',when),updated=when,stage=stage,arm=arm))
PY
}

gpu() {
    python -u "$study_dir/gpu_job.py" "$@"
}

train_adapter() {
    local arm=$1 dataset=$1
    local flags=()
    if [[ $arm == joint ]]; then
        dataset=mixed_joint
        flags=(--joint)
    fi
    if [[ ! -s "$study_dir/qwen_adapters/$arm/adapter/adapter_model.safetensors" ]]; then
        status train "$arm"
        gpu "$qwen_python" -u "$study_dir/qwen_train.py" "$study_dir/native/$dataset.json"             "$study_dir/qwen_adapters/$arm" "${flags[@]}"
    fi
}

evaluate_arm() {
    local arm=$1
    shift
    local flags=()
    if [[ $arm != base ]]; then
        flags=(--adapter "$study_dir/qwen_adapters/$arm/adapter")
    fi
    if [[ $arm == joint ]]; then
        flags+=(--joint)
    fi
    status evaluate "$arm"
    gpu python -u "$study_dir/qwen_eval_session.py" "$study_dir/qwen_eval/$arm" "${flags[@]}" "$@"
}

if [[ ! -s "$study_dir/qwen_pilot_adapter/adapter/adapter_model.safetensors" ]]; then
    status smoke
    gpu "$qwen_python" -u "$study_dir/qwen_train.py" "$study_dir/review_native/mixed_joint.json"         "$study_dir/qwen_pilot_adapter" --joint --smoke
fi
for arm in original mixed joint; do
    train_adapter "$arm"
done
if [[ ! -s "$study_dir/qwen_eval/preliminary.json" ]]; then
    for arm in base original mixed joint; do
        evaluate_arm "$arm" --first 20
    done
    "$navila_python" -u "$study_dir/compare.py" "$study_dir/qwen_eval" --first 20 --qwen
fi
for arm in base original mixed joint; do
    evaluate_arm "$arm"
done
"$navila_python" -u "$study_dir/compare.py" "$study_dir/qwen_eval" --qwen
status complete
