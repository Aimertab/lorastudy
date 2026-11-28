#!/usr/bin/env bash
set -euo pipefail
study_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/root/data1/ew-configs/nvidia_egl.json
export LD_LIBRARY_PATH=/root/data1/ew-configs/egl-550.54.14:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export OMP_NUM_THREADS=2
export KEEPER_PYTHON=/root/data1/envs/ew-m4/bin/python
navila_python=/root/data1/envs/navila-eval/bin/python
training_pythonpath="$study_dir/training_deps${PYTHONPATH:+:$PYTHONPATH}"
cd "$study_dir"

gpu() {
    python -u "$study_dir/gpu_job.py" env PYTHONPATH="$training_pythonpath" "$navila_python" -u "$@"
}

case "${1:-}" in
    render)
        gpu "$study_dir/prepare.py" train
        gpu "$study_dir/prepare.py" val_unseen
        ;;
    rewrite)
        python -u /root/data1/ew-ops/qwen_session.py bash "$study_dir/run_study.sh" rewrite-session
        ;;
    rewrite-session)
        "$navila_python" -u "$study_dir/rewrite.py" "$study_dir/train"
        "$navila_python" -u "$study_dir/rewrite.py" "$study_dir/val_unseen"
        ;;
    audit-session)
        "$navila_python" -u "$study_dir/route_audit.py" "$study_dir/train"
        "$navila_python" -u "$study_dir/route_audit.py" "$study_dir/val_unseen"
        "$navila_python" -u "$study_dir/export.py" "$study_dir/train" "$study_dir/native" --require-route-audit
        ;;
    smoke)
        gpu "$study_dir/train.py" "$study_dir/review_native/mixed.json" "$study_dir/pilot_adapter" --smoke
        ;;
    train)
        if ! rg -q '"route_audit_required": true' "$study_dir/native/coverage.json" 2>/dev/null; then
            python -u /root/data1/ew-ops/qwen_session.py bash "$study_dir/run_study.sh" audit-session
        fi
        if [[ ! -f "$study_dir/joint_training_approved.json" ]]; then
            if ! "$navila_python" -u "$study_dir/pair_review.py" --verify-preview 2>/dev/null; then
                bash "$study_dir/run_joint_review.sh"
            fi
            printf 'Training paused for explicit user confirmation of the 20 paired examples.\n'
            while [[ ! -f "$study_dir/joint_training_approved.json" ]]; do
                sleep 15
            done
        fi
        "$navila_python" -u "$study_dir/pair_review.py" --verify-approval
        if [[ ! -s "$study_dir/joint_pilot_adapter/adapter/adapter_model.safetensors" ]]; then
            "$navila_python" -u "$study_dir/joint.py" "$study_dir/review_native/mixed.json" \
                "$study_dir/review_render" "$study_dir/review_native/mixed_joint.json"
            gpu "$study_dir/train.py" "$study_dir/review_native/mixed_joint.json" \
                "$study_dir/joint_pilot_adapter" --joint --smoke
        fi
        for arm in original mixed; do
            if [[ ! -s "$study_dir/adapters/$arm/adapter/adapter_model.safetensors" ]]; then
                gpu "$study_dir/train.py" "$study_dir/native/$arm.json" "$study_dir/adapters/$arm"
            fi
        done
        if [[ ! -s "$study_dir/adapters/joint/adapter/adapter_model.safetensors" ]]; then
            gpu "$study_dir/train.py" "$study_dir/native/mixed_joint.json" "$study_dir/adapters/joint" --joint
        fi
        ;;
    evaluate)
        if [[ ! -s "$study_dir/eval/preliminary.json" ]]; then
            gpu "$study_dir/evaluate.py" "$study_dir/eval/base" --first 20
            gpu "$study_dir/evaluate.py" "$study_dir/eval/original" --adapter "$study_dir/adapters/original/adapter" --first 20
            gpu "$study_dir/evaluate.py" "$study_dir/eval/mixed" --adapter "$study_dir/adapters/mixed/adapter" --first 20
            gpu "$study_dir/evaluate.py" "$study_dir/eval/joint" --adapter "$study_dir/adapters/joint/adapter" --joint --first 20
            "$navila_python" -u "$study_dir/compare.py" "$study_dir/eval" --first 20
        fi
        gpu "$study_dir/evaluate.py" "$study_dir/eval/base"
        gpu "$study_dir/evaluate.py" "$study_dir/eval/original" --adapter "$study_dir/adapters/original/adapter"
        gpu "$study_dir/evaluate.py" "$study_dir/eval/mixed" --adapter "$study_dir/adapters/mixed/adapter"
        gpu "$study_dir/evaluate.py" "$study_dir/eval/joint" --adapter "$study_dir/adapters/joint/adapter" --joint
        gpu "$study_dir/evaluate.py" "$study_dir/eval/original_oracle" \
            --adapter "$study_dir/adapters/original/adapter" --rewrites "$study_dir/val_unseen"
        gpu "$study_dir/evaluate.py" "$study_dir/eval/mixed_oracle" \
            --adapter "$study_dir/adapters/mixed/adapter" --rewrites "$study_dir/val_unseen"
        "$navila_python" -u "$study_dir/compare.py" "$study_dir/eval"
        ;;
    *)
        printf 'Usage: %s {smoke|render|rewrite|train|evaluate}\n' "$0" >&2
        exit 2
        ;;
esac
