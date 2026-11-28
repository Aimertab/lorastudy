#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/root/data1/ew-configs/nvidia_egl.json
export LD_LIBRARY_PATH=/root/data1/ew-configs/egl-550.54.14:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export OMP_NUM_THREADS=2
study_dir=/root/data1/outputs/navila_reset_lora_20261125
navila_python=/root/data1/envs/navila-eval/bin/python
"$navila_python" -u "$study_dir/prepare.py" pilot
"$navila_python" -u "$study_dir/rewrite.py" "$study_dir/pilot"
