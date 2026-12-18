#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
root=output/waymo_full_exp
results="$root/supervision_comparison_002"
mkdir -p "$results"
exec > >(tee "$results/evaluation.log") 2>&1

python_bin="/home/wzc/miniconda3/envs/street-gaussian/bin/python"
runs=("$root/waymo_train_002_all_views_83333" "$root/waymo_train_002_all_views_83333_densify")
echo "Waiting for both training and rendering jobs."
while true; do
    ready=0
    for run in "${runs[@]}"; do
        if [[ -s "$run/exit_code" ]]; then
            code=$(cat "$run/exit_code")
            if [[ "$code" != 0 ]]; then
                echo "$run exited with code $code. See $run/run.log." >&2
                exit 1
            fi
            ready=$((ready + 1))
        fi
    done
    if [[ "$ready" -eq "${#runs[@]}" ]]; then
        break
    fi
    sleep 30
done

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
if ! "$python_bin" -u script/compare_002_supervision.py; then
    echo "GPU evaluation failed. Retrying on CPU."
    "$python_bin" -u script/compare_002_supervision.py --device cpu
fi
