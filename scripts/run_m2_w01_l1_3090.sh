#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON_BIN:-python}"
llm_id="${LLM_ID:-meta-llama/Llama-3.2-1B}"
sleep_csv="${SLEEP_COT_CSV:-src/data/sleep/sleep_cot.csv}"
if [[ -z "${SLEEP_COT_CSV:-}" && ! -f "$sleep_csv" && -f data/sleep/sleep_cot.csv ]]; then
    sleep_csv=data/sleep/sleep_cot.csv
fi

audit_dir=outputs/method2_audit
exp_name=sleep_from_m4_uv_m2_w01_l1
exp_dir="outputs/$exp_name"
baseline_dir="${BASELINE_UV_DIR:-results/sleep_from_m4_uv}"
mkdir -p -- "$exp_dir"

run_experiment() {
    if [[ ! -f "$sleep_csv" ]]; then
        printf 'Sleep-CoT CSV missing: %s. Set SLEEP_COT_CSV to the existing dataset path.\n' "$sleep_csv" >&2
        return 1
    fi

    if [[ ! -s "$audit_dir/train_phys_audit.csv" || ! -s "$audit_dir/val_phys_audit.csv" ]]; then
        "$python_bin" -u scripts/audit_sleep_train_physics.py --sleep-csv "$sleep_csv" \
            --output-dir "$audit_dir" --tokenizer "$llm_id" --allow-tokenizer-download || return
    fi

    local -a args=(
        --use_method2_loss --hard_cot_weight 0.1 --ans_loss_weight 1.0 --early_stop_metric ans_loss
        --sleep_stats_unit uv --batch_size 4 --seed 42 --gradient_checkpointing
        --sleep_csv "$sleep_csv" --llm_id "$llm_id" --gpu "${GPU_ID:-0}"
        --results_root outputs --exp_name "$exp_name" --audit_dir "$audit_dir" --baseline_dir "$baseline_dir"
    )
    if [[ -n "${M4_CKPT:-}" ]]; then
        args+=(--m4_ckpt "$M4_CKPT")
    fi

    "$python_bin" -u experiment/uv_fix/run_m4_uv.py "${args[@]}" --skip_post_eval || return
    "$python_bin" -u experiment/uv_fix/run_m4_uv.py "${args[@]}" --eval_only
}

run_experiment 2>&1 | tee -a "$exp_dir/run.log"
