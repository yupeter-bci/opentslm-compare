#!/usr/bin/env python3
"""Finish Method 2 v2 evaluation using any complete predictions already on disk."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiment.har_vs_m4.trainer import (
    STAGE_NAME,
    configure_sleep_dataset_path,
    validate_and_load_sp_checkpoint,
)
from experiment.uv_fix.method2_v2_evaluation import evaluate_v2_run
from experiment.uv_fix.run_m4_uv import METHOD2_V2_EXP_NAME
from scripts.audit_sleep_train_physics import load_tokenizer
from scripts.eval_m2_bos_probe_full import DEFAULT_BASELINE, DEFAULT_BATCH_SIZE, llama_snapshot, repo_path


def load_saved_checkpoint(exp_dir, snapshot, device_name, name, expected_epoch):
    import torch

    from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP

    checkpoint = exp_dir / STAGE_NAME / "checkpoints" / f"{name}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA is required when predictions must be generated.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    model = OpenTSLMSP(llm_id=str(snapshot), device=str(device)).to(device)
    if not torch.cuda.is_bf16_supported():
        model.llm.to(dtype=torch.float16)
    model.enable_lora(lora_r=16, lora_alpha=32, lora_dropout=0.0)
    loaded = validate_and_load_sp_checkpoint(model, checkpoint, name, expect_lora=True)
    actual_epoch = loaded["checkpoint"].get("epoch")
    if actual_epoch != expected_epoch:
        raise ValueError(f"{checkpoint.name} has epoch {actual_epoch}, expected {expected_epoch}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_dir", type=Path, default=Path("outputs") / METHOD2_V2_EXP_NAME)
    parser.add_argument("--baseline_dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--sleep_csv", type=Path, help="Path to the original Sleep-CoT CSV")
    parser.add_argument("--llm_id", type=Path, help="Local Llama snapshot if the original path has changed")
    parser.add_argument("--clean_predictions", type=Path, help="Optional backup of the clean-total predictions")
    parser.add_argument("--eval_batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--regenerate_missing_clean", action="store_true",
                        help="Allow checkpoint-only inference if the clean-total predictions are missing")
    args = parser.parse_args()
    if args.eval_batch_size < 1:
        parser.error("--eval_batch_size must be at least 1")

    exp_dir = repo_path(args.exp_dir)
    manifest = exp_dir / "method2_training.json"
    if not manifest.is_file():
        parser.error(f"The completed Method 2 v2 training manifest is missing: {manifest}")
    state = json.loads(manifest.read_text(encoding="utf-8"))
    settings = state["settings"]
    if not settings.get("method2_v2") or settings.get("sleep_stats_unit") != "uv":
        parser.error(f"Expected a Method 2 v2 uV experiment: {manifest}")

    csv_path = configure_sleep_dataset_path(str(args.sleep_csv) if args.sleep_csv else None)
    if not csv_path.is_file():
        parser.error(f"Sleep-CoT CSV is missing: {csv_path}. Pass --sleep_csv with the original file.")
    backup = repo_path(args.clean_predictions) if args.clean_predictions else None
    if backup is not None and not backup.is_file():
        parser.error(f"Prediction backup is missing: {backup}")

    recorded = repo_path(Path(settings["llm_id"]))
    snapshot = llama_snapshot(args.llm_id or (recorded if recorded.is_dir() else None))
    tokenizer, _ = load_tokenizer(str(snapshot))

    def load_model(name, epoch):
        return load_saved_checkpoint(exp_dir, snapshot, args.device, name, epoch)

    evaluate_v2_run(exp_dir, repo_path(args.baseline_dir), csv_path, state["best"], args.eval_batch_size,
                    tokenizer.eos_token, load_model, require_existing_clean=not args.regenerate_missing_clean,
                    clean_backup=backup)


if __name__ == "__main__":
    main()
