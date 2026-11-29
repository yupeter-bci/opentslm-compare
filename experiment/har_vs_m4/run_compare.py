#!/usr/bin/env python3
"""
Unified runner for the controlled OpenTSLM-SoftPrompt (Llama-3.2-1B) comparison:
  - Experiment A (`sleep_from_har`): Official HAR checkpoint -> fine-tune Sleep-CoT
  - Experiment B (`sleep_from_m4`):  Official M4 checkpoint  -> fine-tune Sleep-CoT

Reuses OpenTSLM's native `CurriculumTrainer.stage4_sleep_cot` and `parse_sleep_cot_data.py`
without modifying any original OpenTSLM source code.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

# Align CUDA GPU indices with `nvidia-smi` physical PCI bus order BEFORE importing torch
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


EXPERIMENT_SPECS = {
    "sleep_from_har": {
        "env_key": "HAR_CKPT",
        "default_ckpt": "OpenTSLM/llama-3.2-1b-har-sp",
        "expect_lora": True,
        "load_lora": True,
        "from_scratch": False,
        "description": "Official HAR-CoT SP (Encoder+Projector+HAR-LoRA) -> Sleep-CoT",
    },
    "sleep_from_m4": {
        "env_key": "M4_CKPT",
        "default_ckpt": "OpenTSLM/llama-3.2-1b-m4-sp",
        "expect_lora": False,
        "load_lora": False,
        "from_scratch": False,
        "description": "Official M4 Captioning SP (Encoder+Projector + Fresh LoRA) -> Sleep-CoT",
    },
    "sleep_from_har_no_lora": {
        "env_key": "HAR_CKPT",
        "default_ckpt": "OpenTSLM/llama-3.2-1b-har-sp",
        "expect_lora": True,
        "load_lora": False,
        "from_scratch": False,
        "description": "Ablation: Official HAR Encoder+Projector ONLY + Fresh LoRA -> Sleep-CoT",
    },
    "sleep_from_scratch": {
        "env_key": None,
        "default_ckpt": None,
        "expect_lora": None,
        "load_lora": False,
        "from_scratch": True,
        "description": "Baseline: From Scratch (Random Encoder+Projector + Fresh LoRA) -> Sleep-CoT",
    },
}


def load_dotenv_file(env_path: Path) -> Dict[str, str]:
    """Minimal dependency-free `.env` parser (does not overwrite existing env vars)."""
    loaded: Dict[str, str] = {}
    if not env_path.is_file():
        return loaded

    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            elif " #" in val:
                val = val.split(" #", 1)[0].strip()
            if key and val != "":
                os.environ.setdefault(key, val)
                loaded[key] = os.environ[key]
    return loaded


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Controlled Sleep-CoT comparison for OpenTSLM-SoftPrompt (Llama-3.2-1B): "
            "sleep_from_har vs sleep_from_m4"
        )
    )
    parser.add_argument(
        "--env_file",
        type=str,
        default=str(Path("experiment") / ".env"),
        help="Path to .env file (default: experiment/.env; ignored if absent)",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(EXPERIMENT_SPECS.keys()),
        default=["sleep_from_har", "sleep_from_m4"],
        help=(
            "Experiments to run serially (choices: sleep_from_har, sleep_from_m4, "
            "sleep_from_har_no_lora, sleep_from_scratch)"
        ),
    )
    parser.add_argument(
        "--llm_id",
        type=str,
        default=None,
        help="Base LLM ID or local path (default: env LLM_ID or meta-llama/Llama-3.2-1B)",
    )
    parser.add_argument(
        "--har_ckpt",
        type=str,
        default=None,
        help="Official HAR SP checkpoint (.pt path or HF repo ID, default: OpenTSLM/llama-3.2-1b-har-sp)",
    )
    parser.add_argument(
        "--m4_ckpt",
        type=str,
        default=None,
        help="Official M4 SP checkpoint (.pt path or HF repo ID, default: OpenTSLM/llama-3.2-1b-m4-sp)",
    )
    parser.add_argument(
        "--sleep_csv",
        type=str,
        default=None,
        help="Optional path to sleep_cot.csv (default: env SLEEP_COT_CSV or OpenTSLM default)",
    )
    parser.add_argument(
        "--results_root",
        type=str,
        default=None,
        help="Root output directory (default: env RESULTS_ROOT or 'results')",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Training batch size override (default: None -> uses OpenTSLM BATCH_SIZE=4)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override ('cuda', 'cuda:1', 'cpu', 'mps'; default: auto-pick freest GPU)",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="Physical GPU ID matching nvidia-smi (e.g., '1'); sets CUDA_VISIBLE_DEVICES inside Python",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed reset before each experiment (default: env SEED or 42)",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        default=False,
        help="Enable gradient checkpointing",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        default=False,
        help="Skip training and only evaluate existing stage4 best_model.pt in each experiment dir",
    )
    parser.add_argument(
        "--force_rerun",
        action="store_true",
        default=False,
        help="If an experiment directory already exists, archive it with a timestamp and rerun fresh",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        default=False,
        help="Validate imports, config, output isolation, checkpoint validator, and metric parser without training",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose OpenTSLM logging",
    )
    return parser


def resolve_config(args: argparse.Namespace) -> Dict[str, Any]:
    env_path = Path(args.env_file).expanduser()
    if not env_path.is_absolute():
        cand = Path.cwd() / env_path
        env_path = cand if cand.is_file() else (REPO_ROOT / env_path)
    loaded_env = load_dotenv_file(env_path)

    llm_id = args.llm_id or os.environ.get("LLM_ID") or "meta-llama/Llama-3.2-1B"
    har_ckpt = (
        args.har_ckpt
        or os.environ.get("HAR_CKPT")
        or EXPERIMENT_SPECS["sleep_from_har"]["default_ckpt"]
    )
    m4_ckpt = (
        args.m4_ckpt
        or os.environ.get("M4_CKPT")
        or EXPERIMENT_SPECS["sleep_from_m4"]["default_ckpt"]
    )
    sleep_csv = (
        args.sleep_csv if args.sleep_csv is not None else os.environ.get("SLEEP_COT_CSV")
    )
    results_root_raw = args.results_root or os.environ.get("RESULTS_ROOT") or "results"
    results_root = Path(results_root_raw).expanduser()
    if not results_root.is_absolute():
        results_root = (REPO_ROOT / results_root).resolve()

    seed = (
        args.seed
        if args.seed is not None
        else int(os.environ.get("SEED", "42"))
    )

    return {
        "env_file": str(env_path),
        "env_loaded_keys": sorted(loaded_env.keys()),
        "experiments": list(args.experiments),
        "llm_id": llm_id,
        "ckpt_specs": {
            "sleep_from_har": har_ckpt,
            "sleep_from_m4": m4_ckpt,
            "sleep_from_har_no_lora": har_ckpt,
            "sleep_from_scratch": None,
        },
        "sleep_csv": sleep_csv,
        "results_root": results_root,
        "batch_size": args.batch_size,
        "device": args.device,
        "gpu": args.gpu if args.gpu is not None else os.environ.get("GPU_ID"),
        "seed": seed,
        "gradient_checkpointing": args.gradient_checkpointing,
        "eval_only": args.eval_only,
        "force_rerun": args.force_rerun,
        "hf_cache_dir": os.environ.get("HF_HOME") or None,
        "verbose": args.verbose,
    }


def run_dry_run(cfg: Dict[str, Any]) -> None:
    """
    Local & pre-flight verification without downloading multi-GB LLMs or starting training:
      1. Imports core OpenTSLM modules (`CurriculumTrainer`, `OpenTSLMSP`, `SleepEDFCoTQADataset`,
         `TransformerCNNEncoder`, `MLPProjector`, `model_config`) and `ControlledSleepTrainer`.
      2. Verifies isolated output directory layout (`sleep_from_har` != `sleep_from_m4`).
      3. Exercises strict checkpoint validator (both valid pass & mismatch fail-fast) on CPU,
         plus validates real local `.pt` checkpoints if already present on disk.
      4. Exercises official `parse_sleep_cot_data.py` Accuracy & Macro-F1 computation.
    """
    import torch
    from opentslm.model.encoder.TransformerCNNEncoder import TransformerCNNEncoder
    from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP  # noqa: F401
    from opentslm.model.projector.MLPProjector import MLPProjector
    from opentslm.model_config import (
        BATCH_SIZE,
        EARLY_STOP_PAT,
        ENCODER_OUTPUT_DIM,
        GRAD_CLIP_NORM,
        LR_ENCODER,
        LR_PROJECTOR,
        PATCH_SIZE,
        WARMUP_FRAC,
        WEIGHT_DECAY,
    )
    from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import (
        SleepEDFCoTQADataset,
    )
    from experiment.har_vs_m4.trainer import (
        STAGE_NAME,
        ControlledSleepTrainer,  # noqa: F401
        _looks_like_local_path,
        configure_sleep_dataset_path,
        load_sleep_eval_parser,
        resolve_checkpoint_path,
        seed_everything,
        validate_module_state_dict,
    )

    print("=" * 72)
    print("🧪 DRY RUN: OpenTSLM-SP HAR vs M4 -> Sleep-CoT Pre-flight Check")
    print("=" * 72)
    seed_everything(cfg["seed"])
    resolved_csv = configure_sleep_dataset_path(cfg["sleep_csv"])

    print(f"• Repo root          : {REPO_ROOT}")
    print(f"• Env file           : {cfg['env_file']} (loaded keys: {cfg['env_loaded_keys']})")
    print(f"• Base LLM           : {cfg['llm_id']}")
    print(f"• Seed               : {cfg['seed']} (reset independently per experiment)")
    print(
        f"• CUDA available     : {torch.cuda.is_available()}"
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "")
    )
    print(
        f"• Sleep-CoT CSV path : {resolved_csv} "
        f"({'EXISTS' if resolved_csv.is_file() else 'will auto-download on training machine'})"
    )
    print(
        f"• Native hyperparams : epochs=60, early_stop={EARLY_STOP_PAT}, "
        f"batch_size={cfg['batch_size'] or BATCH_SIZE}, patch_size={PATCH_SIZE}, "
        f"lr_enc={LR_ENCODER:.1e}, lr_proj={LR_PROJECTOR:.1e}, "
        f"wd={WEIGHT_DECAY}, clip={GRAD_CLIP_NORM}, warmup={WARMUP_FRAC}"
    )
    print(f"• Sleep labels       : {SleepEDFCoTQADataset.get_labels()}")

    # 1) Verify output isolation
    exp_dirs = {}
    for exp_name in cfg["experiments"]:
        exp_dir = (cfg["results_root"] / exp_name).resolve()
        exp_dirs[exp_name] = exp_dir
        ckpt_spec = cfg["ckpt_specs"][exp_name]
        spec_meta = EXPERIMENT_SPECS[exp_name]
        print(f"\n[{exp_name}]")
        print(
            f"  - Init checkpoint  : {ckpt_spec or '<None: From Scratch>'} "
            f"(expect_lora={spec_meta['expect_lora']}, load_lora={spec_meta['load_lora']}, "
            f"from_scratch={spec_meta['from_scratch']})"
        )
        print(f"  - Isolated dir     : {exp_dir / STAGE_NAME}")

        if spec_meta["from_scratch"] or ckpt_spec is None:
            print("  - Scratch check    : Random Encoder + Projector + Fresh LoRA (no ckpt needed)")
        elif _looks_like_local_path(ckpt_spec):
            # If user explicitly supplied a local path, check existence or report clearly
            if Path(ckpt_spec).expanduser().exists() or (REPO_ROOT / ckpt_spec).exists():
                p = resolve_checkpoint_path(ckpt_spec, allow_download=False)
                print(f"  - Local ckpt check : FOUND ({p})")
            else:
                print(f"  - Local ckpt check : NOT YET PRESENT locally ({ckpt_spec})")
        else:
            print("  - HF repo ID check : Valid HuggingFace repo ID (will resolve via hf_hub_download)")

    if len(set(exp_dirs.values())) != len(exp_dirs):
        raise RuntimeError("Output directories collide across experiments!")

    # 2) Self-test strict checkpoint validator on CPU (Llama-3.2-1B hidden_size=2048)
    encoder = TransformerCNNEncoder()
    projector = MLPProjector(ENCODER_OUTPUT_DIM, 2048, device="cpu")
    validate_module_state_dict(
        encoder, encoder.state_dict(), "encoder_state", "dry_run_self_test"
    )
    validate_module_state_dict(
        projector, projector.state_dict(), "projector_state", "dry_run_self_test"
    )

    bad_proj_state = {k: v.clone() for k, v in projector.state_dict().items()}
    bad_proj_state.pop(next(iter(bad_proj_state.keys())))
    mismatch_caught = False
    try:
        validate_module_state_dict(
            projector, bad_proj_state, "projector_state", "dry_run_mismatch_test"
        )
    except RuntimeError:
        mismatch_caught = True
    if not mismatch_caught:
        raise RuntimeError("Strict checkpoint validator failed to catch missing key!")
    print("\n✅ Strict checkpoint validator self-test passed (match OK & mismatch rejected).")

    # 3) Self-test official Sleep-CoT parser (`Accuracy` & `Macro-F1`)
    parser_mod = load_sleep_eval_parser()
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_pred = Path(tmp_dir) / "mock_predictions.jsonl"
        tmp_clean = Path(tmp_dir) / "mock_predictions.clean.jsonl"
        mock_rows = [
            {"generated": "EEG shows alpha waves. Answer: Wake", "gold": "Rationale... Answer: Wake"},
            {"generated": "Spindles and K-complexes. Answer: Non-REM stage 2", "gold": "Rationale... Answer: Non-REM stage 2"},
            {"generated": "Slow delta waves. Answer: Non-REM stage 1", "gold": "Rationale... Answer: Non-REM stage 3"},
        ]
        with open(tmp_pred, "w", encoding="utf-8") as f:
            for row in mock_rows:
                f.write(json.dumps(row) + "\n")
        extracted = parser_mod.parse_sleep_cot_jsonl(str(tmp_pred), str(tmp_clean))
        acc_stats = parser_mod.calculate_accuracy_stats(extracted)
        f1_stats = parser_mod.calculate_f1_stats(extracted)
        assert abs(acc_stats["accuracy_percentage"] - (200.0 / 3.0)) < 1e-4
        assert "macro_f1" in f1_stats
    print("✅ Official Sleep-CoT parser self-test passed (Accuracy & Macro-F1 verified).")
    print("\n🎉 DRY RUN PASSED. Ready to push and execute on the RTX 3090 machine!")


def archive_if_force_rerun(exp_dir: Path) -> None:
    if not exp_dir.exists():
        return
    has_artifacts = any(exp_dir.rglob("*"))
    if not has_artifacts:
        return
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = exp_dir.parent / f"{exp_dir.name}_backup_{ts}"
    print(f"📦 [--force_rerun] Archiving existing '{exp_dir}' -> '{backup_dir}'")
    shutil.move(str(exp_dir), str(backup_dir))


def print_comparison_summary(
    summary_rows: List[Dict[str, Any]], summary_path: Path
) -> None:
    print("\n" + "=" * 84)
    print("📊 FINAL SLEEP-COT ABLATION & COMPARISON SUMMARY (OpenTSLM-SP / Llama-3.2-1B)")
    print("=" * 84)
    header = f"{'Experiment':<24} | {'Accuracy':<20} | {'Macro-F1':<12} | {'Best Epoch':<10}"
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        acc_str = f"{row['accuracy']:.4f} ({row['accuracy_percentage']:.2f}%)"
        f1_str = f"{row['macro_f1']:.4f}"
        ep_str = str(row.get("best_epoch", "?"))
        print(f"{row['experiment']:<24} | {acc_str:<20} | {f1_str:<12} | {ep_str:<10}")
    print("=" * 84)
    print(f"📁 Summary JSON saved to: {summary_path}")


def collect_all_completed_summaries(
    results_root: Path, stage_name: str
) -> List[Dict[str, Any]]:
    """Load metrics for all completed experiments under `results_root` for unified comparison."""
    display_order = [
        "sleep_from_scratch",
        "sleep_from_m4",
        "sleep_from_har_no_lora",
        "sleep_from_har",
    ]
    rows: List[Dict[str, Any]] = []
    for exp_name in display_order:
        metrics_file = results_root / exp_name / stage_name / "results" / "metrics.json"
        if not metrics_file.is_file():
            continue
        try:
            with open(metrics_file, "r", encoding="utf-8") as f:
                m = json.load(f)
            if "accuracy" in m and "macro_f1" in m:
                rows.append(
                    {
                        "experiment": exp_name,
                        "best_epoch": m.get("epoch", "?"),
                        "accuracy": m["accuracy"],
                        "accuracy_percentage": m["accuracy_percentage"],
                        "macro_f1": m["macro_f1"],
                        "average_f1": m.get("average_f1"),
                        "total_samples": m.get("total_samples"),
                        "results_dir": str(results_root / exp_name / stage_name),
                    }
                )
        except Exception:
            continue
    return rows


def select_and_verify_cuda_device(requested_device: Optional[str]) -> Optional[str]:
    """
    Inspect free VRAM across all visible GPUs (`torch.cuda.mem_get_info`) and
    automatically pick the GPU with the most free VRAM if `requested_device` is
    None or 'cuda'. Prevents landing on a busy GPU and triggering Windows WDDM
    Shared System Memory 40x slowdown.
    """
    import torch

    if not torch.cuda.is_available():
        return requested_device
    if requested_device is not None and not requested_device.startswith("cuda"):
        return requested_device

    num_gpus = torch.cuda.device_count()
    print(
        f"🖥️  Visible CUDA GPUs ({num_gpus}, CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER')}, "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<all>')}):"
    )
    gpu_stats = []
    for idx in range(num_gpus):
        free_b, total_b = torch.cuda.mem_get_info(idx)
        free_gb = free_b / (1024**3)
        total_gb = total_b / (1024**3)
        name = torch.cuda.get_device_name(idx)
        gpu_stats.append((idx, free_gb, total_gb, name))
        print(f"   cuda:{idx} -> {name} | Free: {free_gb:5.2f} GB / {total_gb:5.2f} GB")

    if requested_device and ":" in requested_device:
        chosen_idx = int(requested_device.split(":", 1)[1])
    else:
        chosen_idx = max(gpu_stats, key=lambda x: x[1])[0]

    torch.cuda.set_device(chosen_idx)
    chosen_free_gb = next(g[1] for g in gpu_stats if g[0] == chosen_idx)
    chosen_device = f"cuda:{chosen_idx}"
    print(f"✅ Using {chosen_device} ({chosen_free_gb:.2f} GB free VRAM)")
    if chosen_free_gb < 14.0:
        print(
            f"⚠️  WARNING: {chosen_device} only has {chosen_free_gb:.2f} GB free VRAM! "
            f"On Windows WDDM, VRAM contention spills into system RAM and causes severe slowdown."
        )
    return chosen_device


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = resolve_config(args)

    # Apply --gpu BEFORE importing torch so PyTorch only sees the chosen physical GPU
    if cfg["gpu"] is not None and str(cfg["gpu"]).strip() != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["gpu"]).strip()

    if args.dry_run:
        run_dry_run(cfg)
        return

    import torch
    from opentslm.logger import set_global_verbose
    from experiment.har_vs_m4.trainer import (
        STAGE_NAME,
        ControlledSleepTrainer,
        compute_and_persist_sleep_metrics,
        configure_sleep_dataset_path,
        resolve_checkpoint_path,
        seed_everything,
    )

    cfg["device"] = select_and_verify_cuda_device(cfg["device"])

    set_global_verbose(cfg["verbose"])
    resolved_csv = configure_sleep_dataset_path(cfg["sleep_csv"])
    print(f"📊 Using Sleep-CoT dataset path: {resolved_csv}")

    cfg["results_root"].mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, Any]] = []

    for exp_name in cfg["experiments"]:
        spec = EXPERIMENT_SPECS[exp_name]
        exp_dir = cfg["results_root"] / exp_name
        ckpt_spec = cfg["ckpt_specs"][exp_name]

        print("\n" + "#" * 78)
        print(f"🚀 Running {exp_name}: {spec['description']}")
        print(f"   Seed            : {cfg['seed']}")
        print(f"   Init checkpoint : {ckpt_spec or '<None: From Scratch>'}")
        print(f"   Load LoRA state : {spec['load_lora']}")
        print(f"   Output dir      : {exp_dir}")
        print("#" * 78)

        if cfg["force_rerun"] and not cfg["eval_only"]:
            archive_if_force_rerun(exp_dir)

        init_ckpt_path: Optional[Path] = None
        existing_stage4_ckpt = exp_dir / STAGE_NAME / "checkpoints" / "best_model.pt"
        if (not spec["from_scratch"]) and not (
            cfg["eval_only"] and existing_stage4_ckpt.is_file()
        ):
            init_ckpt_path = resolve_checkpoint_path(
                ckpt_spec,
                cache_dir=cfg["hf_cache_dir"],
                allow_download=True,
            )

        seed_everything(cfg["seed"])
        trainer = ControlledSleepTrainer(
            exp_name=exp_name,
            exp_results_dir=exp_dir,
            init_ckpt_path=init_ckpt_path,
            expect_lora=spec["expect_lora"],
            load_lora=spec["load_lora"],
            from_scratch=spec["from_scratch"],
            seed=cfg["seed"],
            llm_id=cfg["llm_id"],
            device=cfg["device"],
            gradient_checkpointing=cfg["gradient_checkpointing"],
            eval_only=cfg["eval_only"],
        )

        try:
            trainer.run_curriculum(
                stages=[STAGE_NAME],
                batch_size=cfg["batch_size"],
                eval_only=cfg["eval_only"],
            )
            if (not torch.distributed.is_initialized()) or trainer.rank == 0:
                metrics = compute_and_persist_sleep_metrics(exp_dir)
                summary_rows.append(
                    {
                        "experiment": exp_name,
                        "init_checkpoint": ckpt_spec,
                        "resolved_init_checkpoint": str(init_ckpt_path) if init_ckpt_path else None,
                        "seed": cfg["seed"],
                        "best_epoch": metrics.get("epoch", "?"),
                        "accuracy": metrics["accuracy"],
                        "accuracy_percentage": metrics["accuracy_percentage"],
                        "macro_f1": metrics["macro_f1"],
                        "average_f1": metrics["average_f1"],
                        "total_samples": metrics["total_samples"],
                        "results_dir": str(exp_dir / STAGE_NAME),
                        "best_model_path": str(
                            exp_dir / STAGE_NAME / "checkpoints" / "best_model.pt"
                        ),
                        "predictions_path": str(
                            exp_dir / STAGE_NAME / "results" / "test_predictions.jsonl"
                        ),
                    }
                )
        finally:
            # Release GPU VRAM cleanly before starting the next experiment
            del trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if summary_rows:
        all_completed_rows = collect_all_completed_summaries(
            cfg["results_root"], STAGE_NAME
        )
        table_rows = all_completed_rows if all_completed_rows else summary_rows
        summary_filename = (
            "har_vs_m4_summary.json"
            if set(cfg["experiments"]) == {"sleep_from_har", "sleep_from_m4"}
            and len(table_rows) == 2
            else "sleep_ablation_summary.json"
        )
        summary_path = cfg["results_root"] / summary_filename
        payload = {
            "llm_id": cfg["llm_id"],
            "model_type": "OpenTSLMSP",
            "stage": STAGE_NAME,
            "seed": cfg["seed"],
            "batch_size": cfg["batch_size"],
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "current_run_experiments": summary_rows,
            "all_completed_experiments": table_rows,
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print_comparison_summary(table_rows, summary_path)


if __name__ == "__main__":
    main()
