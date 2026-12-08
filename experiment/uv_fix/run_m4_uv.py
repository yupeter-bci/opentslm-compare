#!/usr/bin/env python3
"""
Single-variable controlled runner for `sleep_from_m4_uv`:
  - Identical initialization (`OpenTSLM/llama-3.2-1b-m4-sp`, Stage 2 M4 without HAR-LoRA)
  - Identical seed (`42`), batch_size (`4`), learning rates, early stopping (`patience=5`),
    and evaluation decoding (`max_new_tokens=2000`) as `results/sleep_from_m4/`
  - Single controlled change: `--sleep_stats_unit uv` (`mean_uv:.2f uV` and `std_uv:.2f uV`)
  - Isolated output directory: `results/sleep_from_m4_uv/stage4_sleep_cot/`
  - Automatically runs 930-sample CSV export & 1-vs-1 comparison against `results/sleep_from_m4/`
    upon completion.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# Align CUDA GPU indices with `nvidia-smi` physical PCI bus order BEFORE importing torch
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiment.har_vs_m4.run_compare import (  # noqa: E402
    archive_if_force_rerun,
    load_dotenv_file,
    select_and_verify_cuda_device,
)

EXP_NAME = "sleep_from_m4_uv"
BASELINE_EXP_NAME = "sleep_from_m4"
METHOD2_EXP_NAME = "sleep_from_m4_uv_m2_w01_l1"
METHOD2_V2_EXP_NAME = "sleep_from_m4_uv_m2_v2_cb_w02_l025"
METHOD2_V21_EXP_NAME = "sleep_from_m4_uv_m2_v21_cb_w02_l025_asqrt"
METHOD1_EXP_NAME = "sleep_from_m4_uv_m1_m2v21"
METHOD1_V11_EXP_NAME = "sleep_from_m4_uv_m1_v11_m2v21"
DEFAULT_M4_CKPT = "OpenTSLM/llama-3.2-1b-m4-sp"
BASELINE_M4_REVISION = "6962a6472641f82fb8ae075b1dcf55ad7cad1b91"
DEFAULT_LLM = "meta-llama/Llama-3.2-1B"

METHOD1_V10_OPTIONS = {
    "xattn_init_mode": "gate_zero",
    "xattn_init_alpha": 0.0,
    "xattn_lr": None,
    "use_signal_evidence_tokens": False,
    "num_evidence_tokens": 2,
    "evidence_prob_dropout": 0.2,
}
METHOD1_V11_PRESET = {
    **METHOD1_V10_OPTIONS,
    "xattn_init_mode": "wo_zero",
    "xattn_init_alpha": 0.25,
    "xattn_lr": 5e-4,
    "use_signal_evidence_tokens": True,
}


def add_method1_arguments(parser, *, enabled=False):
    parser.add_argument("--use_method1", action="store_true", default=enabled)
    for name in ("spectral_tokens", "aux_head", "deep_xattn"):
        parser.add_argument(f"--m1_use_{name}", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--m1_num_spectral_tokens", type=int, default=4)
    parser.add_argument("--m1_aux_loss_weight", type=float, default=0.3)
    parser.add_argument("--m1_xattn_layers", default="4,8,12,15")
    parser.add_argument("--m1_xattn_dim", type=int, default=256)
    parser.add_argument("--m1_xattn_init_mode", choices=("gate_zero", "wo_zero"))
    parser.add_argument("--m1_xattn_init_alpha", type=float, help="Nonzero initial gate for wo_zero")
    parser.add_argument("--m1_xattn_lr", type=float, help="Optional separate cross-attention learning rate")
    parser.add_argument("--m1_use_signal_evidence_tokens", action=argparse.BooleanOptionalAction)
    parser.add_argument("--m1_num_evidence_tokens", type=int)
    parser.add_argument("--m1_evidence_prob_dropout", type=float)
    parser.set_defaults(**{f"m1_{name}": value for name, value in METHOD1_V10_OPTIONS.items()})


def method1_config(args):
    if not args.use_method1:
        return None
    layers = [int(index) for index in args.m1_xattn_layers.split(",")]
    if (args.m1_num_spectral_tokens < 1 or args.m1_xattn_dim < 4 or args.m1_xattn_dim % 4
            or len(layers) != len(set(layers)) or not all(0 <= index < 16 for index in layers)
            or not math.isfinite(args.m1_aux_loss_weight) or args.m1_aux_loss_weight < 0):
        raise ValueError("Invalid Method 1 count, nonnegative auxiliary weight or 0-indexed Llama layers")
    config = {
        "use_spectral_tokens": args.m1_use_spectral_tokens, "num_spectral_tokens": args.m1_num_spectral_tokens,
        "use_aux_head": args.m1_use_aux_head, "aux_loss_weight": args.m1_aux_loss_weight,
        "use_deep_xattn": args.m1_use_deep_xattn, "xattn_layers": layers, "xattn_dim": args.m1_xattn_dim,
    }
    options = {name: getattr(args, f"m1_{name}") for name in METHOD1_V10_OPTIONS}
    alpha, lr = options["xattn_init_alpha"], options["xattn_lr"]
    if not math.isfinite(alpha) or (options["xattn_init_mode"] == "wo_zero" and alpha == 0):
        raise ValueError("wo_zero requires a finite nonzero --m1_xattn_init_alpha")
    if lr is not None and (not math.isfinite(lr) or lr <= 0):
        raise ValueError("--m1_xattn_lr must be a positive finite learning rate")
    if options["num_evidence_tokens"] < 1 or not 0 <= options["evidence_prob_dropout"] <= 1:
        raise ValueError("Specify at least one evidence token and a probability dropout in [0, 1]")
    if options["use_signal_evidence_tokens"] and not config["use_aux_head"]:
        raise ValueError("Signal-Evidence Tokens require --m1_use_aux_head")
    # Keep legacy manifests and v1.0 checkpoints byte-compatible with their original settings.
    if options != METHOD1_V10_OPTIONS or getattr(args, "exp_name", None) == METHOD1_V11_EXP_NAME:
        config.update(options)
    return config


def method1_experiment(config):
    return METHOD1_V11_EXP_NAME if "xattn_init_mode" in config else METHOD1_EXP_NAME


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Controlled single-variable experiment `sleep_from_m4_uv` "
            "(Stage 2 M4 -> Sleep-CoT with microvolt prompt stats)"
        )
    )
    parser.add_argument(
        "--env_file",
        type=str,
        default=str(Path("experiment") / ".env"),
        help="Optional .env file path (default: experiment/.env; ignored if absent)",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="Output folder name (defaults to the selected UV experiment)",
    )
    parser.add_argument(
        "--sleep_stats_unit",
        type=str,
        choices=["v", "uv"],
        default="uv",
        help="Prompt stats unit for SleepEDFCoTQADataset (default: 'uv' for this fix experiment)",
    )
    parser.add_argument(
        "--llm_id",
        type=str,
        default=None,
        help="Base LLM ID or local cached path (default: env LLM_ID or meta-llama/Llama-3.2-1B)",
    )
    parser.add_argument(
        "--m4_ckpt",
        type=str,
        default=None,
        help=f"Stage 2 M4 SP checkpoint (.pt path or HF repo ID, default: {DEFAULT_M4_CKPT})",
    )
    parser.add_argument(
        "--sleep_csv",
        type=str,
        default=None,
        help="Optional path to sleep_cot.csv",
    )
    parser.add_argument(
        "--results_root",
        type=str,
        default=None,
        help="Root results directory (default: 'results' -> writes to results/sleep_from_m4_uv/)",
    )
    parser.add_argument(
        "--baseline_dir",
        type=str,
        default=None,
        help="Baseline sleep_from_m4 directory for 1-vs-1 post-training report (default: <results_root>/sleep_from_m4)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Training batch size (locked to 4 matching sleep_from_m4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (locked to 42 matching sleep_from_m4)",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="Physical GPU ID matching nvidia-smi (e.g., '0' or '1'); sets CUDA_VISIBLE_DEVICES before torch import",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override ('cuda', 'cuda:0', 'cpu'; default: auto-pick freest GPU)",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable non-reentrant LLM gradient checkpointing matching sleep_from_m4 on 3090 (default: True)",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        default=False,
        help="Skip training and only evaluate existing best_model.pt in results/sleep_from_m4_uv/",
    )
    parser.add_argument(
        "--force_rerun",
        action="store_true",
        default=False,
        help="Archive existing results/sleep_from_m4_uv/ with timestamp before starting fresh",
    )
    parser.add_argument(
        "--skip_post_eval",
        action="store_true",
        default=False,
        help="Skip automatic post-training 930-row CSV export & Markdown comparison report",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        default=False,
        help="Verify config, output directory isolation, M4 checkpoint path, and 'uv' prompt unit without training",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose OpenTSLM logging",
    )
    parser.add_argument("--use_method2_loss", action="store_true", help="Enable audit-weighted segment loss")
    parser.add_argument("--method2_v2", action="store_true", help="Use BOS-free target alignment and v2 defaults")
    parser.add_argument("--class_balance_cot_weight", action=argparse.BooleanOptionalAction, default=None,
                        help="Normalize CoT weights within each training stage (default on in v2)")
    parser.add_argument("--hard_cot_weight", type=float, help="CoT weight before any normalization (v1: 0.1, v2: 0.2)")
    parser.add_argument("--ans_loss_weight", type=float, help="Answer segment weight (v1: 1.0, v2: 0.25)")
    parser.add_argument("--ans_class_weight_mode", choices=("none", "inv_sqrt"), default="none",
                        help="Fit sample-mean-normalized inverse-sqrt answer weights from the training audit")
    parser.add_argument("--loss_norm_mode", choices=("legacy", "none"),
                        help="Cross-segment normalization (v1: legacy, v2: none)")
    parser.add_argument("--early_stop_metric", choices=("total_loss", "ans_loss", "clean_total_loss"))
    parser.add_argument("--eval_batch_size", type=int, default=16, help="Maximum GPU batch size for the v2 evaluation")
    parser.add_argument("--audit_dir", type=Path, default=Path("outputs") / "method2_audit")
    add_method1_arguments(parser)
    return parser


def resolve_m4_uv_config(args: argparse.Namespace) -> Dict[str, Any]:
    env_path = Path(args.env_file).expanduser()
    if not env_path.is_absolute():
        cand = Path.cwd() / env_path
        env_path = cand if cand.is_file() else (REPO_ROOT / env_path)
    load_dotenv_file(env_path)

    llm_id = args.llm_id or os.environ.get("LLM_ID") or DEFAULT_LLM
    m4_ckpt = args.m4_ckpt or os.environ.get("M4_CKPT") or DEFAULT_M4_CKPT
    sleep_csv = (
        args.sleep_csv if args.sleep_csv is not None else os.environ.get("SLEEP_COT_CSV")
    )

    method2 = args.use_method2_loss
    weighted_answers = args.ans_class_weight_mode == "inv_sqrt"
    grounding = method1_config(args)
    if grounding is not None and not (method2 and weighted_answers):
        raise ValueError("Method 1 requires --use_method2_loss --ans_class_weight_mode inv_sqrt")
    v2 = (args.method2_v2 or args.class_balance_cot_weight is not None
          or args.loss_norm_mode == "none" or args.early_stop_metric == "clean_total_loss" or weighted_answers)
    if v2 and not method2:
        raise ValueError("Method 2 v2 options require --use_method2_loss")
    default_exp = METHOD2_V2_EXP_NAME if v2 else METHOD2_EXP_NAME if method2 else EXP_NAME
    if weighted_answers:
        default_exp = method1_experiment(grounding) if grounding is not None else METHOD2_V21_EXP_NAME
    exp_name = args.exp_name or default_exp
    hard_cot_weight = args.hard_cot_weight if args.hard_cot_weight is not None else (0.2 if v2 else 0.1)
    ans_loss_weight = args.ans_loss_weight if args.ans_loss_weight is not None else (0.25 if v2 else 1.0)
    loss_norm_mode = args.loss_norm_mode or ("none" if v2 else "legacy")
    early_stop_metric = args.early_stop_metric or ("clean_total_loss" if v2 else "ans_loss")
    class_balance = args.class_balance_cot_weight if args.class_balance_cot_weight is not None else v2
    results_root_raw = args.results_root or (
        "outputs" if method2 else (os.environ.get("RESULTS_ROOT") or "results")
    )
    results_root = Path(results_root_raw).expanduser()
    if not results_root.is_absolute():
        results_root = (REPO_ROOT / results_root).resolve()

    exp_dir = (results_root / exp_name).resolve()
    v21_dir = REPO_ROOT / "outputs" / METHOD2_V21_EXP_NAME
    m1_dirs = [REPO_ROOT / "outputs" / name for name in (METHOD1_EXP_NAME, METHOD1_V11_EXP_NAME)]
    if grounding is None and any(exp_name == path.name or exp_dir == path.resolve() for path in m1_dirs):
        raise ValueError("The Method 1 output directory requires --use_method1")
    if weighted_answers:
        expected = REPO_ROOT / "outputs" / default_exp if grounding is not None else v21_dir
        if exp_dir != expected or exp_name != expected.name:
            raise ValueError(f"This experiment uses only outputs/{expected.name}")
        if (class_balance, hard_cot_weight, ans_loss_weight, loss_norm_mode, early_stop_metric) != (
            True, 0.2, 0.25, "none", "clean_total_loss"
        ):
            raise ValueError("Method 2 v2.1 requires the original v2 CoT, loss and checkpoint settings")
    elif exp_name == METHOD2_V21_EXP_NAME or exp_dir == v21_dir.resolve():
        raise ValueError("The v2.1 output directory requires --ans_class_weight_mode inv_sqrt")
    base_dir = (
        Path(args.baseline_dir).expanduser().resolve()
        if args.baseline_dir
        else ((REPO_ROOT / "results" / EXP_NAME) if method2 else (results_root / BASELINE_EXP_NAME)).resolve()
    )

    if exp_dir == base_dir:
        raise RuntimeError(
            f"Safety abort: experiment output dir ({exp_dir}) must NOT equal baseline dir ({base_dir})!"
        )

    audit_dir = args.audit_dir.expanduser()
    if not audit_dir.is_absolute():
        audit_dir = REPO_ROOT / audit_dir
    audit_dir = audit_dir.resolve()
    if method2:
        if (args.sleep_stats_unit, args.seed, args.batch_size, args.gradient_checkpointing) != ("uv", 42, 4, True):
            raise ValueError("Method 2 requires the UV baseline settings: uv, seed=42, batch_size=4 and gradient checkpointing")
        if llm_id != DEFAULT_LLM and not Path(llm_id).expanduser().is_dir():
            raise ValueError(f"Use {DEFAULT_LLM} or a directory containing the same local model snapshot")
        if m4_ckpt != DEFAULT_M4_CKPT and not any(
            path.exists() for path in (Path(m4_ckpt).expanduser(), REPO_ROOT / m4_ckpt)
        ):
            raise ValueError(f"Use {DEFAULT_M4_CKPT} or a local copy of the baseline M4 checkpoint")
        if not 0 <= hard_cot_weight <= 1 or not math.isfinite(ans_loss_weight) or ans_loss_weight <= 0:
            raise ValueError("Expected hard_cot_weight in [0, 1] and a finite positive ans_loss_weight")
        if class_balance and hard_cot_weight == 0:
            raise ValueError("Class-balanced CoT weights require a positive hard_cot_weight")
        if "LOCAL_RANK" in os.environ or int(os.environ.get("WORLD_SIZE", "1")) > 1:
            raise ValueError("Use a single Python process for the single-GPU Method 2 experiment")
        if len(Path(exp_name).parts) != 1 or Path(exp_name).name != exp_name:
            raise ValueError("Method 2 exp_name must be a folder name")
        protected_dirs = {base_dir, audit_dir, (REPO_ROOT / "results" / EXP_NAME).resolve(),
                          (REPO_ROOT / "results" / BASELINE_EXP_NAME).resolve()}
        if v2:
            if args.force_rerun or args.eval_batch_size < 1 or exp_name == METHOD2_EXP_NAME:
                raise ValueError("Use a fresh v2 output name, positive --eval_batch_size, and omit --force_rerun")
            protected_dirs.update((REPO_ROOT / root / name).resolve()
                                  for root in ("outputs", "results") for name in (EXP_NAME, METHOD2_EXP_NAME))
        if weighted_answers:
            protected_dirs.update((REPO_ROOT / root / METHOD2_V2_EXP_NAME).resolve()
                                  for root in ("outputs", "results"))
        if grounding is not None:
            protected_dirs.update((REPO_ROOT / root / METHOD2_V21_EXP_NAME).resolve()
                                  for root in ("outputs", "results"))
            protected_dirs.update(path.resolve() for path in m1_dirs if path.name != exp_name)
        if exp_name in {EXP_NAME, BASELINE_EXP_NAME} or any(
            exp_dir == path or exp_dir in path.parents or path in exp_dir.parents for path in protected_dirs
        ):
            raise ValueError("Method 2 output must be separate from baseline and audit directories")

    return {
        "exp_name": exp_name,
        "sleep_stats_unit": args.sleep_stats_unit,
        "llm_id": llm_id,
        "m4_ckpt": m4_ckpt,
        "sleep_csv": sleep_csv,
        "results_root": results_root,
        "exp_dir": exp_dir,
        "base_dir": base_dir,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "gpu": args.gpu if args.gpu is not None else os.environ.get("GPU_ID"),
        "device": args.device,
        "gradient_checkpointing": args.gradient_checkpointing,
        "eval_only": args.eval_only,
        "force_rerun": args.force_rerun,
        "skip_post_eval": args.skip_post_eval,
        "hf_cache_dir": os.environ.get("HF_HOME") or None,
        "verbose": args.verbose,
        "use_method2_loss": method2,
        "m4_revision": BASELINE_M4_REVISION if method2 and m4_ckpt == DEFAULT_M4_CKPT else None,
        "hard_cot_weight": hard_cot_weight,
        "ans_loss_weight": ans_loss_weight,
        "ans_class_weight_mode": args.ans_class_weight_mode,
        "early_stop_metric": early_stop_metric,
        "method2_v2": v2,
        "class_balance_cot_weight": class_balance,
        "loss_norm_mode": loss_norm_mode,
        "eval_batch_size": args.eval_batch_size,
        "audit_dir": audit_dir,
        "method1": grounding,
    }


def run_dry_run(cfg: Dict[str, Any]) -> None:
    from opentslm.model_config import (
        EARLY_STOP_PAT,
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
        _looks_like_local_path,
        configure_sleep_dataset_path,
        resolve_checkpoint_path,
        seed_everything,
    )

    seed_everything(cfg["seed"])
    SleepEDFCoTQADataset.set_stats_unit(cfg["sleep_stats_unit"])
    csv_path = configure_sleep_dataset_path(cfg["sleep_csv"])

    print("=" * 78)
    if cfg["use_method2_loss"]:
        print(f"🧪 DRY RUN: Method 2 `{cfg['exp_name']}`")
    else:
        print("🧪 DRY RUN: Controlled Single-Variable Experiment `sleep_from_m4_uv`")
    print("=" * 78)
    print(f"• Experiment name     : {cfg['exp_name']}")
    print(f"• Active stats unit   : {SleepEDFCoTQADataset.get_stats_unit()} (env={os.environ.get('OPENTSLM_SLEEP_STATS_UNIT')})")
    print(f"• Base LLM            : {cfg['llm_id']}")
    print(f"• Init M4 checkpoint  : {cfg['m4_ckpt']} (expect_lora=False, load_lora=False)")
    print(f"• Seed & Batch size   : seed={cfg['seed']}, batch_size={cfg['batch_size']}, patch_size={PATCH_SIZE}")
    print(f"• Locked hyperparams  : epochs=60, early_stop={EARLY_STOP_PAT}, lr_enc={LR_ENCODER:.1e}, lr_proj={LR_PROJECTOR:.1e}, wd={WEIGHT_DECAY}, clip={GRAD_CLIP_NORM}, warmup={WARMUP_FRAC}")
    print(f"• Grad checkpointing  : {cfg['gradient_checkpointing']}")
    print(f"• Sleep CSV path      : {csv_path} ({'EXISTS' if csv_path.is_file() else 'auto-download on run'})")
    print(f"• Isolated output dir : {cfg['exp_dir'] / STAGE_NAME}")
    print(f"• Baseline compare dir: {cfg['base_dir'] / STAGE_NAME} ({'EXISTS' if (cfg['base_dir'] / STAGE_NAME).exists() else 'optional'})")

    if _looks_like_local_path(cfg["m4_ckpt"]):
        if Path(cfg["m4_ckpt"]).expanduser().exists() or (REPO_ROOT / cfg["m4_ckpt"]).exists():
            resolved = resolve_checkpoint_path(cfg["m4_ckpt"], allow_download=False)
            print(f"• Local M4 ckpt check : FOUND ({resolved})")
        else:
            print(f"• Local M4 ckpt check : Path set for target machine ({cfg['m4_ckpt']})")
    else:
        print("• HF M4 repo ID check : Valid HuggingFace repo ID")

    # Quick synthetic check on SleepEDFCoTQADataset._get_text_time_series_prompt_list
    dummy_ds = SleepEDFCoTQADataset.__new__(SleepEDFCoTQADataset)
    dummy_prompt = dummy_ds._get_text_time_series_prompt_list(
        {"time_series": [25e-6, -25e-6, 15e-6, -15e-6]}
    )[0].get_text()
    print(f"• Sample prompt check : {dummy_prompt}")
    if cfg["sleep_stats_unit"] == "uv" and "uV:" not in dummy_prompt:
        raise RuntimeError(f"Expected 'uV:' in prompt, got: {dummy_prompt}")
    if cfg["use_method2_loss"]:
        print(f"• Method 2           : {cfg['audit_dir']}, hard_cot_weight={cfg['hard_cot_weight']}, "
              f"ans_loss_weight={cfg['ans_loss_weight']}, early_stop_metric={cfg['early_stop_metric']}")
        if cfg["method2_v2"]:
            print(f"• Method 2 v2        : class_balance={cfg['class_balance_cot_weight']}, "
                  f"loss_norm_mode={cfg['loss_norm_mode']}, ans_class_weight_mode={cfg['ans_class_weight_mode']}, "
                  f"eval_batch_size={cfg['eval_batch_size']}")
        if cfg["method1"] is not None:
            print(f"• Method 1           : {cfg['method1']}")
    print(f"\n🎉 DRY RUN PASSED! Ready to run `{cfg['exp_name']}` on the 3090 machine.")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = resolve_m4_uv_config(args)

    if cfg["gpu"] is not None and str(cfg["gpu"]).strip() != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["gpu"]).strip()

    if args.dry_run:
        run_dry_run(cfg)
        return

    import torch
    from opentslm.logger import set_global_verbose
    from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import (
        SleepEDFCoTQADataset,
    )
    from experiment.har_vs_m4.trainer import (
        STAGE_NAME,
        ControlledSleepTrainer,
        compute_and_persist_sleep_metrics,
        configure_sleep_dataset_path,
        resolve_checkpoint_path,
        seed_everything,
    )
    from experiment.uv_fix.evaluate_m4_uv import run_post_evaluation

    SleepEDFCoTQADataset.set_stats_unit(cfg["sleep_stats_unit"])
    cfg["device"] = select_and_verify_cuda_device(cfg["device"])
    set_global_verbose(cfg["verbose"])

    resolved_csv = configure_sleep_dataset_path(cfg["sleep_csv"])
    print(f"📊 Using Sleep-CoT dataset path: {resolved_csv}")
    print(
        f"📏 Active Sleep-CoT prompt stats unit: '{SleepEDFCoTQADataset.get_stats_unit()}'"
    )

    if cfg["use_method2_loss"] and (not torch.cuda.is_available() or not str(cfg["device"]).startswith("cuda")):
        raise RuntimeError("Method 2 requires CUDA for full training/evaluation")
    if cfg["force_rerun"] and not cfg["eval_only"]:
        archive_if_force_rerun(cfg["exp_dir"])

    if cfg["use_method2_loss"]:
        from experiment.uv_fix.method2_trainer import run_method2

        run_method2(cfg, resolved_csv)
        return

    init_ckpt_path: Optional[Path] = None
    existing_stage4_ckpt = cfg["exp_dir"] / STAGE_NAME / "checkpoints" / "best_model.pt"
    if not (cfg["eval_only"] and existing_stage4_ckpt.is_file()):
        init_ckpt_path = resolve_checkpoint_path(
            cfg["m4_ckpt"],
            cache_dir=cfg["hf_cache_dir"],
            allow_download=True,
        )

    seed_everything(cfg["seed"])
    trainer = ControlledSleepTrainer(
        exp_name=cfg["exp_name"],
        exp_results_dir=cfg["exp_dir"],
        init_ckpt_path=init_ckpt_path,
        expect_lora=False,
        load_lora=False,
        from_scratch=False,
        seed=cfg["seed"],
        llm_id=cfg["llm_id"],
        device=cfg["device"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        eval_only=cfg["eval_only"],
        sleep_stats_unit=cfg["sleep_stats_unit"],
    )

    try:
        trainer.run_curriculum(
            stages=[STAGE_NAME],
            batch_size=cfg["batch_size"],
            eval_only=cfg["eval_only"],
        )
        if (not torch.distributed.is_initialized()) or trainer.rank == 0:
            metrics = compute_and_persist_sleep_metrics(cfg["exp_dir"])
            print(
                f"\n✅ [{cfg['exp_name']}] Official Metrics: "
                f"Accuracy={metrics['accuracy_percentage']:.2f}% ({metrics['accuracy']:.4f}), "
                f"Macro-F1={metrics['macro_f1']:.4f}, Best Epoch={metrics.get('epoch', '?')}"
            )
            if not cfg["skip_post_eval"]:
                run_post_evaluation(
                    uv_exp_dir=cfg["exp_dir"],
                    base_exp_dir=cfg["base_dir"],
                    sleep_csv=cfg["sleep_csv"],
                    output_dir=cfg["exp_dir"],
                )
    finally:
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


if __name__ == "__main__":
    main()
