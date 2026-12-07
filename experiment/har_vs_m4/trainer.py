"""
Controlled Sleep-CoT trainer reusing OpenTSLM's native CurriculumTrainer & parser.

Key guarantees (zero modifications to original OpenTSLM source files):
1. Isolated output directories (`results/sleep_from_har` vs `results/sleep_from_m4`).
2. Strict initial checkpoint verification (keys + tensor shapes for encoder, projector,
   and stage-appropriate LoRA adapters), failing fast on any mismatch.
3. Fixes standalone Stage-4 LoRA load order by enabling LoRA prior to checkpoint loading,
   and re-seeds RNG identically right before optimizer & DataLoader construction.
4. Computes Sleep-CoT Accuracy & Macro-F1 by calling the official
   `evaluation/opentslm/sleep/parse_sleep_cot_data.py` module.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.distributed as dist

# Ensure repository root and `src/` are importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from curriculum_learning import CurriculumTrainer  # noqa: E402


STAGE_NAME = "stage4_sleep_cot"


def seed_everything(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch RNG states for reproducible controlled runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def configure_sleep_dataset_path(sleep_csv: Optional[str] = None) -> Path:
    """
    Optionally redirect `sleepedf_cot_loader.COT_CSV` without modifying OpenTSLM source.
    Also auto-detects `<repo_root>/data/sleep/sleep_cot.csv` if already placed there.
    """
    import opentslm.time_series_datasets.sleep.sleepedf_cot_loader as sleep_loader

    if sleep_csv and sleep_csv.strip():
        csv_path = Path(sleep_csv.strip()).expanduser()
        if not csv_path.is_absolute():
            csv_path = (REPO_ROOT / csv_path).resolve()
        sleep_loader.COT_CSV = str(csv_path)
        sleep_loader.SLEEP_DATA_DIR = str(csv_path.parent)
        return csv_path

    default_csv = Path(sleep_loader.COT_CSV).resolve()
    alt_repo_csv = (REPO_ROOT / "data" / "sleep" / "sleep_cot.csv").resolve()
    if not default_csv.exists() and alt_repo_csv.exists():
        sleep_loader.COT_CSV = str(alt_repo_csv)
        sleep_loader.SLEEP_DATA_DIR = str(alt_repo_csv.parent)
        return alt_repo_csv

    return default_csv


def _looks_like_local_path(spec: str) -> bool:
    lowered = spec.lower()
    return (
        lowered.endswith((".pt", ".pth", ".ckpt", ".bin", ".safetensors"))
        or spec.startswith((".", "/", "\\", "~"))
        or "\\" in spec
        or (len(spec) >= 2 and spec[1] == ":")
    )


def resolve_checkpoint_path(
    ckpt_spec: str,
    cache_dir: Optional[str] = None,
    allow_download: bool = True,
    *,
    revision: Optional[str] = None,
) -> Path:
    """
    Resolve an initial checkpoint specification to a local `.pt` file path.
    Supports:
      - Local file path (relative to CWD or REPO_ROOT, or absolute)
      - Local directory containing `model_checkpoint.pt` or `best_model.pt`
      - HuggingFace Hub repo ID (downloads `model_checkpoint.pt` via `hf_hub_download`)
    """
    if not ckpt_spec or not ckpt_spec.strip():
        raise ValueError("Checkpoint specification cannot be empty.")
    spec = ckpt_spec.strip()

    candidates = [Path(spec).expanduser()]
    if not candidates[0].is_absolute():
        candidates.append((REPO_ROOT / spec).resolve())

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
        if cand.is_dir():
            for fname in ("model_checkpoint.pt", "best_model.pt"):
                f = cand / fname
                if f.is_file():
                    return f.resolve()
            raise FileNotFoundError(
                f"Checkpoint directory '{cand}' exists, but neither "
                f"'model_checkpoint.pt' nor 'best_model.pt' was found inside it."
            )

    if _looks_like_local_path(spec):
        raise FileNotFoundError(
            f"Local checkpoint file not found: '{spec}' "
            f"(checked {[str(c) for c in candidates]})."
        )

    if not allow_download:
        raise FileNotFoundError(
            f"Checkpoint '{spec}' is a HuggingFace repo ID and network download "
            f"is disabled in this mode."
        )

    from huggingface_hub import hf_hub_download

    print(f"📥 Resolving checkpoint from HuggingFace Hub: {spec} (model_checkpoint.pt)")
    downloaded = hf_hub_download(
        repo_id=spec,
        filename="model_checkpoint.pt",
        cache_dir=cache_dir,
        local_files_only=False,
        revision=revision,
    )
    return Path(downloaded).resolve()


def _strip_ddp_prefix_if_needed(
    state_dict: Dict[str, torch.Tensor],
    expected_keys: set[str],
) -> Dict[str, torch.Tensor]:
    if (
        state_dict
        and all(k.startswith("module.") for k in state_dict.keys())
        and not any(k.startswith("module.") for k in expected_keys)
    ):
        return {k[len("module.") :]: v for k, v in state_dict.items()}
    return state_dict


def validate_module_state_dict(
    module: torch.nn.Module,
    ckpt_state: Any,
    module_name: str,
    exp_name: str,
) -> int:
    """Strictly verify 100% key and tensor shape match, then load with strict=True."""
    if not isinstance(ckpt_state, dict) or len(ckpt_state) == 0:
        raise RuntimeError(
            f"[{exp_name}] Checkpoint missing or empty '{module_name}' dictionary."
        )

    expected_state = module.state_dict()
    expected_keys = set(expected_state.keys())
    ckpt_state = _strip_ddp_prefix_if_needed(ckpt_state, expected_keys)
    ckpt_keys = set(ckpt_state.keys())

    missing_keys = sorted(expected_keys - ckpt_keys)
    unexpected_keys = sorted(ckpt_keys - expected_keys)
    shape_mismatches = []
    for k in sorted(expected_keys & ckpt_keys):
        ckpt_shape = tuple(ckpt_state[k].shape)
        exp_shape = tuple(expected_state[k].shape)
        if ckpt_shape != exp_shape:
            shape_mismatches.append(f"{k}: ckpt={ckpt_shape} vs model={exp_shape}")

    matched = len(expected_keys & ckpt_keys) - len(shape_mismatches)
    print(
        f"🔎 [{exp_name}] {module_name}: matched {matched}/{len(expected_state)} tensors "
        f"(missing={len(missing_keys)}, unexpected={len(unexpected_keys)}, "
        f"shape_mismatch={len(shape_mismatches)})"
    )

    if missing_keys or unexpected_keys or shape_mismatches:
        details = []
        if missing_keys:
            details.append(f"missing={missing_keys[:5]}")
        if unexpected_keys:
            details.append(f"unexpected={unexpected_keys[:5]}")
        if shape_mismatches:
            details.append(f"shape_mismatch={shape_mismatches[:5]}")
        raise RuntimeError(
            f"[{exp_name}] Strict checkpoint validation FAILED for '{module_name}': "
            + "; ".join(details)
        )

    module.load_state_dict(ckpt_state, strict=True)
    return len(expected_state)


def validate_and_load_sp_checkpoint(
    model: Any,
    ckpt_path: Path,
    exp_name: str,
    expect_lora: Optional[bool] = None,
    load_lora: bool = True,
) -> Dict[str, Any]:
    """
    Strictly validate and load an OpenTSLMSP checkpoint (`encoder_state`,
    `projector_state`, and stage-appropriate `lora_state`).
    If `load_lora=False` (for the `sleep_from_har_no_lora` ablation), still verifies
    that the checkpoint matches `expect_lora`, then intentionally keeps freshly
    initialized Stage-4 LoRA weights while loading `encoder_state` + `projector_state`.
    Raises RuntimeError immediately on any key/shape/LoRA-mode mismatch.
    """
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"[{exp_name}] Checkpoint file not found: {ckpt_path}")

    print(f"📂 [{exp_name}] Loading initial checkpoint: {ckpt_path}")
    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            f"[{exp_name}] Expected checkpoint dict, got {type(checkpoint).__name__}."
        )

    print(f"   Checkpoint top-level keys: {sorted(checkpoint.keys())}")
    if "model_state" in checkpoint and "encoder_state" not in checkpoint:
        raise RuntimeError(
            f"[{exp_name}] Checkpoint appears to be an OpenTSLMFlamingo checkpoint "
            f"('model_state' found, 'encoder_state' missing). Expected OpenTSLMSP."
        )

    enc_loaded = validate_module_state_dict(
        model.encoder, checkpoint.get("encoder_state"), "encoder_state", exp_name
    )
    proj_loaded = validate_module_state_dict(
        model.projector, checkpoint.get("projector_state"), "projector_state", exp_name
    )

    ckpt_lora_state = checkpoint.get("lora_state")
    ckpt_has_lora = bool(checkpoint.get("lora_enabled", False)) or (
        isinstance(ckpt_lora_state, dict) and len(ckpt_lora_state) > 0
    )

    if expect_lora is True and not ckpt_has_lora:
        raise RuntimeError(
            f"[{exp_name}] Expected official HAR checkpoint WITH LoRA adapters "
            f"(lora_enabled=True), but no LoRA state found in {ckpt_path}."
        )
    if expect_lora is False and ckpt_has_lora:
        raise RuntimeError(
            f"[{exp_name}] Expected official Stage-2 M4 checkpoint WITHOUT LoRA "
            f"(lora_enabled=False), but LoRA state was found in {ckpt_path}."
        )

    expected_lora_params = {
        name: param
        for name, param in model.llm.named_parameters()
        if param.requires_grad and "lora_" in name
    }

    lora_loaded = 0
    if ckpt_has_lora:
        if not getattr(model, "lora_enabled", False):
            raise RuntimeError(
                f"[{exp_name}] Model LoRA must be enabled before loading LoRA checkpoint."
            )
        if not isinstance(ckpt_lora_state, dict) or len(ckpt_lora_state) == 0:
            raise RuntimeError(
                f"[{exp_name}] Checkpoint has lora_enabled=True but empty 'lora_state'."
            )

        exp_lora_keys = set(expected_lora_params.keys())
        ckpt_lora_keys = set(ckpt_lora_state.keys())
        missing_lora = sorted(exp_lora_keys - ckpt_lora_keys)
        unexpected_lora = sorted(ckpt_lora_keys - exp_lora_keys)
        lora_shape_mismatches = []
        for k in sorted(exp_lora_keys & ckpt_lora_keys):
            cs = tuple(ckpt_lora_state[k].shape)
            es = tuple(expected_lora_params[k].shape)
            if cs != es:
                lora_shape_mismatches.append(f"{k}: ckpt={cs} vs model={es}")

        matched_lora = len(exp_lora_keys & ckpt_lora_keys) - len(lora_shape_mismatches)
        print(
            f"🔎 [{exp_name}] lora_state: matched {matched_lora}/{len(exp_lora_keys)} tensors "
            f"(missing={len(missing_lora)}, unexpected={len(unexpected_lora)}, "
            f"shape_mismatch={len(lora_shape_mismatches)})"
        )
        if missing_lora or unexpected_lora or lora_shape_mismatches:
            details = []
            if missing_lora:
                details.append(f"missing={missing_lora[:5]}")
            if unexpected_lora:
                details.append(f"unexpected={unexpected_lora[:5]}")
            if lora_shape_mismatches:
                details.append(f"shape_mismatch={lora_shape_mismatches[:5]}")
            raise RuntimeError(
                f"[{exp_name}] Strict checkpoint validation FAILED for 'lora_state': "
                + "; ".join(details)
            )

        if load_lora:
            lora_loaded = model.load_lora_state_from_checkpoint(
                checkpoint, allow_missing=False
            )
        else:
            print(
                f"🧪 [{exp_name}] Verified lora_state in checkpoint ({matched_lora} tensors), "
                f"INTENTIONALLY SKIPPED loading it (load_lora=False); keeping freshly "
                f"initialized Stage-4 LoRA adapters ({len(exp_lora_keys)} tensors)."
            )
    else:
        print(
            f"🔎 [{exp_name}] lora_state: checkpoint has lora_enabled=False "
            f"(Stage-2 M4 checkpoint); using freshly initialized Stage-4 LoRA adapters "
            f"({len(expected_lora_params)} tensors)."
        )

    print(
        f"✅ [{exp_name}] Initial checkpoint verified & loaded "
        f"(encoder={enc_loaded}, projector={proj_loaded}, lora={lora_loaded})."
    )
    return {
        "checkpoint": checkpoint,
        "encoder_tensors": enc_loaded,
        "projector_tensors": proj_loaded,
        "lora_tensors": lora_loaded,
    }


def load_sleep_eval_parser():
    """Dynamically import official `evaluation/opentslm/sleep/parse_sleep_cot_data.py`."""
    parser_path = (
        REPO_ROOT / "evaluation" / "opentslm" / "sleep" / "parse_sleep_cot_data.py"
    )
    if not parser_path.is_file():
        raise FileNotFoundError(
            f"Official Sleep-CoT parser not found at expected path: {parser_path}"
        )
    spec = importlib.util.spec_from_file_location(
        "opentslm_parse_sleep_cot_data", str(parser_path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {parser_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compute_and_persist_sleep_metrics(exp_results_dir: Path) -> Dict[str, Any]:
    """
    Compute Sleep-CoT Accuracy and Macro-F1 using the official parser on
    `<exp_results_dir>/stage4_sleep_cot/results/test_predictions.jsonl`,
    save `test_predictions.clean.jsonl`, and update `metrics.json` & `curriculum_results.json`.
    """
    stage_results_dir = exp_results_dir / STAGE_NAME / "results"
    pred_file = stage_results_dir / "test_predictions.jsonl"
    clean_file = stage_results_dir / "test_predictions.clean.jsonl"
    metrics_file = stage_results_dir / "metrics.json"

    if not pred_file.is_file():
        raise FileNotFoundError(
            f"Predictions file not found for Sleep-CoT metric calculation: {pred_file}"
        )

    parser_mod = load_sleep_eval_parser()
    extracted = parser_mod.parse_sleep_cot_jsonl(str(pred_file), str(clean_file))
    if not extracted:
        raise RuntimeError(
            f"Official Sleep-CoT parser extracted 0 valid predictions from {pred_file}"
        )

    acc_stats = parser_mod.calculate_accuracy_stats(extracted)
    f1_stats = parser_mod.calculate_f1_stats(extracted)

    total_samples = int(acc_stats.get("total_samples", 0))
    correct_preds = int(acc_stats.get("correct_predictions", 0))
    acc_pct = float(acc_stats.get("accuracy_percentage", 0.0))
    acc_ratio = (correct_preds / total_samples) if total_samples > 0 else 0.0
    macro_f1 = float(f1_stats.get("macro_f1", 0.0))
    avg_f1 = float(f1_stats.get("average_f1", 0.0))

    metrics: Dict[str, Any] = {}
    if metrics_file.is_file():
        try:
            with open(metrics_file, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = {}

    metrics.update(
        {
            "accuracy": acc_ratio,
            "accuracy_percentage": acc_pct,
            "macro_f1": macro_f1,
            "average_f1": avg_f1,
            "total_samples": total_samples,
            "correct_predictions": correct_preds,
            "total_classes": int(f1_stats.get("total_classes", 0)),
            "class_f1_scores": f1_stats.get("class_f1_scores", {}),
        }
    )

    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    curriculum_file = exp_results_dir / "curriculum_results.json"
    curriculum_data: Dict[str, Any] = {}
    if curriculum_file.is_file():
        try:
            with open(curriculum_file, "r", encoding="utf-8") as f:
                curriculum_data = json.load(f)
        except Exception:
            curriculum_data = {}
    curriculum_data[STAGE_NAME] = metrics
    with open(curriculum_file, "w", encoding="utf-8") as f:
        json.dump(curriculum_data, f, indent=2, ensure_ascii=False)

    return metrics


class ControlledSleepTrainer(CurriculumTrainer):
    """
    Thin subclass of `CurriculumTrainer` that isolates `self.results_dir` and
    strictly loads an explicit initial checkpoint (`HAR` or `M4`) for `stage4_sleep_cot`.
    """

    def __init__(
        self,
        exp_name: str,
        exp_results_dir: Path,
        init_ckpt_path: Optional[Path],
        expect_lora: Optional[bool],
        load_lora: bool = True,
        from_scratch: bool = False,
        seed: int = 42,
        llm_id: str = "meta-llama/Llama-3.2-1B",
        device: Optional[str] = None,
        gradient_checkpointing: bool = False,
        eval_only: bool = False,
        sleep_stats_unit: str = "v",
    ):
        self.exp_name = exp_name
        self._custom_results_dir = str(exp_results_dir)
        self.init_ckpt_path = init_ckpt_path
        self.expect_lora = expect_lora
        self.load_lora = load_lora
        self.from_scratch = from_scratch
        self.seed = seed
        self._eval_only_mode = eval_only

        seed_everything(self.seed)
        super().__init__(
            model_type="OpenTSLMSP",
            device=device,
            gradient_checkpointing=gradient_checkpointing,
            llm_id=llm_id,
            sleep_stats_unit=sleep_stats_unit,
        )

    def _init_distributed(self):
        if dist.is_initialized():
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
            if torch.cuda.is_available():
                torch.cuda.set_device(self.local_rank)
                self.device = torch.device("cuda", self.local_rank)
            return
        super()._init_distributed()

    def _create_results_dir(self):
        """Isolate outputs strictly under `<RESULTS_ROOT>/<exp_name>/stage4_sleep_cot/`."""
        self.results_dir = self._custom_results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        stage_dir = os.path.join(self.results_dir, STAGE_NAME)
        os.makedirs(os.path.join(stage_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(stage_dir, "results"), exist_ok=True)

    def _load_previous_stage_model(
        self, current_stage: str
    ) -> Optional[Dict[str, Any]]:
        """
        Enable Stage-4 LoRA with fixed seed, strictly verify & load the designated
        initial checkpoint (HAR or M4), and re-seed RNG before DataLoader creation.
        """
        if current_stage != STAGE_NAME:
            raise RuntimeError(
                f"ControlledSleepTrainer only supports '{STAGE_NAME}', got '{current_stage}'."
            )

        # Ensure identical LoRA initialization seed before enabling LoRA
        seed_everything(self.seed)
        self._enable_lora_if_needed(current_stage)
        self._configure_sp_gradient_checkpointing()

        if self._eval_only_mode and self._checkpoint_exists(current_stage):
            seed_everything(self.seed)
            return {
                "stage": f"{self.exp_name} (eval_only using existing stage4 best_model.pt)",
                "metrics": {},
                "epoch": "?",
                "val_loss": "?",
            }

        if self.from_scratch:
            model = self._get_model()
            enc_n = len(model.encoder.state_dict())
            proj_n = len(model.projector.state_dict())
            lora_n = sum(
                1
                for n, p in model.llm.named_parameters()
                if p.requires_grad and "lora_" in n
            )
            print(
                f"🆕 [{self.exp_name}] From-scratch baseline (seed={self.seed}): "
                f"keeping randomly initialized Encoder ({enc_n} tensors), "
                f"Projector ({proj_n} tensors), and Stage-4 LoRA ({lora_n} tensors)."
            )
            seed_everything(self.seed)
            return {
                "stage": f"{self.exp_name} (random initialization, seed={self.seed})",
                "metrics": {},
                "epoch": 0,
                "val_loss": "N/A (scratch)",
            }

        if self.init_ckpt_path is None:
            raise RuntimeError(
                f"[{self.exp_name}] Initial checkpoint path is required for training."
            )

        info = validate_and_load_sp_checkpoint(
            model=self._get_model(),
            ckpt_path=self.init_ckpt_path,
            exp_name=self.exp_name,
            expect_lora=self.expect_lora,
            load_lora=self.load_lora,
        )
        ckpt = info["checkpoint"]

        # Re-seed right after checkpoint loading so DataLoader batch shuffling
        # and training RNG are bit-for-bit identical across sleep_from_har & sleep_from_m4
        seed_everything(self.seed)

        return {
            "stage": f"{self.exp_name} init ({self.init_ckpt_path.name})",
            "metrics": {},
            "epoch": ckpt.get("epoch", "?"),
            "val_loss": ckpt.get("val_loss", "?"),
        }

    def _configure_sp_gradient_checkpointing(self, *, context_fn=None) -> None:
        """
        Original CurriculumTrainer wires `--gradient_checkpointing` only for Flamingo.
        Enable non-reentrant activation checkpointing on OpenTSLMSP's LLM when requested
        so `batch_size=4` fits comfortably inside 24GB RTX 3090 VRAM with identical math.
        """
        if not self.gradient_checkpointing:
            return
        llm = self._get_model().llm
        if hasattr(llm, "config"):
            llm.config.use_cache = False
        options = {"use_reentrant": False}
        if context_fn is not None:
            options["context_fn"] = context_fn
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=options)
        if self.rank == 0:
            print(
                f"🧠 [{self.exp_name}] Enabled LLM gradient checkpointing "
                f"(use_reentrant=False) to prevent 24GB VRAM OOM while keeping batch_size=4."
            )

    def _evaluate_stage(
        self,
        stage: str,
        test_loader,
        stage_name: str,
        metric_func=None,
        epoch: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Re-enable KV cache during autoregressive evaluation for full generation speed."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        llm = self._get_model().llm
        if hasattr(llm, "config"):
            llm.config.use_cache = True
        return super()._evaluate_stage(
            stage, test_loader, stage_name, metric_func, epoch
        )

