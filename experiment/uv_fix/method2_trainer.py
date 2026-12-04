"""Method 2 training and checkpoint selection on the controlled Stage 4 UV path."""

import csv
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from experiment.har_vs_m4.trainer import (
    STAGE_NAME,
    ControlledSleepTrainer,
    load_sleep_eval_parser,
    resolve_checkpoint_path,
)
from experiment.uv_fix.method2_loss import AuditedSleepSplit, compute_method2_loss
from opentslm.model_config import EARLY_STOP_PAT, GRAD_CLIP_NORM, PATCH_SIZE, WARMUP_FRAC
from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import SleepEDFCoTQADataset

SPLITS = {"train": (7434, 2072), "val": (930, 263)}
SELECTIONS = {"ans_loss": "best_ans_loss", "total_loss": "best_total_loss"}


class Method2SleepTrainer(ControlledSleepTrainer):
    def __init__(self, *, audit_paths, hard_cot_weight, ans_loss_weight, early_stop_metric, **kwargs):
        self.audit_paths = audit_paths
        self.hard_cot_weight = hard_cot_weight
        self.ans_loss_weight = ans_loss_weight
        self.early_stop_metric = early_stop_metric
        super().__init__(**kwargs)

    def _batch_losses(self, batch):
        return compute_method2_loss(
            self._get_model(), batch, self.hard_cot_weight, self.ans_loss_weight
        )

    @torch.no_grad()
    def _validate_method2(self, loader):
        self.model.eval()
        sums = torch.zeros(4, device=self.device)
        for batch in tqdm(loader, desc="Validating Method 2"):
            loss = self._batch_losses(batch)
            clean = torch.tensor(
                [not sample["method2_target"].hard for sample in batch], device=self.device
            )
            sums += torch.stack((
                loss.total.sum(), loss.cot.sum(), (loss.cot * clean).sum(), loss.answer.sum(),
            ))
        total, cot, clean_cot, answer = sums.tolist()
        expected, hard = SPLITS["val"]
        return {
            "val_total_loss": total / expected,
            "val_cot_loss": cot / expected,
            "val_clean_cot_loss": clean_cot / (expected - hard),
            "val_ans_loss": answer / expected,
        }

    def _train_stage(
        self, stage_name, dataset_class, num_epochs, lr_encoder, lr_projector, lr_base,
        metric_func=None, batch_size=None, eval_only=False, sampler=None,
    ):
        """Use the Stage 4 baseline's model, optimizer, loaders and scheduler."""
        if stage_name != STAGE_NAME or eval_only or sampler is not None:
            raise ValueError("Method 2 training requires the standard Stage 4 Sleep-CoT setup")
        model = self._get_model()
        canonicalize = load_sleep_eval_parser()._canonicalize_label
        audited = {
            key: AuditedSleepSplit(
                dataset_class(split, EOS_TOKEN=model.get_eos_token()), self.audit_paths[key],
                model.tokenizer, canonicalize, *SPLITS[key],
            )
            for key, split in (("train", "train"), ("val", "validation"))
        }
        # The baseline reseeds here after M4 weights are loaded and Stage 4 LoRA is enabled.
        self._load_previous_stage_model(stage_name)
        if not model.lora_enabled:
            raise RuntimeError("Method 2 requires fresh Stage 4 LoRA, as in the UV baseline")
        optimizer = self._get_optimizer(batch_size, lr_encoder, lr_projector, lr_base)
        train_loader = self._merge_data_loaders([audited["train"]], True, batch_size, PATCH_SIZE)
        val_loader = self._merge_data_loaders([audited["val"]], False, 1, PATCH_SIZE)
        steps = num_epochs * len(train_loader)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_FRAC * steps), steps)
        print(f"Stage 4 Method 2: batch_size={batch_size}, epoch cap={num_epochs}, "
              f"scheduler_steps={steps}, early_stop_metric={self.early_stop_metric}")

        best = {metric: {"value": math.inf, "epoch": None} for metric in SELECTIONS}
        patience_loss, stale_epochs = math.inf, 0
        history = Path(self.results_dir) / stage_name / "checkpoints" / "method2_loss_history.csv"
        with history.open("w", encoding="utf-8", newline="") as stream:
            fields = ("epoch", "train_total_loss", "val_total_loss", "val_cot_loss",
                      "val_clean_cot_loss", "val_ans_loss")
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for epoch in range(1, num_epochs + 1):
                self.model.train()
                running_loss = 0.0
                progress = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}")
                for batch in progress:
                    optimizer.zero_grad()
                    loss = self._batch_losses(batch).total.mean()
                    value = loss.item()
                    if not math.isfinite(value):
                        raise FloatingPointError(f"Nonfinite Method 2 training loss in epoch {epoch}")
                    loss.backward()
                    clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM, error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                    running_loss += value
                    progress.set_postfix(loss=f"{value:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

                val = self._validate_method2(val_loader)
                if not all(math.isfinite(value) for value in val.values()):
                    raise FloatingPointError(f"Nonfinite Method 2 validation loss in epoch {epoch}")
                train_loss = running_loss / len(train_loader)
                writer.writerow({"epoch": epoch, "train_total_loss": train_loss, **val})
                stream.flush()
                print(f"Epoch {epoch} train_total_loss={train_loss:.6f} "
                      + " ".join(f"{key}={value:.6f}" for key, value in val.items()))
                for metric, name in SELECTIONS.items():
                    value = val[f"val_{metric}"]
                    if value < best[metric]["value"]:
                        self._save_checkpoint(
                            stage_name, epoch, value, optimizer, scheduler, checkpoint_name=f"{name}.pt"
                        )
                        best[metric] = {"value": value, "epoch": epoch}
                        print(f"Saved {name}.pt (epoch {epoch}, {metric}={value:.6f})")

                monitored = val[f"val_{self.early_stop_metric}"]
                if monitored + 1e-4 < patience_loss:
                    patience_loss, stale_epochs = monitored, 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= EARLY_STOP_PAT:
                        print(f"Early stop at epoch {epoch} on {self.early_stop_metric}")
                        break
        return best


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_method2(cfg, csv_path):
    from experiment.uv_fix.method2_evaluation import evaluate_checkpoints

    if not str(cfg["device"]).startswith("cuda"):
        raise RuntimeError("Method 2 full training/evaluation requires a CUDA device")
    audit_paths = {split: cfg["audit_dir"] / f"{split}_phys_audit.csv" for split in SPLITS}
    for path in (*audit_paths.values(), csv_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    data_hashes = {}
    for key, path in {"sleep_csv": csv_path, **audit_paths}.items():
        with path.open("rb") as stream:
            data_hashes[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = {
        key: cfg[key] for key in ("llm_id", "m4_ckpt", "m4_revision", "sleep_stats_unit", "batch_size", "seed",
                                   "hard_cot_weight", "ans_loss_weight", "early_stop_metric")
    }
    settings["data_sha256"] = data_hashes
    manifest = cfg["exp_dir"] / "method2_training.json"
    state = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else None
    if state and state["settings"] != settings:
        raise ValueError("Existing Method 2 checkpoints use different settings/data. Choose a fresh output directory.")
    if not state and cfg["eval_only"]:
        raise FileNotFoundError(f"Method 2 training has not completed: {manifest}")

    init_checkpoint = None
    if not state:
        init_checkpoint = resolve_checkpoint_path(cfg["m4_ckpt"], revision=cfg["m4_revision"])
    if state and cfg["skip_post_eval"]:
        print(f"Training already complete: {manifest}")
        return
    trainer = Method2SleepTrainer(
        audit_paths=audit_paths,
        hard_cot_weight=cfg["hard_cot_weight"],
        ans_loss_weight=cfg["ans_loss_weight"],
        early_stop_metric=cfg["early_stop_metric"],
        exp_name=cfg["exp_name"], exp_results_dir=cfg["exp_dir"], init_ckpt_path=init_checkpoint,
        expect_lora=False, load_lora=False, seed=cfg["seed"], llm_id=cfg["llm_id"],
        device=cfg["device"], gradient_checkpointing=True, sleep_stats_unit="uv",
    )
    if not state:
        best = trainer.stage4_sleep_cot(batch_size=cfg["batch_size"])
        state = {"settings": settings, "best": best}
        write_json(manifest, state)
    if not cfg["skip_post_eval"]:
        gc.collect()
        evaluate_checkpoints(trainer, cfg["exp_dir"], cfg["base_dir"], csv_path, state["best"])
