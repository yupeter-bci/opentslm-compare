"""Method 2 training and checkpoint selection on the controlled Stage 4 UV path."""

import csv
import gc
import hashlib
import json
import math
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.nn import functional as F
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from experiment.har_vs_m4.trainer import (
    STAGE_NAME,
    ControlledSleepTrainer,
    load_sleep_eval_parser,
    resolve_checkpoint_path,
)
from experiment.uv_fix.method2_loss import (
    AuditedSleepSplit,
    class_balanced_weights,
    compute_method2_loss,
    inverse_sqrt_answer_weights,
    read_audit_table,
)
from opentslm.model_config import EARLY_STOP_PAT, GRAD_CLIP_NORM, PATCH_SIZE, WARMUP_FRAC
from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import SleepEDFCoTQADataset
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from scripts.audit_sleep_train_physics import ANSWER_SEPARATOR, SOURCE_STAGES, STAGE_NAMES

SPLITS = {"train": (7434, 2072), "val": (930, 263)}
SELECTIONS = {"ans_loss": "best_ans_loss", "total_loss": "best_total_loss"}
V2_SELECTIONS = {"clean_total_loss": "best_clean_total_loss", "total_loss": "best_total_loss"}


class Method2SleepTrainer(ControlledSleepTrainer):
    def __init__(self, *, audit_paths, hard_cot_weight, ans_loss_weight, early_stop_metric,
                 v2=False, cot_class_weights=None, answer_class_weights=None, loss_norm_mode="legacy",
                 m1_config=None, m1_cache=None, **kwargs):
        self.audit_paths = audit_paths
        self.hard_cot_weight = hard_cot_weight
        self.ans_loss_weight = ans_loss_weight
        self.early_stop_metric = early_stop_metric
        self.v2 = v2
        self.cot_class_weights = cot_class_weights
        self.answer_class_weights = answer_class_weights
        self.loss_norm_mode = loss_norm_mode
        super().__init__(**kwargs)
        self.method1 = None
        if m1_config is not None:
            from experiment.uv_fix.method1_modules import Method1Grounding

            self.m1_features, stats = m1_cache
            model = self._get_model()
            # Match the base run's RNG stream and LoRA initialization.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.seed)
                self.method1 = Method1Grounding(model.llm.config.hidden_size, m1_config, stats).to(self.device)
            self.method1.install(model.llm)
            model.method1 = self.method1
            if self.method1.auxiliary is not None and answer_class_weights is not None:
                self.m1_answer_weights = torch.tensor([answer_class_weights[stage] for stage in STAGE_NAMES],
                                                      device=self.device, dtype=torch.float32)

    def _batch_losses(self, batch, *, prompt=None):
        return compute_method2_loss(
            self._get_model(), batch, self.hard_cot_weight, self.ans_loss_weight,
            align_prompt_boundary=self.v2, loss_norm_mode=self.loss_norm_mode, prompt=prompt,
        )

    def _configure_sp_gradient_checkpointing(self) -> None:
        context_fn = self.method1.checkpoint_contexts if self.method1 is not None and self.method1.reanchor else None
        super()._configure_sp_gradient_checkpointing(context_fn=context_fn)

    def _get_optimizer(self, batch_size=None, lr_encoder=None, lr_projector=None, lr_base=None):
        optimizer = super()._get_optimizer(batch_size, lr_encoder, lr_projector, lr_base)
        if self.method1 is not None:
            parameters = list(self.method1.parameters())
            projector_options = optimizer.param_groups[1]
            if self.method1.reports_residuals:
                cross_attention = list(self.method1.reanchor.parameters())
                cross_parameter_ids = {id(parameter) for parameter in cross_attention}
                parameters = [parameter for parameter in parameters if id(parameter) not in cross_parameter_ids]
                lr = self.method1.config.get("xattn_lr") or projector_options["lr"]
                optimizer.add_param_group({**projector_options, "params": cross_attention, "lr": lr, "weight_decay": 0.0})
                print(f"Method 1 cross-attention LR: {lr:.2e}, weight decay: 0.0")
            if parameters:
                # Inherit the projector/LoRA AdamW options and learning rate.
                group = {**projector_options, "params": parameters}
                optimizer.add_param_group(group)
                print(f"Method 1 module LR: {group['lr']:.2e}")
        return optimizer

    @contextmanager
    def _grounded_batch(self, batch):
        prompt = self.method1.prepare(self._get_model(), batch)
        with self.method1.bind(prompt.memory, prompt.memory_mask):
            yield prompt

    def _auxiliary_loss(self, batch, prompt):
        logits = self.method1.signal_logits(prompt)
        labels = torch.tensor([sample["m1_label"] for sample in batch], device=self.device)
        losses = F.cross_entropy(logits, labels, weight=self.m1_answer_weights, reduction="none")
        return losses, logits.argmax(dim=-1), labels

    @torch.no_grad()
    def _validate_method2(self, loader):
        self.model.eval()
        grounded = getattr(self, "method1", None)
        aux_enabled = grounded is not None and grounded.auxiliary is not None
        if aux_enabled:
            aux_sum = torch.zeros((), device=self.device)
            confusion = torch.zeros(25, device=self.device, dtype=torch.int64)
        track_unweighted = self.answer_class_weights is not None
        sums = torch.zeros(4 + self.v2 + track_unweighted, device=self.device)
        for batch in tqdm(loader, desc="Validating Method 2"):
            with self._grounded_batch(batch) if grounded is not None else nullcontext() as prompt:
                loss = self._batch_losses(batch) if prompt is None else self._batch_losses(
                    batch, prompt=(prompt.embeddings, prompt.attention),
                )
                total = loss.total
                if aux_enabled:
                    aux, predicted, labels = self._auxiliary_loss(batch, prompt)
                    aux_sum += aux.sum()
                    confusion.scatter_add_(0, 5 * labels + predicted, torch.ones_like(labels))
                    total = total + grounded.config["aux_loss_weight"] * aux
            clean = torch.tensor(
                [not sample["method2_target"].hard for sample in batch], device=self.device
            )
            parts = [
                total.sum(), loss.cot.sum(), (loss.cot * clean).sum(), loss.weighted_answer.sum(),
            ]
            if self.v2:
                # Keep v2's clean-only CoT term and use the same answer weights as training.
                clean_total = loss.cot + self.ans_loss_weight * loss.weighted_answer
                if self.loss_norm_mode == "legacy":
                    clean_total = clean_total / (1.0 + self.ans_loss_weight)
                parts.append((clean_total * clean).sum())
            if track_unweighted:
                parts.append(loss.answer.sum())
            sums += torch.stack(parts)
        total, cot, clean_cot, answer, *extra = sums.tolist()
        expected, hard = SPLITS["val"]
        values = {
            "val_total_loss": total / expected,
            "val_cot_loss": cot / expected,
            "val_clean_cot_loss": clean_cot / (expected - hard),
            "val_ans_loss": answer / expected,
        }
        if self.v2:
            values["val_clean_total_loss"] = extra[0] / (expected - hard)
        if track_unweighted:
            values["val_ans_loss_unweighted"] = extra[-1] / expected
        if aux_enabled:
            cm = confusion.reshape(5, 5)
            tp = cm.diagonal()
            values["val_eeg_aux_loss"] = aux_sum.item() / expected
            values["val_eeg_aux_acc"] = tp.sum().item() / expected
            values["val_eeg_aux_macro_f1"] = (2 * tp / (cm.sum(0) + cm.sum(1)).clamp_min(1)).mean().item()
        return values

    @torch.inference_mode()
    def _generation_sentinel(self, examples, epoch):
        self.model.eval()
        model = self._get_model()
        config = deepcopy(model.llm.generation_config)
        config.num_beams = 1
        config.temperature = None
        config.top_p = None
        eos = model.get_eos_token()
        eos_id = model.tokenizer.convert_tokens_to_ids(eos)
        outputs = []
        for sample in examples:
            batch = extend_time_series_to_match_patch_size_and_aggregate([sample.copy()], patch_size=PATCH_SIZE)
            options = dict(max_new_tokens=512, generation_config=config, do_sample=False,
                           use_cache=True, pad_token_id=eos_id, eos_token_id=eos_id)
            generated = (model.generate(batch, **options) if self.method1 is None
                         else self.method1.generate(model, batch, **options))
            outputs.append(generated[0])
        hits = sum(ANSWER_SEPARATOR in text for text in outputs)
        with_reasoning = sum(bool(text.rsplit(ANSWER_SEPARATOR, 1)[0].strip())
                             for text in outputs if ANSWER_SEPARATOR in text)
        average = sum(len(text.split()) for text in outputs) / len(outputs)
        print(f"Epoch {epoch} native generation sentinel: Answer: hits={hits}/5, "
              f"nonempty CoT + Answer:={with_reasoning}/5, mean_words={average:.2f}, "
              f"first_120={outputs[0][:120]!r}", flush=True)
        if with_reasoning != 5:
            print("WARNING: sentinel found missing CoT text or a missing Answer: separator.", flush=True)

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
                remove_target_bos=self.v2, class_weights=self.cot_class_weights,
                answer_weights=self.answer_class_weights,
            )
            for key, split in (("train", "train"), ("val", "validation"))
        }
        aux_enabled = self.method1 is not None and self.method1.auxiliary is not None
        if self.method1 is not None:
            from experiment.uv_fix.method1_features import GroundedSleepSplit

            audited = {key: GroundedSleepSplit(dataset, self.m1_features[split])
                       for (key, dataset), split in zip(audited.items(), ("train", "validation"), strict=True)}
        # The baseline reseeds here after M4 weights are loaded and Stage 4 LoRA is enabled.
        self._load_previous_stage_model(stage_name)
        if not model.lora_enabled:
            raise RuntimeError("Method 2 requires fresh Stage 4 LoRA, as in the UV baseline")
        optimizer = self._get_optimizer(batch_size, lr_encoder, lr_projector, lr_base)
        train_loader = self._merge_data_loaders([audited["train"]], True, batch_size, PATCH_SIZE)
        val_loader = self._merge_data_loaders([audited["val"]], False, 1, PATCH_SIZE)
        sentinel = []
        if self.v2:
            examples = {}
            for index in range(len(audited["val"])):
                sample = audited["val"][index]
                examples.setdefault(SOURCE_STAGES[sample["label"]], sample)
                if len(examples) == len(STAGE_NAMES):
                    break
            sentinel = [examples[stage] for stage in STAGE_NAMES]
        steps = num_epochs * len(train_loader)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_FRAC * steps), steps)
        print(f"Stage 4 Method 2: batch_size={batch_size}, epoch cap={num_epochs}, "
              f"scheduler_steps={steps}, early_stop_metric={self.early_stop_metric}")

        selections = V2_SELECTIONS if self.v2 else SELECTIONS
        best = {metric: {"value": math.inf, "epoch": None} for metric in selections}
        patience_loss, stale_epochs = math.inf, 0
        history = Path(self.results_dir) / stage_name / "checkpoints" / "method2_loss_history.csv"
        with history.open("w", encoding="utf-8", newline="") as stream:
            fields = ("epoch", "train_total_loss", "val_total_loss", "val_cot_loss",
                      "val_clean_cot_loss", "val_ans_loss")
            if self.v2:
                fields += ("val_clean_total_loss",)
            if self.answer_class_weights is not None:
                fields += ("val_ans_loss_unweighted",)
            if aux_enabled:
                fields += ("train_eeg_aux_loss", "val_eeg_aux_loss", "val_eeg_aux_acc", "val_eeg_aux_macro_f1")
            track_residuals = self.method1 is not None and self.method1.reports_residuals
            if track_residuals:
                fields += tuple(f"val_residual_norm_ratio_{key}" for key in self.method1.reanchor)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for epoch in range(1, num_epochs + 1):
                self.model.train()
                running_loss = 0.0
                if aux_enabled:
                    running_aux = torch.zeros((), device=self.device)
                progress = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}")
                for batch in progress:
                    optimizer.zero_grad()
                    with self._grounded_batch(batch) if self.method1 is not None else nullcontext() as prompt:
                        loss = (self._batch_losses(batch) if prompt is None else
                                self._batch_losses(batch, prompt=(prompt.embeddings, prompt.attention))).total.mean()
                        if aux_enabled:
                            aux, _, _ = self._auxiliary_loss(batch, prompt)
                            running_aux += aux.detach().sum()
                            loss = loss + self.method1.config["aux_loss_weight"] * aux.mean()
                        value = loss.item()
                        if not math.isfinite(value):
                            raise FloatingPointError(f"Nonfinite Method 2 training loss in epoch {epoch}")
                        loss.backward()
                    clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM, error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                    running_loss += value
                    progress.set_postfix(loss=f"{value:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

                with self.method1.measure_residuals() if track_residuals else nullcontext() as residuals:
                    val = self._validate_method2(val_loader)
                if residuals is not None:
                    val.update({f"val_residual_norm_ratio_{key}": value for key, value in residuals.means().items()})
                if aux_enabled:
                    val["train_eeg_aux_loss"] = running_aux.item() / len(audited["train"])
                if not all(math.isfinite(value) for value in val.values()):
                    raise FloatingPointError(f"Nonfinite Method 2 validation loss in epoch {epoch}")
                train_loss = running_loss / len(train_loader)
                writer.writerow({"epoch": epoch, "train_total_loss": train_loss, **val})
                stream.flush()
                print(f"Epoch {epoch} train_total_loss={train_loss:.6f} "
                      + " ".join(f"{key}={value:.6f}" for key, value in val.items()))
                if self.method1 is not None and self.method1.reanchor:
                    gates = " ".join(f"layer_{key}={value:+.6f}" for key, value in self.method1.gates().items())
                    print(f"Epoch {epoch} Method 1 tanh(alpha): {gates}", flush=True)
                refreshed = False
                for metric, name in selections.items():
                    value = val[f"val_{metric}"]
                    if value < best[metric]["value"]:
                        self._save_checkpoint(
                            stage_name, epoch, value, optimizer, scheduler, checkpoint_name=f"{name}.pt"
                        )
                        best[metric] = {"value": value, "epoch": epoch}
                        refreshed = True
                        print(f"Saved {name}.pt (epoch {epoch}, {metric}={value:.6f})")

                if sentinel and (epoch == 1 or refreshed):
                    self._generation_sentinel(sentinel, epoch)
                monitored = val[f"val_{self.early_stop_metric}"]
                if monitored + 1e-4 < patience_loss:
                    patience_loss, stale_epochs = monitored, 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= EARLY_STOP_PAT:
                        print(f"Early stop at epoch {epoch} on {self.early_stop_metric}")
                        break
        if self.v2 and best["clean_total_loss"]["epoch"] == best["total_loss"]["epoch"]:
            # Both files were written during training so either selection could later diverge.
            # The completed experiment needs only one copy when they select the same epoch.
            (history.parent / "best_total_loss.pt").unlink()
            print(f"Both v2 criteria selected epoch {best['total_loss']['epoch']}; kept best_clean_total_loss.pt.")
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
    if cfg["method2_v2"]:
        settings.update({key: cfg[key] for key in ("method2_v2", "class_balance_cot_weight", "loss_norm_mode")})
    weighted_answers = cfg["ans_class_weight_mode"] == "inv_sqrt"
    if weighted_answers:
        settings["ans_class_weight_mode"] = cfg["ans_class_weight_mode"]
    m1_config = cfg.get("method1")
    if m1_config is not None:
        settings["method1"] = m1_config
    manifest = cfg["exp_dir"] / "method2_training.json"
    state = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else None
    if state and state["settings"] != settings:
        raise ValueError("Existing Method 2 checkpoints use different settings/data. Choose a fresh output directory.")
    if state and not state.get("best"):
        raise FileExistsError(f"Training recorded its settings in {manifest} but did not finish.")
    if not state and cfg["eval_only"]:
        raise FileNotFoundError(f"Method 2 training has not completed: {manifest}")
    if cfg["method2_v2"] and not state and cfg["exp_dir"].exists() and any(
        path.name != "run.log" for path in cfg["exp_dir"].iterdir()
    ):
        raise FileExistsError(f"Incomplete v2 results exist in {cfg['exp_dir']}. Choose a fresh --exp_name.")
    if state and cfg["skip_post_eval"]:
        print(f"Training already complete: {manifest}")
        return

    m1_cache = None
    if m1_config is not None:
        from experiment.uv_fix.method1_features import prepare_feature_cache

        cache_dir = cfg["exp_dir"].parent / "method1_cache"
        if cache_dir.resolve() != cache_dir:
            raise ValueError(f"Expected a local Method 1 cache: {cache_dir}")
        m1_cache = prepare_feature_cache(csv_path, cache_dir, data_hashes["sleep_csv"])
        config_path = cfg["exp_dir"] / "method1_config.json"
        configuration = {"m1_config": m1_config, "feature_stats": m1_cache[1],
                         "early_stop": "Method 2 v2.1 clean loss; auxiliary CE is tracked separately"}
        if state and json.loads(config_path.read_text(encoding="utf-8")) != configuration:
            raise ValueError("Method 1 feature statistics differ from the training run")

    init_checkpoint = None
    cot_class_weights = answer_class_weights = None
    class_weights = {}
    if not state:
        if cfg["class_balance_cot_weight"] or weighted_answers:
            train_rows = read_audit_table(audit_paths["train"], *SPLITS["train"])
            if cfg["class_balance_cot_weight"]:
                cot_class_weights = class_balanced_weights(train_rows, cfg["hard_cot_weight"])
            if weighted_answers:
                answer_class_weights = inverse_sqrt_answer_weights(train_rows)
                print("Fixed training class weights for Train and Val:")
                print("| Stage | cot_clean_w | cot_dirty_w | ans_w |\n|---|---:|---:|---:|")
                for stage in STAGE_NAMES:
                    clean, dirty = cot_class_weights[stage]
                    answer = answer_class_weights[stage]
                    class_weights[stage] = {"cot_clean_w": clean, "cot_dirty_w": dirty, "ans_w": answer}
                    print(f"| {stage} | {clean:.6f} | {dirty:.6f} | {answer:.6f} |")
                print("Training sample-weighted answer mean: 1.0000", flush=True)
        init_checkpoint = resolve_checkpoint_path(cfg["m4_ckpt"], revision=cfg["m4_revision"])
        if cfg["method2_v2"]:
            # Claim the stage before model initialization so two launchers cannot share its checkpoints.
            (cfg["exp_dir"] / STAGE_NAME).mkdir(parents=True, exist_ok=False)
        if m1_config is not None:
            write_json(config_path, configuration)
        if weighted_answers:
            write_json(manifest, {"settings": settings, "class_weights": class_weights})
    trainer = Method2SleepTrainer(
        audit_paths=audit_paths,
        hard_cot_weight=cfg["hard_cot_weight"],
        ans_loss_weight=cfg["ans_loss_weight"],
        early_stop_metric=cfg["early_stop_metric"],
        v2=cfg["method2_v2"], cot_class_weights=cot_class_weights, answer_class_weights=answer_class_weights,
        loss_norm_mode=cfg["loss_norm_mode"],
        m1_config=m1_config, m1_cache=m1_cache,
        exp_name=cfg["exp_name"], exp_results_dir=cfg["exp_dir"], init_ckpt_path=init_checkpoint,
        expect_lora=False, load_lora=False, seed=cfg["seed"], llm_id=cfg["llm_id"],
        device=cfg["device"], gradient_checkpointing=True, sleep_stats_unit="uv",
    )
    if not state:
        best = trainer.stage4_sleep_cot(batch_size=cfg["batch_size"])
        state = {"settings": settings, "best": best}
        if weighted_answers:
            state["class_weights"] = class_weights
        write_json(manifest, state)
    if not cfg["skip_post_eval"]:
        gc.collect()
        if cfg["method2_v2"]:
            from experiment.uv_fix.method2_v2_evaluation import evaluate_v2_checkpoints

            evaluate_v2_checkpoints(trainer, cfg["exp_dir"], cfg["base_dir"], csv_path,
                                    state["best"], cfg["eval_batch_size"])
        else:
            evaluate_checkpoints(trainer, cfg["exp_dir"], cfg["base_dir"], csv_path, state["best"])
