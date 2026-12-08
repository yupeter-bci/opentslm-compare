"""Check Sleep-CoT features, gradient checkpointing and decoding with small Llama/LoRA models."""

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from curriculum_learning import CurriculumTrainer  # noqa: E402
from experiment.har_vs_m4.trainer import configure_sleep_dataset_path  # noqa: E402
from experiment.uv_fix import method1_generation as generation  # noqa: E402
from experiment.uv_fix.evaluate_m4_uv import CANONICAL_5_CLASSES  # noqa: E402
from experiment.uv_fix.method1_features import (  # noqa: E402
    FEATURE_NAMES, SPLIT_SIZES, GroundedSleepSplit, physical_features, prepare_feature_cache,
)
from experiment.uv_fix.method1_modules import Method1Grounding, ResidualNormRatios  # noqa: E402
from experiment.uv_fix.method2_loss import Method2Target  # noqa: E402
from experiment.uv_fix.method2_trainer import SPLITS, Method2SleepTrainer  # noqa: E402
from experiment.uv_fix.run_m4_uv import (  # noqa: E402
    METHOD1_EXP_NAME, METHOD1_V11_EXP_NAME, METHOD1_V11_PRESET, build_arg_parser, resolve_m4_uv_config,
)
from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP  # noqa: E402
from opentslm.time_series_datasets.sleep.sleepedf_cot_loader import load_sleepedf_cot_splits  # noqa: E402
from scripts.eval_m2_bos_probe_full import generation_options, greedy_config, left_pad_prompt  # noqa: E402


class ToyTokenizer:
    eos_token_id = pad_token_id = 62

    def __call__(self, texts, **_):
        ids = [torch.tensor([1, *[2 + len(word) for word in text.split()]]) for text in texts]
        return SimpleNamespace(
            input_ids=pad_sequence(ids, batch_first=True, padding_value=self.pad_token_id),
            attention_mask=pad_sequence([torch.ones_like(row) for row in ids], batch_first=True),
        )

    def batch_decode(self, tokens, **_):
        return [str([token for token in row.tolist() if token != self.eos_token_id]) for row in tokens]


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(4, 12)

    def forward(self, waveform):
        return self.projection(waveform.unfold(-1, 4, 4))


class TinyProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.projector = nn.Linear(12, 32)

    def forward(self, hidden):
        return self.projector(hidden)


class TinySP(nn.Module):
    pad_and_apply_batch = OpenTSLMSP.pad_and_apply_batch
    save_lora_state_to_checkpoint = OpenTSLMSP.save_lora_state_to_checkpoint
    load_lora_state_from_checkpoint = OpenTSLMSP.load_lora_state_from_checkpoint
    get_lora_parameters = OpenTSLMSP.get_lora_parameters

    def __init__(self, stage_config, stats):
        super().__init__()
        self.device, self.patch_size = "cpu", 4
        self.tokenizer = ToyTokenizer()
        self.encoder, self.projector = TinyEncoder(), TinyProjector()
        decoder = LlamaForCausalLM(LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=48,
            num_hidden_layers=max(4, 1 + max(stage_config["xattn_layers"], default=0)),
            num_attention_heads=4, num_key_value_heads=2, eos_token_id=62, pad_token_id=62,
            attn_implementation="eager",
        ))
        self.method1 = Method1Grounding(32, stage_config, stats)
        self.method1.install(decoder)
        self.llm = get_peft_model(decoder, LoraConfig(r=2, task_type="CAUSAL_LM", target_modules=["q_proj"]))
        self.lora_enabled = True


def check_features(csv_path):
    with TemporaryDirectory() as scratch:
        data, stats = prepare_feature_cache(csv_path, Path(scratch))
        reloaded, restored = prepare_feature_cache(csv_path, Path(scratch))
        assert stats == restored
    train_raw = data["train"]["raw"]
    median = np.median(train_raw, axis=0)
    np.testing.assert_array_equal(stats["median"], median)
    first, third = np.percentile(train_raw, [25, 75], axis=0)
    np.testing.assert_array_equal(stats["scale"], np.where(third - first > 1e-8, third - first, 1.0))
    np.testing.assert_array_equal(physical_features(np.zeros((1, 1500))), np.zeros((1, 20)))
    for (name, expected), official in zip(SPLIT_SIZES.items(), load_sleepedf_cot_splits(seed=42), strict=True):
        rows = data[name]
        assert rows["features"].shape == (expected, 20) and np.isfinite(rows["features"]).all()
        assert np.abs(rows["features"]).max() <= 10.0
        assert not rows["raw"][rows["flat"]].any()
        np.testing.assert_array_equal(rows["features"], reloaded[name]["features"])
        np.testing.assert_array_equal(rows["index"], official["__index_level_0__"])
        GroundedSleepSplit(official.rename_column("time_series", "original_data"), rows)
        print(f"PASS {name}: {expected} x 20 finite and in official waveform order, "
              f"{rows['flat'].sum()} flatline windows")
    print("Train feature means (relative Sigma, log Sigma power, log Delta/Beta, log Sigma/Theta):")
    columns = [FEATURE_NAMES.index(name) for name in (
        "relative_sigma", "log_power_sigma", "log_delta_beta", "log_sigma_theta",
    )]
    for index, name in enumerate(CANONICAL_5_CLASSES):
        means = train_raw[data["train"]["labels"] == index][:, columns].mean(0)
        print(f"{name:17s} " + " ".join(f"{value:9.5f}" for value in means))
    return data, stats


def example_batch(rows):
    sources = []
    for index in range(2):
        sources.append({
            "pre_prompt": "Analyze the original EEG sample", "post_prompt": "Possible stages Answer",
            "time_series_text": ["The mean is 0 uV and std is 42 uV" + " extra" * index],
            "time_series": [[float((j + index) % 5) for j in range(12)]],
            "answer": "a gold answer used only as a target",
            "m1_features": rows["features"][index], "m1_label": int(rows["labels"][index]),
            "method2_target": Method2Target(
                torch.tensor([8, 9, 10, 62]), torch.tensor([True, True, False, False]),
                torch.tensor([False, False, True, True]), False, 1.25, 0.8,
            ),
        })
    return sources, generation._prepare_batch(sources, 0, 2)


def logits(model, batch):
    prompt = model.method1.prepare(model, batch)
    with model.method1.bind(prompt.memory, prompt.memory_mask):
        return model.llm(inputs_embeds=prompt.embeddings, attention_mask=prompt.attention, use_cache=False).logits


def require_grad(parameters, *, active=True):
    grads = [parameter.grad for parameter in parameters]
    assert grads and all(grad is not None and torch.isfinite(grad).all() for grad in grads)
    assert all(bool(torch.count_nonzero(grad)) == active for grad in grads)
    return min(float(grad.float().norm()) for grad in grads)


def exercise_training(model, batch):
    trainer = Method2SleepTrainer.__new__(Method2SleepTrainer)
    trainer.model, trainer.method1, trainer.device = model, model.method1, model.device
    trainer.model_type = "OpenTSLMSP"
    trainer.gradient_checkpointing, trainer.rank, trainer.exp_name = True, 0, "method1-sanity"
    trainer.v2, trainer.loss_norm_mode = True, "none"
    trainer.hard_cot_weight, trainer.ans_loss_weight = 0.2, 0.25
    trainer.m1_answer_weights = torch.tensor(
        [0.71188790, 2.04005201, 0.91078532, 1.61280272, 1.34445778], device=model.device,
    )
    trainer.answer_class_weights = dict(zip(CANONICAL_5_CLASSES, trainer.m1_answer_weights.tolist(), strict=True))
    trainer._configure_sp_gradient_checkpointing()
    model.train()
    optimizer = trainer._get_optimizer(batch_size=len(batch), lr_encoder=2e-4, lr_projector=1e-4)
    method = model.method1
    wo_zero = method.config.get("xattn_init_mode") == "wo_zero"
    if wo_zero:
        cross_ids = {id(parameter) for parameter in method.reanchor.parameters()}
        cross_group, = [group for group in optimizer.param_groups if cross_ids == {id(p) for p in group["params"]}]
        assert cross_group["lr"] == 5e-4 and cross_group["weight_decay"] == 0.0
        assert sum(len(group["params"]) for group in optimizer.param_groups) == len({id(p)
                   for group in optimizer.param_groups for p in group["params"]})
    for step in range(2):
        optimizer.zero_grad()
        with method.measure_residuals() if wo_zero else nullcontext() as residuals:
            with trainer._grounded_batch(batch) as prompt:
                loss = trainer._batch_losses(batch, prompt=(prompt.embeddings, prompt.attention)).total.mean()
                auxiliary, _, _ = trainer._auxiliary_loss(batch, prompt)
                objective = loss + method.config["aux_loss_weight"] * auxiliary.mean()
        # Deliberately close the forward scope before backward. This also catches
        # a missing checkpoint context on CPU, where recomputation can be inline.
        objective.backward()
        assert torch.isfinite(objective)
        for component in (model.encoder, model.projector, model.method1.spectral, model.method1.auxiliary):
            require_grad(component.parameters())
        if method.evidence is not None:
            require_grad(method.evidence.parameters())
        require_grad([value for name, value in model.llm.named_parameters() if "lora_B" in name])
        norms = {}
        for layer, block in method.reanchor.items():
            weights = {"Q": block.query.weight, "K": block.key.weight, "V": block.value.weight,
                       "Wo": block.output.weight, "alpha": block.alpha}
            first_active = {"Wo"} if wo_zero else {"alpha"}
            norms[layer] = {name: require_grad([parameter], active=step > 0 or name in first_active)
                            for name, parameter in weights.items()}
        if wo_zero:
            ratios = residuals.means()
            assert all((value > 0.0) == (step > 0) for value in ratios.values())
            minimums = " ".join(f"{key}={min(row[key] for row in norms.values()):.6e}" for key in next(iter(norms.values())))
            print(f"PASS ({model.device}) wo_zero step {step + 1}: min gradient norms across layers {minimums}; "
                  f"residual_norm_ratio={ratios}")
        optimizer.step()
    model.eval()
    model.llm.get_base_model().gradient_checkpointing_disable()
    if wo_zero:
        with method.measure_residuals() as validation, patch.dict(SPLITS, {"val": (len(batch), 0)}):
            metrics = trainer._validate_method2([batch])
        assert metrics["val_eeg_aux_loss"] > 0 and all(value > 0 for value in validation.means().values())
        prompt = method.prepare(model, batch)
        token_count = int(prompt.attention.sum()) + sum(len(row["method2_target"].ids) for row in batch)
        assert all(count.item() == token_count for _, count in validation.totals.values())
        print(f"PASS ({model.device}): residual statistics on every layer count exactly {token_count} validation tokens.")
    print(f"PASS ({model.device}): gradient checkpointing, LoRA, signal modules and EEG frontend.")
    return optimizer


def check_cuda_checkpointing(config):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("--cuda-checkpoint-only requires CUDA with BF16 support")
    torch.manual_seed(42)
    model = TinySP({**config, "xattn_dim": 16}, {}).cuda()
    model.device = "cuda"
    for parameter in model.llm.parameters():
        if not parameter.requires_grad:
            parameter.data = parameter.data.to(torch.bfloat16)
    rows = {"features": np.stack((np.linspace(-1, 1, 20), np.linspace(1, -1, 20))), "labels": [0, 2]}
    sources, _ = example_batch(rows)
    for i, sample in enumerate(sources):
        sample["time_series"] = [[float((j + i) % 5) for j in range(1500)]]
    exercise_training(model, generation._prepare_batch(sources * 2, 0, 4))


@torch.inference_mode()
def check_decoding(model, sources, batch):
    method = model.method1
    prompts = [method.prepare(model, [row]) for row in batch]
    assert prompts[0].embeddings.shape[1] + 1 == prompts[1].embeddings.shape[1]
    projected = pad_sequence([p.embeddings[0] for p in prompts], batch_first=True)
    masks = pad_sequence([p.attention[0] for p in prompts], batch_first=True)
    pad, mask = left_pad_prompt(projected, masks)
    position_ids = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
    with method.bind(torch.cat([p.memory for p in prompts]), torch.cat([p.memory_mask for p in prompts])):
        combined = model.llm(inputs_embeds=pad, attention_mask=mask, position_ids=position_ids, use_cache=False).logits
    for index, row in enumerate(prompts):
        torch.testing.assert_close(combined[index, -1], logits(model, [batch[index]])[0, -1], atol=1e-5, rtol=0)

    block = method.reanchor["0"]
    with patch.object(block, "project_memory", wraps=block.project_memory) as projection:
        tokens = generation.greedy_from_prefill(model, prompts, max_new_tokens=3)
        assert tokens.shape == (2, 3) and projection.call_count == 2
    options = generation_options(model, greedy_config(model))
    with patch.object(generation, "MAX_NEW_TOKENS", 3), generation._full_accumulation():
        singles = [generation.decode_batch(model, sources, i, i + 1, options, single=True)[0] for i in range(2)]
        assert generation.decode_batch(model, sources, 0, 2, options) == singles
        size, rows, status = generation.check_batching(model, sources * 8, 16, 16, options)
    assert size == len(rows) == 16 and status == "passed-eager"
    print("PASS: unequal-length left padding agrees within 1e-5; two cached decode steps reuse K/V; "
          "native single vs batch-2 and batch-16 text and signal labels match exactly.")


def check_checkpoint(model, config, stats, batch, optimizer):
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        (root / "stage4_sleep_cot" / "checkpoints").mkdir(parents=True)
        trainer = SimpleNamespace(results_dir=str(root), rank=0, model_type="OpenTSLMSP", _get_model=lambda: model)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        CurriculumTrainer._save_checkpoint(
            trainer, "stage4_sleep_cot", 1, 0.5, optimizer, scheduler, checkpoint_name="best_clean_total_loss.pt",
        )
        torch.manual_seed(42)
        restored = TinySP(config, stats).eval()
        trainer._get_model = lambda: restored
        assert CurriculumTrainer._load_checkpoint(
            trainer, "stage4_sleep_cot", None, None, eval_only=True, checkpoint_name="best_clean_total_loss.pt",
        ) == (1, 0.5)
        with torch.inference_mode():
            torch.testing.assert_close(logits(model, batch), logits(restored, batch), atol=0, rtol=0)
    print("PASS: saved and reloaded M4-SP-shaped components, LoRA, Method 1 modules and feature statistics exactly.")


def check_evidence_dropout(bridge):
    torch.manual_seed(160)
    bridge.train()
    probability = torch.tensor([0.5, 0.3, 0.1, 0.08, 0.02]).repeat(4096, 1).requires_grad_()
    pooled = torch.randn(4096, 32, requires_grad=True)
    inputs = []
    handle = bridge.projection[0].register_forward_pre_hook(lambda _, args: inputs.append(args[0][:, :5].detach()))
    try:
        bridge(probability, pooled).square().mean().backward()
        assert probability.grad is None and pooled.grad is None
        replaced = (inputs[0] == 0.2).all(dim=1)
        torch.testing.assert_close(inputs[0][~replaced], probability[~replaced], atol=0, rtol=0)
        assert 0.18 < float(replaced.float().mean()) < 0.22
        bridge.eval()
        with torch.no_grad():
            first = bridge(probability, pooled)
            second = bridge(probability, pooled)
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        torch.testing.assert_close(inputs[1], probability, atol=0, rtol=0)
        print(f"PASS: evidence dropout replaced {int(replaced.sum())}/4096 rows; eval is deterministic; p_sig and z_sig are detached.")
    finally:
        handle.remove()
    bridge.zero_grad(set_to_none=True)


def check_v11(config, rows, stats):
    torch.manual_seed(42)
    model = TinySP(config, stats).eval()
    sources, batch = example_batch(rows)
    without_c = TinySP({**config, "use_deep_xattn": False}, stats).eval()
    without_c.load_state_dict({k: v for k, v in model.state_dict().items() if "method1.reanchor." not in k})
    without_bridge = TinySP({**config, "use_signal_evidence_tokens": False}, stats).eval()
    without_bridge.load_state_dict({k: v for k, v in model.state_dict().items() if "method1.evidence." not in k})
    with torch.inference_mode():
        assert all(block.output.weight.count_nonzero() == 0 for block in model.method1.reanchor.values())
        assert all(abs(gate - 0.24491866) < 1e-7 for gate in model.method1.gates().values())
        max_error = float((logits(without_c, batch) - logits(model, batch)).abs().max())
        assert max_error < 1e-5
        base, full = (method.method1.prepare(method, batch) for method in (without_bridge, model))
        assert full.memory.shape[1] == base.memory.shape[1] + 2
        torch.testing.assert_close(full.memory[:, :-2], base.memory, rtol=0, atol=0)
        torch.testing.assert_close(full.signal_logits, without_bridge.method1.signal_logits(base), rtol=0, atol=0)
        for i, sample in enumerate(batch):
            prefix = int(base.attention[i].sum()) - len(sample["post_prompt"].split()) - 1
            torch.testing.assert_close(full.embeddings[i, :prefix], base.embeddings[i, :prefix], atol=0, rtol=0)
            torch.testing.assert_close(full.embeddings[i, prefix + 2:], base.embeddings[i, prefix:], atol=0, rtol=0)
    print(f"PASS wo_zero step 0: max logit error={max_error:.2g}; gate 0.244919; evidence adds exactly two tokens.")

    check_evidence_dropout(model.method1.evidence)
    logits(model, batch).square().mean().backward()
    require_grad(model.method1.evidence.parameters())
    assert all(parameter.grad is None for parameter in model.method1.auxiliary.parameters())
    model.zero_grad(set_to_none=True)
    print("PASS: CoT reaches the evidence projection without gradients in the signal head.")

    ratio = ResidualNormRatios(["0"])
    ratio.attention_mask = torch.tensor([[0, 1], [1, 1]])
    hidden = torch.ones(2, 2, 1)
    ratio.add("0", hidden, torch.tensor([[[9.0], [2.0]], [[8.0], [8.0]]]), torch.tensor([False, True]))
    assert abs(ratio.means()["0"] - 2.0) < 1e-5 and ratio.totals["0"][1].item() == 1
    print("PASS: residual ratios exclude padding and finished decode rows.")
    optimizer = exercise_training(model, batch)
    check_decoding(model, sources, batch)
    check_checkpoint(model, config, stats, batch, optimizer)
    with TemporaryDirectory() as scratch, patch.object(generation, "MAX_NEW_TOKENS", 3):
        path = Path(scratch) / "predictions.jsonl"
        runtime = generation.generate_method1_predictions(model, sources * 8, path, 16)
        assert runtime["batch_check"] == "passed-eager" and runtime["batch_size"] == 16
        assert all(value > 0 for value in runtime["residual_norm_ratio"].values())
        assert len(path.read_text(encoding="utf-8").splitlines()) == 16
    print("PASS: measured cached decoding reuses the accepted probe batch and records every layer.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-csv")
    parser.add_argument("--cuda-checkpoint-only", action="store_true")
    parser.add_argument("--v11-only", action="store_true", help="Run synthetic v1.1 checks without loading the Sleep-CoT CSV")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cli = build_arg_parser()
    base = ["--use_method2_loss", "--ans_class_weight_mode", "inv_sqrt"]
    assert resolve_m4_uv_config(cli.parse_args(base))["method1"] is None
    legacy = resolve_m4_uv_config(cli.parse_args([*base, "--use_method1"]))
    raw_config = legacy["method1"]
    assert legacy["exp_name"] == METHOD1_EXP_NAME and "xattn_init_mode" not in raw_config
    assert raw_config["xattn_layers"] == [4, 8, 12, 15]
    advanced = resolve_m4_uv_config(cli.parse_args(
        [*base, "--use_method1", "--m1_xattn_init_mode", "wo_zero", "--m1_xattn_init_alpha", "0.25",
         "--m1_xattn_lr", "5e-4", "--m1_use_signal_evidence_tokens"],
    ))
    assert advanced["exp_name"] == METHOD1_V11_EXP_NAME
    assert advanced["method1"] == {**raw_config, **METHOD1_V11_PRESET}
    v11_config = {**advanced["method1"], "xattn_layers": [0, 1, 2, 3], "xattn_dim": 16}
    if args.cuda_checkpoint_only:
        check_cuda_checkpointing(raw_config)
        check_cuda_checkpointing(advanced["method1"])
        return
    if args.v11_only:
        rows = {"features": np.stack((np.linspace(-1, 1, 20), np.linspace(1, -1, 20))), "labels": [0, 2]}
        check_v11(v11_config, rows, {})
        return
    data, stats = check_features(configure_sleep_dataset_path(args.sleep_csv))
    config = {**raw_config, "xattn_layers": [0, 1, 2, 3], "xattn_dim": 16}
    torch.manual_seed(42)
    model = TinySP(config, stats).eval()
    sources, batch = example_batch(data["train"])
    plain, plain_mask = model.pad_and_apply_batch(batch)
    grounded = model.method1.prepare(model, batch)
    assert (grounded.attention.sum(1) == plain_mask.sum(1) + 4).all() and grounded.memory.shape[1] == 7
    for row_index, length in enumerate(plain_mask.sum(dim=1)):
        post_length = len(batch[row_index]["post_prompt"].split()) + 1
        boundary = int(length) - post_length
        torch.testing.assert_close(grounded.embeddings[row_index, :boundary], plain[row_index, :boundary])
        torch.testing.assert_close(grounded.embeddings[row_index, boundary + 4:boundary + 4 + post_length],
                                   plain[row_index, boundary:boundary + post_length])
    assert sources[0]["time_series_text"] == batch[0]["time_series_text"]
    for component in ("spectral_tokens", "aux_head", "deep_xattn"):
        ablation = resolve_m4_uv_config(cli.parse_args([*base, "--use_method1", f"--no-m1_use_{component}"]))["method1"]
        assert not ablation[f"use_{component}"]
        assert all(ablation[f"use_{other}"] for other in ("spectral_tokens", "aux_head", "deep_xattn") if other != component)
    comparison = TinySP({**config, "use_deep_xattn": False}, stats).eval()
    comparison.load_state_dict({key: val for key, val in model.state_dict().items() if "method1.reanchor." not in key})
    assert all(value == 0.0 for value in model.method1.gates().values())
    with torch.inference_mode():
        max_error = float((logits(model, batch) - logits(comparison, batch)).abs().max())
        assert max_error < 1e-5
    print(f"PASS: zero-initialized gates, C on/off max logit error {max_error:.2g}. Anchor placement preserves text embeddings.")
    optimizer = exercise_training(model, batch)
    check_decoding(model, sources, batch)
    check_checkpoint(model, config, stats, batch, optimizer)
    check_v11(v11_config, data["train"], stats)


if __name__ == "__main__":
    main()
