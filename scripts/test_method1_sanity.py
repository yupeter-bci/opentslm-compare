"""Check real Sleep-CoT features plus a small CPU Llama/LoRA training and cache path."""

import argparse
import sys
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
from experiment.uv_fix.method1_modules import Method1Grounding  # noqa: E402
from experiment.uv_fix.method2_loss import Method2Target  # noqa: E402
from experiment.uv_fix.method2_trainer import Method2SleepTrainer  # noqa: E402
from experiment.uv_fix.run_m4_uv import build_arg_parser, resolve_m4_uv_config  # noqa: E402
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


class TinySP(nn.Module):
    pad_and_apply_batch = OpenTSLMSP.pad_and_apply_batch
    save_lora_state_to_checkpoint = OpenTSLMSP.save_lora_state_to_checkpoint
    load_lora_state_from_checkpoint = OpenTSLMSP.load_lora_state_from_checkpoint

    def __init__(self, stage_config, stats):
        super().__init__()
        self.device, self.patch_size = "cpu", 4
        self.tokenizer = ToyTokenizer()
        self.encoder, self.projector = TinyEncoder(), nn.Linear(12, 32)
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


def exercise_training(model, batch):
    trainer = Method2SleepTrainer.__new__(Method2SleepTrainer)
    trainer.model, trainer.method1, trainer.device = model, model.method1, model.device
    trainer.gradient_checkpointing, trainer.rank, trainer.exp_name = True, 0, "method1-sanity"
    trainer.v2, trainer.loss_norm_mode = True, "none"
    trainer.hard_cot_weight, trainer.ans_loss_weight = 0.2, 0.25
    trainer.m1_answer_weights = torch.tensor(
        [0.71188790, 2.04005201, 0.91078532, 1.61280272, 1.34445778], device=model.device,
    )
    trainer._configure_sp_gradient_checkpointing()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(2):
        optimizer.zero_grad()
        with trainer._grounded_batch(batch) as prompt:
            loss = trainer._batch_losses(batch, prompt=(prompt.embeddings, prompt.attention)).total.mean()
            auxiliary, _, _ = trainer._auxiliary_loss(batch, prompt)
            objective = loss + 0.3 * auxiliary.mean()
        # Deliberately close the forward scope before backward. This also catches
        # a missing checkpoint context on CPU, where recomputation can be inline.
        objective.backward()
        assert torch.isfinite(objective)
        for component in (model.encoder, model.projector, model.method1.spectral, model.method1.auxiliary):
            require_grad(component.parameters())
        require_grad([value for name, value in model.llm.named_parameters() if "lora_B" in name])
        for block in model.method1.reanchor.values():
            require_grad([block.alpha])
            for projection in (block.query, block.key, block.value, block.output):
                require_grad(projection.parameters(), active=step != 0)
        optimizer.step()
    model.eval()
    model.llm.get_base_model().gradient_checkpointing_disable()
    print(f"PASS ({model.device}): gradient checkpointing + LoRA. A/B, encoder/projector and all gates "
          "backpropagate at initialization; "
          "Q/K/V/O weights backpropagate after the first gate update.")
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
        size, rows, status = generation.check_batching(model, sources * 8, 16, 16, options)
    assert size == len(rows) == 16 and status == "passed-eager"
    print("PASS: unequal-length left padding agrees within 1e-5; two cached decode steps reuse K/V; "
          "native single vs batch-16 text matches.")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-csv")
    parser.add_argument("--cuda-checkpoint-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cli = build_arg_parser()
    base = ["--use_method2_loss", "--ans_class_weight_mode", "inv_sqrt"]
    assert resolve_m4_uv_config(cli.parse_args(base))["method1"] is None
    raw_config = resolve_m4_uv_config(cli.parse_args([*base, "--use_method1"]))["method1"]
    assert raw_config["xattn_layers"] == [4, 8, 12, 15]
    if args.cuda_checkpoint_only:
        check_cuda_checkpointing(raw_config)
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


if __name__ == "__main__":
    main()
