"""Audit the v2/v2.1 targets, loss and native batching without loading pretrained weights."""

import argparse
import math
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import train_test_split
from torch.nn.functional import cross_entropy
from torch.nn.utils.rnn import pad_sequence
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiment.har_vs_m4.trainer import configure_sleep_dataset_path, load_sleep_eval_parser  # noqa: E402
from experiment.uv_fix.method2_loss import (  # noqa: E402
    check_audit_target,
    class_balanced_weights,
    compute_method2_loss,
    encode_target,
    inverse_sqrt_answer_weights,
    pack_v2_sequences,
    read_audit_table,
)
from experiment.uv_fix.method2_trainer import SPLITS, Method2SleepTrainer  # noqa: E402
from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP  # noqa: E402
from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import SleepEDFCoTQADataset  # noqa: E402
from opentslm.time_series_datasets.sleep.sleepedf_cot_loader import TEST_FRAC, VAL_FRAC  # noqa: E402
from scripts.audit_sleep_train_physics import DEFAULT_OUTPUT_DIR, DEFAULT_TOKENIZER, SOURCE_STAGES, load_tokenizer  # noqa: E402
from scripts import eval_m2_bos_probe_full as probe  # noqa: E402
from scripts.test_method2_loss_sanity import TinySP  # noqa: E402


def verify_targets(dataset, rows, tokenizer, canonicalize, weights, answer_weights, selected):
    targets = {}
    assert len(dataset) == len(rows)
    for index, sample in enumerate(dataset.itertuples(index=False)):
        text = sample.rationale
        if not text.endswith(tokenizer.eos_token):
            text += tokenizer.eos_token
        text = text.strip()
        audit = rows[index]
        hard = audit["has_hard_contradiction"] == "1"
        target, lengths = encode_target(
            tokenizer, text, hard, canonicalize, remove_target_bos=True,
            cot_weight=weights[audit["gt_stage"]][hard],
            answer_weight=answer_weights[audit["gt_stage"]],
        )
        check_audit_target(sample.label, text, audit, lengths)
        assert target.ids[0] != tokenizer.bos_token_id and target.cot_mask[0]
        assert target.ids[-1] == tokenizer.eos_token_id and target.ans_mask[-1]
        assert torch.all(target.cot_mask ^ target.ans_mask)
        if index in selected:
            targets[index] = target
    return targets


def show_boundary(tokenizer, targets, indices):
    dummy = SleepEDFCoTQADataset.__new__(SleepEDFCoTQADataset)
    tail = tokenizer(dummy._get_post_prompt({}).strip()).input_ids[-4:]
    prompt_lengths = [3, 4, 3, 4]
    ids = pad_sequence([t.ids for t in targets], batch_first=True, padding_value=tokenizer.pad_token_id)
    cot = pad_sequence([t.cot_mask for t in targets], batch_first=True)
    ans = pad_sequence([t.ans_mask for t in targets], batch_first=True)
    prompt_mask = torch.arange(4)[None, :] < torch.tensor(prompt_lengths)[:, None]
    _, attention, labels, cot, ans = pack_v2_sequences(
        torch.zeros(len(targets), 4, 1), prompt_mask, torch.zeros(*ids.shape, 1),
        ids, torch.tensor([len(t.ids) for t in targets]), cot, ans,
    )
    for i, (index, prefix_len) in enumerate(zip(indices, prompt_lengths)):
        boundary = slice(prefix_len - 3, prefix_len + 5)
        assert labels[i, prefix_len - 1] == -100
        assert labels[i, 1:][prefix_len - 1] == targets[i].ids[0] != -100
        assert cot[i, prefix_len] and not ans[i, prefix_len]
        assert attention[i, prefix_len - 1:prefix_len + 1].all()
        assert 128000 not in targets[i].ids.tolist()
        print(f"sample_idx={index} {tokenizer.decode(tail[-3:])!r} | {tokenizer.decode(targets[i].ids[:5])!r}")
        print(f"  labels={labels[i, boundary].tolist()}  cot_mask={cot[i, boundary].int().tolist()}  "
              f"ans_mask={ans[i, boundary].int().tolist()}  shifted label@prompt_last={labels[i, prefix_len].item()}")


def check_minibatch(tokenizer, targets):
    ids = sorted({token for target in targets for token in target.ids.tolist()})
    remap = {token: i for i, token in enumerate(ids)}
    dense = [replace(t, ids=torch.tensor([remap[token] for token in t.ids.tolist()])) for t in targets]
    model = TinySP(len(ids), remap[tokenizer.eos_token_id])
    batch = [{"method2_target": target} for target in dense]
    loss = compute_method2_loss(model, batch, 0.2, 0.25, align_prompt_boundary=True, loss_norm_mode="none")
    for i, target in enumerate(dense):
        # TinySP has two attended prompt positions on the first row and three on the others.
        boundary = 2 if i == 0 else 3
        logits = model.llm.logits[i, boundary - 1:boundary - 1 + len(target.ids)]
        token_loss = cross_entropy(logits, target.ids, reduction="none")
        torch.testing.assert_close(loss.cot[i], token_loss[target.cot_mask].mean())
        torch.testing.assert_close(loss.answer[i], token_loss[target.ans_mask].mean())
        torch.testing.assert_close(loss.weighted_answer[i], target.answer_weight * loss.answer[i])
        torch.testing.assert_close(loss.total[i], target.cot_weight * loss.cot[i] + 0.25 * loss.weighted_answer[i])
    objective = loss.total.mean()
    objective.backward()
    assert torch.isfinite(objective)
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert model.llm.logits.grad[0, 1].abs().sum() > 0 and model.llm.logits.grad[1:, 2].abs().sum(dim=1).gt(0).all()
    unweighted_batch = [{"method2_target": replace(target, answer_weight=None)} for target in dense]
    unweighted = compute_method2_loss(
        model, unweighted_batch, 0.2, 0.25, align_prompt_boundary=True, loss_norm_mode="none",
    )
    assert torch.isfinite(unweighted.total).all()
    torch.testing.assert_close(loss.cot, unweighted.cot, atol=0, rtol=0)
    torch.testing.assert_close(unweighted.weighted_answer, unweighted.answer, atol=0, rtol=0)
    torch.testing.assert_close(unweighted.total, unweighted.w_phys * unweighted.cot + 0.25 * unweighted.answer)
    torch.testing.assert_close(loss.weighted_answer / unweighted.answer,
                               torch.tensor([target.answer_weight for target in dense]))

    clean = torch.tensor([not target.hard for target in dense])
    validator = SimpleNamespace(
        model=model, device="cpu", v2=True, answer_class_weights=True, ans_loss_weight=0.25, loss_norm_mode="none",
        _batch_losses=lambda _: loss,
    )
    with patch.dict(SPLITS, val=(len(dense), int((~clean).sum()))):
        val = Method2SleepTrainer._validate_method2(validator, [batch])
    torch.testing.assert_close(val["val_total_loss"], loss.total.mean().item())
    torch.testing.assert_close(val["val_ans_loss"], loss.weighted_answer.mean().item())
    torch.testing.assert_close(val["val_ans_loss_unweighted"], loss.answer.mean().item())
    torch.testing.assert_close(
        val["val_clean_total_loss"], (loss.cot[clean] + 0.25 * loss.weighted_answer[clean]).mean().item(),
    )
    print(f"PASS: CPU mini-batch inv_sqrt={objective.item():.6f}, none={unweighted.total.mean().item():.6f}; "
          "answer ratios, validation metrics and prompt-boundary gradients")


@torch.inference_mode()
def check_native_batching():
    decoder = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, eos_token_id=31, pad_token_id=31,
        attn_implementation="eager",
    ))
    llm = get_peft_model(decoder, LoraConfig(r=2, task_type="CAUSAL_LM", target_modules=["q_proj"])).eval()
    tokenizer = SimpleNamespace(eos_token_id=31, batch_decode=lambda ids, **_: [str(row.tolist()) for row in ids])

    class TinyNativePrompt:
        generate = OpenTSLMSP.generate

        def pad_and_apply_batch(self, batch):
            assert len(batch) == 1, "Native evaluation must encode each EEG prompt independently"
            ids = torch.tensor([batch[0]["ids"]])
            return self.llm.get_input_embeddings()(ids), torch.ones_like(ids)

    model = TinyNativePrompt()
    model.llm, model.tokenizer = llm, tokenizer
    windows = [{"ids": list(range(2, 4 + i % 2)), "time_series": [[0.0]]} for i in range(16)]
    config = probe.greedy_config(model)
    config.min_new_tokens = 3
    checked_lengths = set()

    def verify_positions(_, args, kwargs):
        mask = kwargs["attention_mask"]
        if mask.shape[0] == 16:
            positions = kwargs["position_ids"]
            expected = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
            torch.testing.assert_close(positions, expected[:, -positions.shape[1]:], rtol=0, atol=0)
            checked_lengths.add(positions.shape[1])

    handle = decoder.register_forward_pre_hook(verify_positions, with_kwargs=True)
    try:
        with patch.object(probe, "MAX_NEW_TOKENS", 3):
            size, outputs, status = probe.check_batching(model, windows, 16, 16, None, config, allow_sdpa=False)
    finally:
        handle.remove()
    assert (size, len(outputs), status) == (16, 16, "passed-eager")
    assert checked_lengths == {1, 3}, "Expected left-padded prefill and cached decoding"
    print("PASS: tiny Llama/LoRA eager batch 16 matches both single outputs, with mask-relative positions through KV cache")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-csv")
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    path = configure_sleep_dataset_path(args.sleep_csv)
    if not path.is_file():
        parser.error("Pass --sleep-csv with an existing Sleep-CoT CSV file")
    audits = {key: read_audit_table(args.audit_dir / f"{key}_phys_audit.csv", *counts)
              for key, counts in SPLITS.items()}
    weights = class_balanced_weights(audits["train"], 0.2)
    answer_weights = inverse_sqrt_answer_weights(audits["train"])
    counts = Counter(row["gt_stage"] for row in audits["train"].values())
    print("Answer class weights from Train:")
    for stage, weight in answer_weights.items():
        print(f"  {stage}: n={counts[stage]}, ans_w={weight:.8f}")
    sample_mean = math.fsum(counts[stage] * weight for stage, weight in answer_weights.items()) / counts.total()
    assert math.isclose(sample_mean, 1, rel_tol=0, abs_tol=1e-12)
    print(f"  Sample-weighted mean: {sample_mean:.4f}")

    # Same ordered stratified indices as the original loader, using only text columns.
    metadata = pd.read_csv(path, usecols=["label", "rationale"])
    train_val, _ = train_test_split(metadata, test_size=TEST_FRAC, random_state=42, stratify=metadata.label)
    train, val = train_test_split(
        train_val, test_size=VAL_FRAC / (1.0 - TEST_FRAC), random_state=43, stratify=train_val.label
    )
    chosen = [
        next(i for i, row in audits["train"].items()
             if row["gt_stage"] == stage and row["has_hard_contradiction"] == hard and row["has_answer_sep"] == "1")
        for stage, hard in ((SOURCE_STAGES["W"], "0"), (SOURCE_STAGES["N3"], "1"), (SOURCE_STAGES["REM"], "1"))
    ]
    chosen.append(next(i for i, row in audits["train"].items() if row["has_answer_sep"] == "0"))
    tokenizer, _ = load_tokenizer(args.tokenizer)
    canonicalize = load_sleep_eval_parser()._canonicalize_label
    references = verify_targets(train, audits["train"], tokenizer, canonicalize, weights, answer_weights, set(chosen))
    print(f"Train: {len(train)}/{len(audits['train'])} aligned (100.00%)", flush=True)
    verify_targets(val, audits["val"], tokenizer, canonicalize, weights, answer_weights, set())
    print(f"Val: {len(val)}/{len(audits['val'])} aligned (100.00%)", flush=True)
    targets = [references[i] for i in chosen]
    show_boundary(tokenizer, targets, chosen)
    check_minibatch(tokenizer, targets)
    check_native_batching()


if __name__ == "__main__":
    main()
