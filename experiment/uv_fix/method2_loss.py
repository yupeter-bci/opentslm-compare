"""Audit-backed, per-sample CoT and answer loss for the UV Sleep-CoT experiment."""

import csv
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from scripts.audit_sleep_train_physics import (
    ANSWER_SEPARATOR,
    SOURCE_STAGES,
    STAGE_NAMES,
    split_target,
    target_token_segments,
)


@dataclass(frozen=True)
class Method2Target:
    ids: torch.Tensor
    cot_mask: torch.Tensor
    ans_mask: torch.Tensor
    hard: bool
    cot_weight: float | None = None
    answer_weight: float | None = None


def encode_target(tokenizer, target, hard, canonicalize, *, remove_target_bos=False,
                  cot_weight=None, answer_weight=None):
    eos = tokenizer.eos_token
    if not eos or not target.endswith(eos):
        raise ValueError("Expected the original training target to end with the tokenizer EOS")
    _, split = split_target(target.removesuffix(eos), canonicalize)
    if split is None:
        raise ValueError("Could not split the original training target into CoT and answer")

    options = {"add_special_tokens": False} if remove_target_bos else {}
    tokens = tokenizer(target, truncation=True, return_offsets_mapping=True, **options)
    offsets = tokens["offset_mapping"]
    segments = target_token_segments(target, split, offsets)
    eos_start = len(target) - len(eos)
    if tokens["input_ids"][-1] != tokenizer.eos_token_id or offsets[-1] != (eos_start, len(target)):
        raise ValueError("The final EOS is missing, truncated, or not a separate token")
    if segments is None or not all(part in segments for part in ("cot", "separator", "answer")):
        raise ValueError("The CoT, separator, or answer does not align to nonempty token spans")

    cot_mask = [part == "cot" for part in segments]
    ans_mask = [part in ("separator", "answer") for part in segments]
    for index, (part, (start, end)) in enumerate(zip(segments[:-1], offsets[:-1])):
        if part is None and start < end:
            if not target[start:end].isspace():
                raise ValueError("Unexpected token outside the audited target spans")
            cot_mask[index] = start < split.separator[0]
            ans_mask[index] = not cot_mask[index]
    ans_mask[-1] = True  # EOS is supervised; BOS and batch padding are ignored.
    if remove_target_bos and (
        tokenizer.bos_token_id in tokens["input_ids"] or not cot_mask[0]
        or any(cot == ans for cot, ans in zip(cot_mask, ans_mask))
    ):
        raise ValueError("Method 2 v2 requires a BOS-free target fully covered by disjoint masks starting in CoT")
    lengths = (segments.count("cot"), segments.count("answer"))
    return Method2Target(
        torch.tensor(tokens["input_ids"], dtype=torch.long),
        torch.tensor(cot_mask, dtype=torch.bool),
        torch.tensor(ans_mask, dtype=torch.bool),
        hard,
        cot_weight,
        answer_weight,
    ), lengths


def read_audit_table(path: Path, expected_rows: int, expected_hard: int):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            index = int(row["sample_idx"])
            if index in rows:
                raise ValueError(f"{path}: duplicate sample_idx {index}")
            flag = int(row["has_hard_contradiction"])
            rule_count = int(row["n_contradictions"])
            if flag not in (0, 1) or rule_count < 0 or flag != int(rule_count > 0):
                raise ValueError(f"{path}: invalid hard-contradiction flag at sample_idx {index}")
            rows[index] = row
    if rows.keys() != set(range(expected_rows)):
        raise ValueError(f"{path}: expected all {expected_rows} split-local indices, got {len(rows)} rows")
    hard = sum(int(row["has_hard_contradiction"]) for row in rows.values())
    if hard != expected_hard:
        raise ValueError(f"{path}: expected {expected_hard} hard contradictions, got {hard}")
    return rows


def check_audit_sample(sample, row, lengths):
    check_audit_target(sample["label"], sample["answer"], row, lengths)
    raw = np.asarray(sample["original_data"], dtype=np.float64)
    for column, value in (("raw_std_uv", np.std(raw)), ("raw_ptp_uv", np.ptp(raw))):
        if not math.isclose(float(value) * 1e6, float(row[column]), rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{column} does not match audit row")


def check_audit_target(label, answer, row, lengths):
    if SOURCE_STAGES[label] != row["gt_stage"]:
        raise ValueError("Annotated stage does not match audit row")
    if int(ANSWER_SEPARATOR in answer) != int(row["has_answer_sep"]):
        raise ValueError("Answer separator does not match audit row")
    if lengths != (int(row["cot_token_len"]), int(row["ans_token_len"])):
        raise ValueError("CoT/answer token counts do not match audit row")


def class_balanced_weights(rows, hard_cot_weight):
    """Fit per-class normalization from the training audit and verify both invariants."""
    if not 0 < hard_cot_weight <= 1:
        raise ValueError("Class-balanced CoT weights require 0 < hard_cot_weight <= 1")
    counts = Counter((row["gt_stage"], int(row["has_hard_contradiction"])) for row in rows.values())
    if {stage for stage, _ in counts} != set(STAGE_NAMES):
        raise ValueError("Training audit must contain the five canonical sleep stages")
    weights = {}
    print("Train CoT weights by stage (also applied to Val):")
    print("| Stage | Clean | Dirty | clean_w | dirty_w | Mean | Clean/dirty |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for stage, name in STAGE_NAMES.items():
        clean, dirty = counts[stage, 0], counts[stage, 1]
        if not clean or not dirty:
            raise ValueError(f"The training audit must include both clean and dirty samples for {name}")
        raw_mean = (clean + dirty * hard_cot_weight) / (clean + dirty)
        clean_w, dirty_w = 1.0 / raw_mean, hard_cot_weight / raw_mean
        average = (clean * clean_w + dirty * dirty_w) / (clean + dirty)
        ratio = clean_w / dirty_w
        if not math.isclose(average, 1.0, abs_tol=1e-5) or not math.isclose(ratio, 1 / hard_cot_weight, rel_tol=1e-12):
            raise ValueError(f"Class normalization invariant failed for {name}")
        weights[stage] = (clean_w, dirty_w)
        print(f"| {name} | {clean} | {dirty} | {clean_w:.6f} | {dirty_w:.6f} | {average:.4f} | {ratio:.4f}x |")
    return weights


def inverse_sqrt_answer_weights(train_rows):
    """Fit answer weights on the original training audit with a sample mean of one."""
    expected = {
        "Wake": 0.7119,
        "Non-REM stage 1": 2.0401,
        "Non-REM stage 2": 0.9108,
        "Non-REM stage 3": 1.6128,
        "REM sleep": 1.3445,
    }
    counts = Counter(row["gt_stage"] for row in train_rows.values())
    if set(counts) != set(expected) or counts.total() != 7434:
        raise ValueError("Inverse-sqrt answer weights require the original 7,434-row five-stage training audit")
    raw = {stage: 1.0 / math.sqrt(count) for stage, count in counts.items()}
    mean = math.fsum(counts[stage] * weight for stage, weight in raw.items()) / counts.total()
    weights = {stage: raw[stage] / mean for stage in expected}
    for stage, weight in weights.items():
        if not math.isclose(weight, expected[stage], rel_tol=0.0, abs_tol=1e-4):
            raise ValueError(f"Unexpected inverse-sqrt answer weight for {stage}: {weight:.8f}")
    sample_mean = math.fsum(counts[stage] * weight for stage, weight in weights.items()) / counts.total()
    if not math.isclose(sample_mean, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Inverse-sqrt answer weights have sample mean {sample_mean:.12f} instead of 1")
    return weights


class AuditedSleepSplit(Dataset):
    """Keep split-local indices attached to their targets through the shuffled DataLoader."""

    def __init__(self, dataset, path, tokenizer, canonicalize, expected_rows, expected_hard,
                 *, remove_target_bos=False, class_weights=None, answer_weights=None):
        if len(dataset) != expected_rows:
            raise ValueError(f"{path}: expected {expected_rows} dataset samples, got {len(dataset)}")
        rows = read_audit_table(path, expected_rows, expected_hard)
        self.dataset = dataset
        self.targets = []
        for index in range(len(dataset)):
            sample, row = dataset[index], rows[index]
            try:
                hard = bool(int(row["has_hard_contradiction"]))
                target, lengths = encode_target(
                    tokenizer, sample["answer"], hard, canonicalize,
                    remove_target_bos=remove_target_bos,
                    cot_weight=class_weights[row["gt_stage"]][hard] if class_weights is not None else None,
                    answer_weight=answer_weights[row["gt_stage"]] if answer_weights is not None else None,
                )
                check_audit_sample(sample, row, lengths)
            except (ValueError, KeyError) as error:
                raise ValueError(f"{path}, sample_idx={index}: {error}") from error
            self.targets.append(target)
        print(f"Verified {path.name}: {len(dataset)}/{expected_rows} targets aligned (100.00%), "
              f"{expected_hard} hard contradictions")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return {**self.dataset[index], "method2_target": self.targets[index]}


@dataclass(frozen=True)
class SegmentLosses:
    total: torch.Tensor
    cot: torch.Tensor
    answer: torch.Tensor
    w_phys: torch.Tensor
    weighted_answer: torch.Tensor


def segment_losses(logits, labels, cot_mask, ans_mask, hard, hard_cot_weight, ans_loss_weight,
                   *, cot_weights=None, answer_weights=None, loss_norm_mode="legacy"):
    shifted_labels = labels[:, 1:]
    cot_mask, ans_mask = cot_mask[:, 1:], ans_mask[:, 1:]
    valid = shifted_labels.ne(-100)
    # Gather first so widening to float32 never expands logits for the ignored prompt/padding.
    supervised_losses = F.cross_entropy(
        logits[:, :-1][valid].float(), shifted_labels[valid], reduction="none", ignore_index=-100
    )
    token_losses = supervised_losses.new_zeros(shifted_labels.shape).masked_scatter(valid, supervised_losses)
    cot = (token_losses * cot_mask).sum(dim=1) / cot_mask.sum(dim=1)
    answer = (token_losses * ans_mask).sum(dim=1) / ans_mask.sum(dim=1)
    w_phys = torch.where(hard, hard_cot_weight, 1.0) if cot_weights is None else cot_weights
    w_phys = w_phys.to(dtype=cot.dtype)
    weighted_answer = answer if answer_weights is None else answer_weights.to(dtype=answer.dtype) * answer
    total = w_phys * cot + ans_loss_weight * weighted_answer
    if loss_norm_mode == "legacy":
        total = total / (1.0 + ans_loss_weight)
    return SegmentLosses(total, cot, answer, w_phys, weighted_answer)


def pack_v2_sequences(prompt_embeds, prompt_mask, target_embeds, target_ids, target_lengths, cot, ans):
    """Place each target directly after its own last attended prompt token."""
    prefix_lengths = prompt_mask.sum(dim=1, dtype=torch.long)
    steps = torch.arange(target_ids.shape[1], device=target_ids.device)
    target_positions = prefix_lengths[:, None] + steps
    embeddings = F.pad(prompt_embeds, (0, 0, 0, target_ids.shape[1])).scatter(
        1, target_positions[:, :, None].expand_as(target_embeds), target_embeds
    )
    positions = torch.arange(embeddings.shape[1], device=target_ids.device)
    attention = positions[None, :] < (prefix_lengths + target_lengths)[:, None]
    labels = torch.full_like(attention, -100, dtype=torch.long).scatter_(
        1, target_positions, target_ids.masked_fill(~(cot | ans), -100)
    )
    cot = torch.zeros_like(attention).scatter_(1, target_positions, cot)
    ans = torch.zeros_like(attention).scatter_(1, target_positions, ans)
    return embeddings, attention.to(dtype=prompt_mask.dtype), labels, cot, ans


def compute_method2_loss(model, batch, hard_cot_weight, ans_loss_weight,
                         *, align_prompt_boundary=False, loss_norm_mode="legacy", prompt=None):
    targets = [sample["method2_target"] for sample in batch]
    prompt_embeds, prompt_mask = model.pad_and_apply_batch(batch) if prompt is None else prompt
    device = prompt_embeds.device
    token_ids = pad_sequence(
        [target.ids for target in targets], batch_first=True, padding_value=model.tokenizer.pad_token_id
    ).to(device)
    lengths = torch.tensor([len(target.ids) for target in targets], device=device)
    cot = pad_sequence([target.cot_mask for target in targets], batch_first=True).to(device)
    ans = pad_sequence([target.ans_mask for target in targets], batch_first=True).to(device)
    hard = torch.tensor([target.hard for target in targets], device=device)
    weights = None
    if targets[0].cot_weight is not None:
        weights = torch.tensor([target.cot_weight for target in targets], device=device)
    answer_weights = None
    if targets[0].answer_weight is not None:
        answer_weights = torch.tensor([target.answer_weight for target in targets], device=device)

    target_embeds = model.llm.get_input_embeddings()(token_ids)
    if align_prompt_boundary:
        embeddings, attention, labels, cot, ans = pack_v2_sequences(
            prompt_embeds, prompt_mask, target_embeds, token_ids, lengths, cot, ans
        )
    else:
        # Preserve the v1 layout, including the common padded prompt boundary.
        target_attention = torch.arange(token_ids.shape[1], device=device) < lengths[:, None]
        attention = torch.cat((prompt_mask, target_attention), dim=1)
        prefix = torch.zeros_like(prompt_mask, dtype=torch.bool)
        labels = torch.full_like(attention, -100, dtype=torch.long)
        labels[:, prompt_mask.shape[1]:] = token_ids.masked_fill(~(cot | ans), -100)
        embeddings = torch.cat((prompt_embeds, target_embeds), dim=1)
        cot, ans = torch.cat((prefix, cot), dim=1), torch.cat((prefix, ans), dim=1)
    output = model.llm(
        inputs_embeds=embeddings,
        attention_mask=attention,
        use_cache=False,
        return_dict=True,
    )
    return segment_losses(
        output.logits, labels, cot, ans, hard, hard_cot_weight, ans_loss_weight,
        cot_weights=weights, answer_weights=answer_weights, loss_norm_mode=loss_norm_mode,
    )
