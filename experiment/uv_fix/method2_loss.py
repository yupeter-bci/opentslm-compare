"""Audit-backed, per-sample CoT and answer loss for the UV Sleep-CoT experiment."""

import csv
import math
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
    split_target,
    target_token_segments,
)


@dataclass(frozen=True)
class Method2Target:
    ids: torch.Tensor
    cot_mask: torch.Tensor
    ans_mask: torch.Tensor
    hard: bool


def encode_target(tokenizer, target, hard, canonicalize):
    eos = tokenizer.eos_token
    if not eos or not target.endswith(eos):
        raise ValueError("Expected the original training target to end with the tokenizer EOS")
    _, split = split_target(target.removesuffix(eos), canonicalize)
    if split is None:
        raise ValueError("Could not split the original training target into CoT and answer")

    tokens = tokenizer(target, truncation=True, return_offsets_mapping=True)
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
    lengths = (segments.count("cot"), segments.count("answer"))
    return Method2Target(
        torch.tensor(tokens["input_ids"], dtype=torch.long),
        torch.tensor(cot_mask, dtype=torch.bool),
        torch.tensor(ans_mask, dtype=torch.bool),
        hard,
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
    if SOURCE_STAGES[sample["label"]] != row["gt_stage"]:
        raise ValueError("Annotated stage does not match audit row")
    if int(ANSWER_SEPARATOR in sample["answer"]) != int(row["has_answer_sep"]):
        raise ValueError("Answer separator does not match audit row")
    if lengths != (int(row["cot_token_len"]), int(row["ans_token_len"])):
        raise ValueError("CoT/answer token counts do not match audit row")
    raw = np.asarray(sample["original_data"], dtype=np.float64)
    for column, value in (("raw_std_uv", np.std(raw)), ("raw_ptp_uv", np.ptp(raw))):
        if not math.isclose(float(value) * 1e6, float(row[column]), rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{column} does not match audit row")


class AuditedSleepSplit(Dataset):
    """Keep split-local indices attached to their targets through the shuffled DataLoader."""

    def __init__(self, dataset, path, tokenizer, canonicalize, expected_rows, expected_hard):
        if len(dataset) != expected_rows:
            raise ValueError(f"{path}: expected {expected_rows} dataset samples, got {len(dataset)}")
        rows = read_audit_table(path, expected_rows, expected_hard)
        self.dataset = dataset
        self.targets = []
        for index in range(len(dataset)):
            sample, row = dataset[index], rows[index]
            try:
                target, lengths = encode_target(
                    tokenizer, sample["answer"], bool(int(row["has_hard_contradiction"])), canonicalize
                )
                check_audit_sample(sample, row, lengths)
            except (ValueError, KeyError) as error:
                raise ValueError(f"{path}, sample_idx={index}: {error}") from error
            self.targets.append(target)
        print(f"Verified {path.name}: {len(dataset)} targets, {expected_hard} hard contradictions")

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


def segment_losses(logits, labels, cot_mask, ans_mask, hard, hard_cot_weight, ans_loss_weight):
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
    w_phys = torch.where(hard, hard_cot_weight, 1.0).to(dtype=cot.dtype)
    total = (w_phys * cot + ans_loss_weight * answer) / (1.0 + ans_loss_weight)
    return SegmentLosses(total, cot, answer, w_phys)


def compute_method2_loss(model, batch, hard_cot_weight, ans_loss_weight):
    targets = [sample["method2_target"] for sample in batch]
    prompt_embeds, prompt_mask = model.pad_and_apply_batch(batch)
    device = prompt_embeds.device
    token_ids = pad_sequence(
        [target.ids for target in targets], batch_first=True, padding_value=model.tokenizer.pad_token_id
    ).to(device)
    lengths = torch.tensor([len(target.ids) for target in targets], device=device)
    target_attention = torch.arange(token_ids.shape[1], device=device) < lengths[:, None]
    cot = pad_sequence([target.cot_mask for target in targets], batch_first=True).to(device)
    ans = pad_sequence([target.ans_mask for target in targets], batch_first=True).to(device)
    hard = torch.tensor([target.hard for target in targets], device=device)

    # Preserve the baseline SP input layout, but supervise only real target tokens.
    attention = torch.cat((prompt_mask, target_attention), dim=1)
    prefix = torch.zeros_like(prompt_mask, dtype=torch.bool)
    labels = torch.full_like(attention, -100, dtype=torch.long)
    labels[:, prompt_mask.shape[1]:] = token_ids.masked_fill(~(cot | ans), -100)
    target_embeds = model.llm.get_input_embeddings()(token_ids)
    output = model.llm(
        inputs_embeds=torch.cat((prompt_embeds, target_embeds), dim=1),
        attention_mask=attention,
        use_cache=False,
        return_dict=True,
    )
    return segment_losses(
        output.logits, labels, torch.cat((prefix, cot), dim=1), torch.cat((prefix, ans), dim=1),
        hard, hard_cot_weight, ans_loss_weight,
    )
