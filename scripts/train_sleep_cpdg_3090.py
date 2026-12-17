"""Counterfactual Prefix-Decoupled Grounding for the official SleepEDF OpenTSLM-SP."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
STAGES = ("Wake", "N1", "N2", "N3", "REM")
CANDIDATES = ("Wake", "Non-REM stage 1", "Non-REM stage 2", "Non-REM stage 3",
              "Non-REM stage 4", "REM sleep")
CANON = dict(zip(CANDIDATES, (*STAGES[:4], "N3", "REM")), W="Wake", N4="N3")
SURFACE = dict(zip(("W", "N1", "N2", "N3", "N4", "REM"), CANDIDATES))
BASE = "meta-llama/Llama-3.2-1B"
OFFICIAL = "OpenTSLM/llama-3.2-1b-sleep-sp"
HAR_SP = "OpenTSLM/llama-3.2-1b-har-sp"
M4_SP = "OpenTSLM/llama-3.2-1b-m4-sp"
LEGACY_PROTOCOL = dict(epochs=4, lr_enc=2e-5, lr_proj=2e-5, lr_lora=5e-5, warmup_frac=.05,
                       patience=0, scheduler="cosine", early_stop_gate=True, sleep_stats_unit="v")
STAGE4_PROTOCOL = dict(epochs=60, lr_enc=2e-4, lr_proj=1e-4, lr_lora=1e-4, warmup_frac=.03,
                       patience=5, scheduler="linear", early_stop_gate=False)
VAL_LOSS_MIN_DELTA = 1e-4  # The threshold in curriculum_learning.py.
DEFAULT_SUITES = Path(__file__).with_name("configs") / "sleep_cpdg_eval_suites.json"
BOS, EOS = 128000, 128001
IGNORE = -100
MATCHED_STATS = ("The following is the EEG time series, "
                 "it has mean 0.0000 and std 0.0000:")
NOCOT = ("Classify the sleep stage of this 30-second EEG segment from: Wake, Non-REM stage 1, "
         "Non-REM stage 2, Non-REM stage 3, REM sleep. Output only the stage label.\nAnswer:")
BOUNDARY = re.compile(r"[.!?](?=\s+[A-Z]|$)")
ABBREVIATION = re.compile(
    r"(?<![\w.])(?:(?:[A-Za-z]\.){2,}|(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Fig|Eq|No|Vol|Ref|al)\.)",
    re.IGNORECASE,
)
UNMARKED = re.compile(r":\s*(?:" + "|".join(map(re.escape, CANDIDATES)) + r")\.?\s*$", re.IGNORECASE)
DELTA_WORDS = re.compile(r"\b(?:delta|slow[ -]waves?|low[ -]frequency)\b", re.I)
AMP_WORDS = re.compile(r"\b(?:high[ -]amplitude|large[ -]amplitude|high[ -]voltage)\b", re.I)
TARGET_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def discover_csv(explicit):
    candidates = (Path("data/sleep/sleep_cot.csv"), Path("src/data/sleep/sleep_cot.csv"),
                  Path("../OpenTSLM/data/sleep/sleep_cot.csv"), Path("../OpenTSLM/src/data/sleep/sleep_cot.csv"),
                  Path("sleep_cot.csv"), Path("E:/paper_reproduce/eeg_llm/opentslm-codex/OpenTSLM/data/sleep/sleep_cot.csv"))
    for path in (Path(explicit),) if explicit else candidates:
        if path.is_file():
            return path.resolve()
    raise SystemExit("Could not find sleep_cot.csv. Supply --sleep-csv <path>.")


def boundaries(body):
    protected = {match.end() for match in ABBREVIATION.finditer(body)}
    ends = [m.end() for m in BOUNDARY.finditer(body) if m.end() == len(body) or m.end() not in protected]
    if body and (not ends or ends[-1] != len(body)):
        ends.append(len(body))
    return ends


def sentences(body):
    ends = boundaries(body)
    return [body[start:end].strip() for start, end in zip([0, *ends], ends)]


def split_answer(text):
    body, marker, answer = text.removesuffix("<|end_of_text|>").rpartition("Answer:")
    if not marker:
        return answer.rstrip(), "Invalid"
    surface = answer.strip().strip('"').rstrip(".").strip()
    return body.rstrip(), CANON.get(surface, "Invalid")


def rationale_body(text):
    body, _ = split_answer(text)
    return (UNMARKED.sub("", body) if "Answer:" not in text else body).strip()


def text_key(text):
    return " ".join(text.split()).casefold()


@dataclass
class Data:
    frame: object
    train: list
    val: list
    test: list
    samples: dict
    waves: object
    stages: list
    bodies: list


def load_data(path, smoke=False, sleep_stats_unit="v"):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    import torch
    from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import SleepEDFCoTQADataset

    if smoke:
        index = pd.read_csv(path, usecols=["label", "rationale"])
        selected = set()
        for stage in STAGES:
            ids = [i for i, row in enumerate(index.itertuples(index=False))
                   if CANON.get(row.label, row.label) == stage and len(boundaries(rationale_body(row.rationale))) >= 3]
            selected.update(i + 1 for i in ids[:2])
        assert len(selected) == 10
        frame = pd.read_csv(path, skiprows=lambda i: i != 0 and i not in selected)
        train, val, test = frame.index.tolist(), [], []
    else:
        frame = pd.read_csv(path)
        trainval, test = train_test_split(frame, test_size=.1, random_state=42, stratify=frame.label)
        train, val = train_test_split(trainval, test_size=.1 / .9, random_state=43, stratify=trainval.label)
        train, val, test = (part.index.tolist() for part in (train, val, test))
        assert (len(train), len(val), len(test)) == (7434, 930, 930)
    qa = object.__new__(SleepEDFCoTQADataset)
    qa.set_stats_unit(sleep_stats_unit)
    qa.EOS_TOKEN = "<|end_of_text|>"
    waves = np.empty((len(frame), 1500), dtype=np.float32)
    samples = {}
    for i, row in enumerate(frame.itertuples(index=False)):
        raw = row.time_series
        assert raw.startswith("[[") and raw.endswith("]]")
        wave = np.fromstring(raw[2:-2], dtype=np.float64, sep=",").astype(np.float32)
        assert wave.shape == (1500,) and np.isfinite(wave).all()
        waves[i] = wave
        sample = qa._format_sample(dict(time_series=wave, label=row.label, rationale=row.rationale))
        sample["time_series"] = torch.from_numpy(np.asarray(sample["time_series"], dtype=np.float32))
        del sample["original_data"]
        samples[i] = sample
    frame.drop(columns="time_series", inplace=True)
    stages = [CANON.get(label, label) for label in frame.label]
    assert set(stages) <= set(STAGES)
    return Data(frame, train, val, test, samples, waves, stages, [rationale_body(r) for r in frame.rationale])


def validate_suites(data, suites):
    assert suites["schema"] == 1
    fig, gpt = (suites[k] for k in ("fig2_donors_200", "gpt4o_donors_200"))
    paraphrase = suites["minimal_pair_paraphrases"]
    assert len(fig) == len(gpt) == 200
    assert sum(r["is_empty_shell_n3"] for r in fig) == 35
    assert sum(r["is_unseen_sentence"] for r in gpt) == 138
    assert sum(r["is_unseen_empty_shell"] for r in gpt) == 54
    assert len(paraphrase["hosts"]) == 153 and len(paraphrase["variants"]) == 5
    assert {r["test_idx"] for r in suites["showcase"]} == {77, 2, 20}
    for rows in (fig, gpt, paraphrase["hosts"]):
        assert len({r["test_idx"] for r in rows}) == len(rows)
        for row in rows:
            source = data.test[row["test_idx"]]
            stage = row.get("host_true_stage", row.get("true_stage"))
            assert (source, data.stages[source]) == (row["source_row"], stage)
            assert row.get("target_stage") != stage
    assert all(r["true_stage"] != "Wake" for r in paraphrase["hosts"])
    assert all(r["is_empty_shell_n3"] == (r["is_strict_empty_shell"] and r["host_true_stage"] == "N3") for r in fig)
    synthetic = {text_key(s) for s in suites["train_synthetic_neutral_openers"]}
    assert len(synthetic) == len(suites["train_synthetic_neutral_openers"]) == 20
    assert all(len(sentences(s)) == 1 for s in suites["train_synthetic_neutral_openers"])
    train = {text_key(sentences(data.bodies[i])[0]) for i in data.train if data.bodies[i]}
    val = suites["unseen_val_gate_shells"]
    test = suites["unseen_test_swap_shells"]
    archived = {text_key(r["donor_sent1"]) for r in fig + gpt}
    archived.update(text_key(r["prefix"]) for r in paraphrase["variants"].values())
    assert (len(val["sent1"]), len(val["sent1_2"]), len(test["sent1"]), len(test["sent1_2"])) == (5, 5, 3, 3)
    parts = []
    for group in (val, test):
        for key, depth in (("sent1", 1), ("sent1_2", 2)):
            for prefix in group[key]:
                bits = sentences(prefix)
                assert len(bits) == depth
                parts.extend(map(text_key, bits))
                assert text_key(prefix) not in train | synthetic | archived
    assert len(set(parts)) == len(parts)
    assert not set(parts) & (train | synthetic | archived)
    assert not synthetic & (archived | train)
    return train


def get_tokenizer(base):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    assert (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.padding_side) == (BOS, EOS, "right")
    return tokenizer


def hf_snapshot(repo, patterns):
    from huggingface_hub import snapshot_download

    required = [k for k in patterns if "*" not in k]
    try:
        cached = Path(snapshot_download(repo, local_files_only=True))
        if all((cached / f).is_file() for f in required) and all(any(cached.glob(f)) for f in patterns):
            return cached
    except OSError:
        pass
    return Path(snapshot_download(repo, allow_patterns=patterns))


def official_path(value):
    path = Path(value)
    if path.is_file():
        return path.resolve()
    if path.is_dir():
        selected = path / "model_checkpoint.pt"
        if selected.is_file():
            return selected.resolve()
    if value == OFFICIAL or ("/" in value and not path.suffix and not path.drive and not path.is_absolute()):
        return hf_snapshot(value, ["model_checkpoint.pt"]) / "model_checkpoint.pt"
    raise SystemExit(f"Could not resolve official checkpoint {value!r}.")


@dataclass(frozen=True)
class Example:
    sample: dict
    ids: tuple
    labels: tuple
    weights: tuple
    divergence: int | None = None
    visible: int = 0
    seam: int = 0


def shared_sample(sample):
    return dict(sample, time_series_text=[MATCHED_STATS])


def prompt_text(sample):
    return sample["pre_prompt"], tuple(sample["time_series_text"]), sample["post_prompt"]


class TokenPlan:
    def __init__(self, data, tokenizer, suites):
        self.data = data
        self.tokenizer = tokenizer
        self.synthetic = suites["train_synthetic_neutral_openers"]
        self.cuts = [boundaries(b) for b in data.bodies]
        self.by_stage = {s: [i for i in data.train if data.stages[i] == s] for s in STAGES}
        self.donors = {s: [i for i in rows if len(self.cuts[i]) >= 2] for s, rows in self.by_stage.items()}
        self.answer_ids = {surface: self.encode(" " + surface) for surface in CANDIDATES}
        assert [len(self.answer_ids[s]) for s in CANDIDATES] == [1, 6, 6, 6, 6, 2]

    @lru_cache(maxsize=40000)
    def encode(self, text):
        return tuple(self.tokenizer.encode(text, add_special_tokens=False))

    def clean(self, i):
        sample = self.data.samples[i]
        ids = (BOS, *self.encode(sample["answer"].removesuffix("<|end_of_text|>")), EOS)
        assert ids.count(EOS) == 1
        return Example(sample, ids, ids, (1.,) * len(ids))

    def sent0(self, i):
        sample = self.data.samples[i]
        stage = self.answer_ids[SURFACE[sample["label"]]]
        prefix = BOS, *self.encode("Answer:")
        ids = *prefix, *stage, EOS
        labels = *((IGNORE,) * len(prefix)), *stage, IGNORE
        return Example(sample, ids, labels, (1.,) * len(ids), visible=len(prefix))

    def continuation(self, i, mode, depth):
        body, cuts = self.data.bodies[i], self.cuts[i]
        sample = self.data.samples[i]
        original = sample["answer"].removesuffix("<|end_of_text|>")
        surface = SURFACE[sample["label"]]
        head, marker, ending = original.rpartition("Answer:")
        # Preserve the archived answer surface and punctuation wherever it matches the CSV class.
        if marker and ending.strip().startswith(surface):
            body = head.rstrip()
            label_tail = ending.strip()[len(surface):]
        else:
            label_tail = ""
        cut = cuts[0] if len(cuts) > 1 else len(body)
        if mode == "sent1_2" and len(cuts) > 2:
            cut = cuts[1]
        if mode == "answer":
            before, seam = (), 0
        elif mode == "random":
            body_ids = self.encode(body)
            cut_ids = min(depth, len(body_ids))
            sentence_cuts = {len(self.encode(body[:end])) for end in cuts}
            before = body_ids[cut_ids:]
            seam = min(2, len(before)) if cut_ids not in sentence_cuts else 0
        else:
            before, seam = self.encode(body[cut:]), 0
        stage = self.answer_ids[surface]
        stem = self.encode(" Answer:")
        target = *before, *stem, *stage, *self.encode(label_tail), EOS
        lo = len(before) + len(stem)
        weights = (1.,) * lo + (2.,) * len(stage) + (1.,) * (len(target) - lo - len(stage))
        return target, weights, seam

    def pair(self, i, j, rng, mode=None, use_synthetic=None):
        # We choose the shared prompt and donor once. Only the real EEG differs up to the cut.
        assert self.data.stages[i] != self.data.stages[j]
        if rng.random() < .5:
            i, j = j, i
        if mode is None:
            mode = rng.choices(("sent1", "sent1_2", "random", "answer"), (.45, .35, .15, .05))[0]
        if use_synthetic is None:
            use_synthetic = rng.random() < .5
        if use_synthetic:
            part_counts = {"sent1": 1, "sent1_2": 2, "random": 6, "answer": 4}
            parts = rng.sample(self.synthetic, part_counts[mode])
            shared = " ".join(parts)
        else:
            excluded = {self.data.stages[i], self.data.stages[j]}
            other = [s for s in STAGES if s not in excluded and self.donors[s]]
            if not other:
                raise ValueError("Paired training requires a train-only donor from a third class.")
            donor = rng.choice(self.donors[rng.choice(other)])
            shared = self.data.bodies[donor]
            if mode in ("sent1", "sent1_2"):
                shared = shared[:self.cuts[donor][int(mode == "sent1_2")]]
        shared_ids = self.encode(shared)
        depth = 0
        if mode == "random":
            depth = rng.randint(8, min(48, len(shared_ids)))
            shared_ids = shared_ids[:depth]
        prefix = BOS, *shared_ids
        left, right = (self.continuation(k, mode, depth) for k in (i, j))
        # A masked mid-clause seam contributes zero gradient, including in the divergence term.
        divergence = next(n for n, (a, b) in enumerate(zip(left[0], right[0]))
                          if n >= max(left[2], right[2]) and a != b)
        examples = []
        for k, (target, weights, seam) in zip((i, j), (left, right)):
            labels = (IGNORE,) * (len(prefix) + seam) + target[seam:]
            assert EOS not in prefix and target.count(EOS) == 1
            examples.append(Example(shared_sample(self.data.samples[k]), prefix + target, labels,
                                    (1.,) * len(prefix) + weights, len(prefix) + divergence,
                                    len(prefix), seam))
        return examples


def pack(prefixes, targets, padding_side="right"):
    """Concatenate each unpadded EEG/text prefix and completion before batching."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    sequences = [torch.cat((prefix, target), dim=0) for prefix, target in zip(prefixes, targets)]
    mask = [torch.ones(len(seq), dtype=torch.long, device=seq.device) for seq in sequences]
    if padding_side == "left":
        sequences = [seq.flip((0,)) for seq in sequences]
        return pad_sequence(sequences, batch_first=True).flip((1,)), pad_sequence(mask, batch_first=True).flip((1,))
    return pad_sequence(sequences, batch_first=True), pad_sequence(mask, batch_first=True)


def supervision(examples, prefix_lengths, device):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    labels, weights, divergence = [], [], []
    for example, length in zip(examples, prefix_lengths):
        labels.append(torch.tensor((IGNORE,) * length + example.labels, device=device))
        weights.append(torch.tensor((0.,) * length + example.weights, device=device))
        divergence.append(None if example.divergence is None else length + example.divergence)
    return (pad_sequence(labels, batch_first=True, padding_value=IGNORE),
            pad_sequence(weights, batch_first=True), divergence)


def verify_token_plans(data, plan, suites):
    import torch

    fig, gpt = (suites[key] for key in ("fig2_donors_200", "gpt4o_donors_200"))
    for row in fig + gpt:
        assert plan.encode(row["donor_sent1"]) == tuple(row["prefix_tokens"])
    for variant in suites["minimal_pair_paraphrases"]["variants"].values():
        assert plan.encode(variant["prefix"]) == tuple(variant["prefix_tokens"])
    i, j = (next(i for i in plan.by_stage[s] if len(plan.cuts[i]) > 2) for s in ("N3", "N2"))
    clean = [plan.clean(i), plan.clean(j)]
    anchor = [plan.sent0(i), plan.sent0(j)]
    batches = [clean, anchor]
    rng = random.Random(42)
    seams = 0
    for mode in ("sent1", "sent1_2", "random", "answer"):
        for synthetic in (False, True):
            left, right = plan.pair(i, j, rng, mode, synthetic)
            assert prompt_text(left.sample) == prompt_text(right.sample)
            assert not torch.equal(left.sample["time_series"], right.sample["time_series"])
            assert left.visible == right.visible and left.ids[:left.visible] == right.ids[:right.visible]
            for side in (left, right):
                n = side.visible + side.seam
                seams += side.seam > 0
                assert side.labels[:n] == (IGNORE,) * n
                assert side.labels[n:] == side.ids[n:]
                assert side.labels[-1] == EOS and 2. in side.weights[n:]
            lo = left.visible + max(left.seam, right.seam)
            expected = next(k for k, (a, b) in enumerate(zip(left.ids, right.ids)) if k >= lo and a != b)
            assert left.divergence == right.divergence == expected
            batches.append([left, right])
    assert seams
    for example in anchor:
        assert example.ids[:example.visible] == (BOS, *plan.encode("Answer:"))
        assert example.labels[:example.visible] == (IGNORE,) * example.visible
        assert example.ids[-1] == EOS and example.labels[-1] == IGNORE
        assert example.labels[example.visible:-1] == plan.answer_ids[SURFACE[example.sample["label"]]]
    for examples in batches:
        # Count the true per-sample prefix from the official tokenizer and 4-point EEG patches.
        lengths = [sum(len(plan.tokenizer.encode(s)) for s in (
            e.sample["pre_prompt"], *e.sample["time_series_text"], e.sample["post_prompt"])) + 375 for e in examples]
        packed, mask = pack([torch.zeros(n, 1) for n in lengths],
                            [torch.tensor(e.ids).unsqueeze(1) for e in examples])
        labels, _, divergence = supervision(examples, lengths, packed.device)
        for row, (e, n) in enumerate(zip(examples, lengths)):
            end = n + len(e.ids)
            assert e.ids.count(EOS) == 1 and e.ids[-1] == EOS
            assert mask[row].tolist() == [1] * end + [0] * (mask.shape[1] - end)
            assert labels[row, :n].eq(IGNORE).all() and labels[row, end:].eq(IGNORE).all()
            assert labels[row, n:end].tolist() == list(e.labels)
            assert packed[row, n:end, 0].tolist() == list(e.ids)
            if e.divergence is not None:
                assert divergence[row] == n + e.divergence
                assert labels[row, divergence[row]] == e.ids[e.divergence]
    print("PASS real tokenizer: archived BPE, all four cuts, identical paired text, divergence, "
          "Sent 0 marker/EOS masks, contiguous padding and exactly one EOS", flush=True)


def load_model(base, checkpoint, device, tokenizer):
    import torch
    from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP

    model = OpenTSLMSP(llm_id=str(base), device=str(device))
    assert model.tokenizer.get_vocab() == tokenizer.get_vocab()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    has_lora = state.get("lora_enabled", False)
    saved_lora = state.get("lora_state", {})
    dropout = 0.
    if has_lora:
        config = state["lora_config"]["default"]
        if ((config.r, config.lora_alpha) != (16, 32) or set(config.target_modules) != TARGET_MODULES
                or config.bias != "none" or config.use_dora or config.use_rslora):
            raise ValueError(f"Unsupported LoRA configuration in {checkpoint}")
        dropout = config.lora_dropout
    elif saved_lora:
        raise ValueError(f"Checkpoint {checkpoint} contains LoRA tensors with LoRA disabled")
    model.encoder.load_state_dict(state["encoder_state"], strict=True)
    model.projector.load_state_dict(state["projector_state"], strict=True)
    model.enable_lora(16, 32, dropout, sorted(TARGET_MODULES))
    params = lora_parameters(model)
    if len(params) != 224:
        raise RuntimeError(f"Expected 224 LoRA tensors in the model, found {len(params)}")
    if has_lora:
        if (params.keys() != saved_lora.keys()
                or any(p.shape != saved_lora[k].shape for k, p in params.items())):
            raise ValueError(f"Checkpoint {checkpoint} does not match the model's LoRA tensor names and shapes")
        loaded = model.load_lora_state_from_checkpoint(state)
        if loaded != len(params) or any(not torch.equal(p.detach().cpu(), saved_lora[k].to(p.dtype))
                                       for k, p in params.items()):
            raise RuntimeError(f"Failed to restore every LoRA tensor from {checkpoint}")
    else:
        print(f"Initialized {len(params)} fresh LoRA tensors (r=16, alpha=32)", flush=True)
    for name, param in model.llm.named_parameters():
        param.requires_grad_(name in params)
    net = model.llm.get_base_model()
    assert not any(p.requires_grad for p in net.lm_head.parameters())
    if str(device).startswith("cuda") and hasattr(net, "set_attn_implementation"):
        try:
            net.set_attn_implementation("sdpa")
        except (ValueError, RuntimeError, NotImplementedError) as exc:
            print(f"SDPA unavailable, retaining official eager attention ({exc})", flush=True)
    net.config.use_cache = False
    print(f"Verified official SP and 224 LoRA tensors, attention={net.config._attn_implementation}", flush=True)
    return model


def lora_parameters(model):
    return {name: p for name, p in model.llm.named_parameters() if "lora_" in name}


def embedded_prefixes(model, samples):
    emb, attention = model.pad_and_apply_batch(samples)
    lengths = attention.sum(dim=1).tolist()
    return [row[:n] for row, n in zip(emb, lengths)], lengths


def embedded_suffixes(model, seqs):
    import torch

    ids = torch.tensor([token for row in seqs for token in row], dtype=torch.long, device=model.device)
    return model.llm.get_input_embeddings()(ids).split([len(row) for row in seqs])


def active_ce(head, hidden, labels):
    import torch.nn.functional as F

    return F.cross_entropy(head(hidden).float(), labels, reduction="none")


def branch_loss(model, examples):
    import torch
    from torch.utils.checkpoint import checkpoint

    prefixes, lengths = embedded_prefixes(model, [e.sample for e in examples])
    suffixes = embedded_suffixes(model, [e.ids for e in examples])
    inputs, attention = pack(prefixes, suffixes)
    labels, weights, divergence = supervision(examples, lengths, inputs.device)
    net = model.llm.get_base_model()
    hidden = net.model(inputs_embeds=inputs, attention_mask=attention, use_cache=False).last_hidden_state
    # Only supervised next tokens reach the vocabulary head. Recompute each small CE block
    # during backpropagation to avoid retaining large float32 vocabulary activations.
    active = labels[:, 1:] != IGNORE
    selected = hidden[:, :-1][active]
    labels_active = labels[:, 1:][active]
    ce = torch.cat([
        checkpoint(active_ce, net.lm_head, h, y, use_reentrant=False)
        for h, y in zip(selected.split(128), labels_active.split(128))
    ])
    weighted = ce * weights[:, 1:][active]
    counts = active.sum(1).tolist()
    if divergence[0] is None:
        return weighted.mean()
    losses = []
    for row, (per_token, at) in enumerate(zip(weighted.split(counts), divergence)):
        active_before = int(active[row, :at - 1].sum().item())
        avg = per_token.sum() / weights[row, 1:][active[row]].sum()
        losses.append(.75 * avg + .25 * per_token[active_before])
    # Consecutive rows are the two sides of a pair. Every pair has equal weight.
    return torch.stack(losses).view(-1, 2).mean(dim=1).mean()


def hard_neighbors(data):
    import numpy as np
    from threadpoolctl import threadpool_limits

    # Cosine similarity on the real normalized EEG presented to the model.
    waves = np.stack([data.samples[i]["time_series"].numpy()[0] for i in data.train])
    waves /= np.maximum(np.linalg.norm(waves, axis=1, keepdims=True), np.finfo(waves.dtype).tiny)
    stages = np.asarray([data.stages[i] for i in data.train])
    result = {}
    with threadpool_limits(limits=min(8, os.cpu_count() or 1), user_api="blas"):
        for start in range(0, len(waves), 192):
            scores = waves[start:start + 192] @ waves.T
            scores[stages[start:start + len(scores), None] == stages[None, :]] = -np.inf
            result.update((data.train[start + k], data.train[int(j)]) for k, j in enumerate(scores.argmax(1)))
    return result


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def precision(model):
    import torch

    return torch.autocast("cuda", dtype=torch.bfloat16) if str(model.device).startswith("cuda") else nullcontext()


def train_step(model, plan, group, neighbors, rng, micro, optimizer, scheduler=None):
    import torch

    optimizer.zero_grad(set_to_none=True)
    count = len(group)
    pairs_per_batch = micro // 2
    pair_sources = rng.sample(group, min(count, pairs_per_batch * 3))
    sent0_sources = rng.sample(group, min(count, micro))
    clean_batches = [[plan.clean(i) for i in batch] for batch in chunks(group, micro)]
    pair_batches = []
    # The Bernoulli choice keeps the expected hard/random mixture at exactly 50/50.
    for batch in chunks(pair_sources, pairs_per_batch):
        examples = []
        for i in batch:
            other = [s for s in STAGES if s != plan.data.stages[i] and plan.by_stage[s]]
            j = neighbors[i] if rng.random() < .5 else rng.choice(
                [source for s in other for source in plan.by_stage[s]])
            examples.extend(plan.pair(i, j, rng))
        pair_batches.append(examples)
    branches = ((.50, clean_batches), (.375, pair_batches),
                (.125, [[plan.sent0(i) for i in sent0_sources]]))
    totals = []
    for weight, batches in branches:
        sizes = [len(batch) if weight == .375 else sum(target != IGNORE for e in batch for target in e.labels)
                 for batch in batches]
        branch = 0.
        for batch, size in zip(batches, sizes):
            scale = size / sum(sizes)
            with precision(model):
                loss = branch_loss(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite branch loss at weight {weight}: {loss.item()}")
            (loss * (scale * weight)).backward()
            branch += scale * loss.detach().item()
        totals.append(branch)
    grad = torch.nn.utils.clip_grad_norm_(
        [p for group in optimizer.param_groups for p in group["params"]], 1., error_if_nonfinite=True)
    optimizer.step()
    if scheduler:
        scheduler.step()
    return dict(clean=totals[0], pair=totals[1], sent0=totals[2],
                loss=sum(w * v for (w, _), v in zip(branches, totals)), gradient_norm=grad.item())


def adamw(model, args):
    import torch

    groups = [dict(params=list(model.encoder.parameters()), lr=args.lr_enc),
              dict(params=list(model.projector.parameters()), lr=args.lr_proj),
              dict(params=list(lora_parameters(model).values()), lr=args.lr_lora)]
    # Probe kernel support with a disposable scalar, so a failed first real step cannot mutate weights.
    fused = False
    if str(model.device).startswith("cuda"):
        try:
            sample = torch.nn.Parameter(torch.zeros((), device=model.device))
            sample.grad = torch.zeros_like(sample)
            torch.optim.AdamW([sample], fused=True).step()
            torch.cuda.synchronize(model.device)
            fused = True
        except (TypeError, RuntimeError, NotImplementedError) as exc:
            print(f"Fused AdamW unavailable ({exc})", flush=True)
    return torch.optim.AdamW(groups, fused=fused, weight_decay=.01)


def weight_state(model):
    state = {}
    for tag, module in (("encoder", model.encoder), ("projector", model.projector)):
        state[f"{tag}_state"] = {k: p.detach().cpu().clone() for k, p in module.state_dict().items()}
    state["lora_state"] = {k: p.detach().cpu().clone() for k, p in lora_parameters(model).items()}
    return state


def restore_weights(model, state):
    import torch

    model.encoder.load_state_dict(state["encoder_state"], strict=True)
    model.projector.load_state_dict(state["projector_state"], strict=True)
    current = lora_parameters(model)
    assert len(current) == 224 and current.keys() == state["lora_state"].keys()
    with torch.no_grad():
        for tag, param in current.items():
            expected = state["lora_state"][tag]
            assert expected.shape == param.shape
            param.copy_(expected)


def save_checkpoint(path, state):
    import torch

    temp = path.with_name(path.name + ".tmp")
    torch.save(state, temp)
    temp.replace(path)


@dataclass(frozen=True)
class Job:
    source: int
    prefix: str = ""
    matched: bool = False
    archived_nocot: bool = False


def input_jobs(model, plan, jobs, padding_side="left"):
    samples = []
    ids = []
    for job in jobs:
        sample = plan.data.samples[job.source]
        if job.matched:
            sample = shared_sample(sample)
        if job.archived_nocot:
            sample = dict(sample, pre_prompt="", post_prompt=NOCOT)
        samples.append(sample)
        ids.append(() if job.archived_nocot else (BOS, *plan.encode(job.prefix)))
    prefixes, _ = embedded_prefixes(model, samples)
    return pack(prefixes, embedded_suffixes(model, ids), padding_side=padding_side)


def generation(model, plan, jobs, width, limit=320):
    import torch

    rows = []
    start = time.perf_counter()
    model.eval()
    tokenizer = plan.tokenizer
    with torch.inference_mode(), precision(model):
        for group in chunks(jobs, width):
            inputs, mask = input_jobs(model, plan, group)
            # One deterministic KV stream per example, with the same BOS and EOS as archived greedy.
            tokens = model.llm.generate(
                inputs_embeds=inputs, attention_mask=mask, do_sample=False, num_beams=1,
                use_cache=True, max_new_tokens=limit, eos_token_id=EOS,
                pad_token_id=tokenizer.pad_token_id,
            ).tolist()
            for job, ids in zip(group, tokens):
                ended = EOS in ids
                if ended:
                    ids = ids[:ids.index(EOS)]
                continuation = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                output = job.prefix + continuation
                body, label = split_answer(output)
                spans = sentences(body.strip())
                rows.append(dict(source_row=job.source, prediction=label, true_stage=plan.data.stages[job.source],
                                 continuation=continuation, full_output=output, sentences=spans,
                                 token_length=len(ids), ended_with_eos=ended,
                                 gibberish=is_gibberish(continuation)))
    return rows, time.perf_counter() - start


def is_gibberish(text):
    words = re.findall(r"[A-Za-z]+", text.lower())
    if not words or "\ufffd" in text:
        return True
    if len(words) < 20:
        return False
    windows = list(zip(words, words[1:], words[2:], words[3:]))
    repeated = Counter(windows).most_common(1)[0][1]
    return repeated >= max(8, math.ceil(len(windows) * .22))


def position_ids(mask):
    return (mask.cumsum(1) - 1).masked_fill(mask == 0, 1)


def candidate_batch(model, plan, jobs):
    import numpy as np
    import torch

    inputs, mask = input_jobs(model, plan, jobs)
    paths = [plan.answer_ids[s] for s in CANDIDATES]
    net = model.llm.get_base_model()
    root = net(inputs_embeds=inputs, attention_mask=mask, position_ids=position_ids(mask),
               logits_to_keep=1, use_cache=True)
    logp = root.logits[:, 0].float().log_softmax(-1)
    scores = [logp[:, path[0]] for path in paths]
    base_length = mask.sum(1, keepdim=True)
    for branch in ((5,), (1, 2, 3, 4)):
        prefix = paths[branch[0]][:-1]
        assert all(paths[j][:-1] == prefix for j in branch)
        ids = torch.tensor(prefix, device=model.device).expand(len(jobs), -1)
        pos = base_length + torch.arange(len(prefix), device=model.device)
        mask = torch.cat((mask, torch.ones_like(ids)), dim=1)
        out = net(input_ids=ids, attention_mask=mask, position_ids=pos,
                  past_key_values=root.past_key_values, use_cache=True)
        conditional = out.logits.float().log_softmax(-1)
        for j in branch:
            scores[j] = scores[j] + conditional[:, range(len(prefix)), paths[j][1:]].sum(1)
        mask[:, -len(prefix):] = 0
    rows = []
    for values in torch.stack(scores, dim=1).tolist():
        p = np.exp(np.asarray(values, dtype=np.float64))
        mass = float(p.sum())
        assert 0.0 < mass <= 1.000001
        merged = np.asarray([p[0], p[1], p[2], p[3] + p[4], p[5]]) / mass
        rows.append(dict(prediction=STAGES[int(merged.argmax())], mass=mass, six_logp=values,
                         canonical_logp=np.log(merged).tolist()))
    return rows


def candidate_readout(model, plan, jobs):
    import torch

    # Archived scoring uses eight examples, then reruns low-margin decisions as singletons.
    buckets = defaultdict(list)
    for i, job in enumerate(jobs):
        stats = plan.data.samples[job.source]["time_series_text"][0]
        buckets[(job.archived_nocot, len(plan.encode(stats)) + len(plan.encode(job.prefix)))].append(i)
    result = [None] * len(jobs)
    model.eval()
    with torch.inference_mode(), precision(model):
        for indices in buckets.values():
            for group in chunks(indices, 8):
                rows = candidate_batch(model, plan, [jobs[i] for i in group])
                for i, row in zip(group, rows):
                    pairs = [sorted(row[k])[-2:] for k in ("six_logp", "canonical_logp")]
                    if len(group) > 1 and any(b - a <= .125 for a, b in pairs):
                        row, = candidate_batch(model, plan, [jobs[i]])
                    result[i] = row
    return result


def rate(count, n):
    if n == 0:
        return dict(k=0, n=0, rate=None, wilson_95=None)
    value = count / n
    z = 1.959963984540054
    center = (value + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * math.sqrt(value * (1 - value) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return dict(k=int(count), n=n, rate=value, wilson_95=[max(0., center - margin), min(1., center + margin)])


def metrics(truth, predictions):
    from sklearn.metrics import f1_score

    f1 = f1_score(truth, predictions, labels=STAGES, average=None, zero_division=0)
    return dict(n=len(truth), accuracy=rate(sum(y == p for y, p in zip(truth, predictions)), len(truth)),
                macro_f1=float(f1.mean()), per_class_f1=dict(zip(STAGES, f1.tolist())),
                valid=rate(sum(p in STAGES for p in predictions), len(truth)),
                predicted_counts=dict(Counter(predictions)))


def decoded_metrics(rows):
    import numpy as np

    result = metrics([r["true_stage"] for r in rows], [r["prediction"] for r in rows])
    n = len(rows)
    result.update(gibberish=rate(sum(r["gibberish"] for r in rows), n),
                  invalid_or_gibberish=rate(sum(r["gibberish"] or r["prediction"] == "Invalid" for r in rows), n),
                  ended_with_eos=rate(sum(r["ended_with_eos"] for r in rows), n),
                  median_output_tokens=float(np.median([r["token_length"] for r in rows])))
    return result


def stratified_val(data):
    """Archived validation sample with rare N1 retained and proportional allocation."""
    import numpy as np

    by_stage = {s: [i for i in data.val if data.stages[i] == s] for s in STAGES}
    n1 = len(by_stage["N1"])
    counts = dict.fromkeys(STAGES, 40)
    if n1 <= 40:
        other = [s for s in STAGES if s != "N1"]
        quota = {s: (200 - n1) * len(by_stage[s]) / (len(data.val) - n1) for s in other}
        counts = {s: int(quota[s]) for s in other}
        for s in sorted(other, key=lambda s: quota[s] - counts[s], reverse=True)[:200 - n1 - sum(counts.values())]:
            counts[s] += 1
        counts["N1"] = n1
    rng = np.random.default_rng(2026)
    chosen = {int(i) for s in STAGES for i in rng.choice(by_stage[s], counts[s], replace=False)}
    return [i for i in data.val if i in chosen]


def swap_pairs(data, split, n_pairs, seed):
    rng = random.Random(seed)
    pools = {s: [i for i in split if data.stages[i] == s] for s in STAGES}
    for pool in pools.values():
        rng.shuffle(pool)
    pairs = []
    for k in range(n_pairs):
        a = STAGES[k % len(STAGES)]
        b = STAGES[(k + 1 + (k // len(STAGES)) % (len(STAGES) - 1)) % len(STAGES)]
        pair = [pools[a].pop(), pools[b].pop()]
        rng.shuffle(pair)
        pairs.append(pair)
    return pairs


def swap_jobs(pairs, shells):
    return [Job(i, shells[k % len(shells)], matched=True) for k, pair in enumerate(pairs) for i in pair]


def swap_metrics(rows):
    both = sum(all(r["true_stage"] == r["prediction"] for r in pair) for pair in chunks(rows, 2))
    invalid = sum(r["prediction"] == "Invalid" for r in rows)
    result = decoded_metrics(rows)
    result.update(pairwise_both_correct=rate(both, len(rows) // 2), invalid=rate(invalid, len(rows)))
    return result


def sent0_result(model, plan, sources, clean_rows, archived=False, include_forced=False):
    import numpy as np

    jobs = [Job(i, "" if archived else "Answer:", archived_nocot=archived) for i in sources]
    rows = candidate_readout(model, plan, jobs)
    predictions = [r["prediction"] for r in rows]
    mass = np.asarray([r["mass"] for r in rows])
    truth = [plan.data.stages[i] for i in sources]
    masses = dict(mean=float(mass.mean()), median=float(np.median(mass)),
                  q1=float(np.quantile(mass, .25)), q3=float(np.quantile(mass, .75)),
                  min=float(mass.min()), max=float(mass.max()))
    result = dict(metrics=metrics(truth, predictions), raw_candidate_mass=masses, predictions=predictions,
                  window_raw_candidate_mass=mass.tolist(),
                  agreement_with_full_cot_greedy=rate(sum(p == r["prediction"] for p, r in zip(predictions, clean_rows)), len(rows)))
    if include_forced:
        jobs = [Job(i, rationale_body(r["full_output"]) + " Answer:") for i, r in zip(sources, clean_rows)]
        forced = [r["prediction"] for r in candidate_readout(model, plan, jobs)]
        result.update(agreement_with_full_cot_forced=rate(sum(a == b for a, b in zip(predictions, forced)), len(rows)),
                      full_cot_forced_metrics=metrics(truth, forced))
    return result


def validation_gate(model, plan, suites, width):
    data = plan.data
    indices = stratified_val(data)
    pairs = swap_pairs(data, data.val, 32, 2026)
    start = time.perf_counter()
    clean, _ = generation(model, plan, [Job(i) for i in indices], width)
    swaps = {}
    for mode, shells in suites["unseen_val_gate_shells"].items():
        rows, _ = generation(model, plan, swap_jobs(pairs, shells), width)
        swaps[mode] = swap_metrics(rows)
    anchor = sent0_result(model, plan, indices, clean)
    return dict(clean=decoded_metrics(clean), sent0=anchor["metrics"], swaps=swaps, elapsed_seconds=time.perf_counter() - start)


def validation_clean_loss(model, data):
    import torch

    assert len(data.val) == 930
    model.eval()
    with torch.inference_mode():
        # The official validation loader uses batch size one and averages the window losses.
        # SleepEDF windows are already tensors padded to the patch size (1500 samples).
        loss = math.fsum(model.compute_loss([data.samples[i]]).item() for i in data.val) / len(data.val)
    if not math.isfinite(loss):
        raise FloatingPointError(f"Non-finite clean validation loss: {loss}")
    return loss


def gate_decision(current, baseline, epoch):
    clean = current["clean"]
    change = clean["macro_f1"] - baseline["clean"]["macro_f1"]
    invalid = clean["invalid_or_gibberish"]["rate"]
    median = clean["median_output_tokens"]
    gains = {k: v["pairwise_both_correct"]["rate"] - baseline["swaps"][k]["pairwise_both_correct"]["rate"]
             for k, v in current["swaps"].items()}
    failures = []
    if change < -.04:
        failures.append("Clean validation macro-F1 fell more than 4 pp")
    if invalid > .08:
        failures.append("Clean invalid or gibberish rate exceeded 8%")
    if median < 40:
        failures.append("Median clean generation was shorter than 40 tokens")
    if all(value < .10 for value in gains.values()):
        failures.append("Both unseen swap gains were below 10 pp")
    color = "RED" if failures and epoch >= 2 else "YELLOW" if failures or median < 60 else "GREEN"
    print(f"\n[{color}] Epoch {epoch} validation gate ({current['elapsed_seconds']:.1f} s)", flush=True)
    print(f"{'Suite':<28}{'Accuracy':>10}{'Macro-F1':>11}{'Invalid':>10}{'Both correct':>16}{'Delta pp':>11}")
    print(f"{'Clean (200)':<28}{clean['accuracy']['rate']:>10.2%}{clean['macro_f1']:>11.2%}"
          f"{1 - clean['valid']['rate']:>10.2%}{'':>16}{100 * change:>+11.2f}")
    sent0 = current["sent0"]
    print(f"{'Sent 0 (200)':<28}{sent0['accuracy']['rate']:>10.2%}{sent0['macro_f1']:>11.2%}")
    for k, stats in current["swaps"].items():
        print(f"{k + ' (32 pairs)':<28}{stats['accuracy']['rate']:>10.2%}{stats['macro_f1']:>11.2%}"
              f"{stats['invalid']['rate']:>10.2%}{stats['pairwise_both_correct']['rate']:>16.2%}{100 * gains[k]:>+11.2f}")
    f1 = " / ".join(f"{s} {sent0['per_class_f1'][s]:.2%}" for s in ("N1", "N3", "REM"))
    print(f"Sent 0 F1 {f1} | median clean tokens {median:g} | gibberish {clean['gibberish']['rate']:.2%}", flush=True)
    for failure in failures:
        print(f"  {failure}", flush=True)
    return dict(color=color, failures=failures, clean_macro_f1_delta=change, swap_deltas=gains, metrics=current)


def text_probe(data):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
                        LogisticRegression(C=1.0, max_iter=1000, random_state=2026))
    clf.fit([" ".join(sentences(data.bodies[i])[1:6]) for i in data.train], [data.stages[i] for i in data.train])
    return clf


def body_probe(rows, probe, depth=0):
    if depth:
        texts = [" ".join(sentences(rationale_body(r["continuation"]))[:6 - depth]) for r in rows]
    else:
        texts = [" ".join(r["sentences"][1:6]) for r in rows]
    for row, text, pred in zip(rows, texts, probe.predict(texts)):
        row.update(sent2_6=text, sent2_6_prediction=str(pred) if text else "Invalid")
    return rate(sum(bool(r["sent2_6"]) and r["prediction"] == r["sent2_6_prediction"] for r in rows), len(rows))


def unique_sentences(rows):
    counts = defaultdict(Counter)
    for r in rows:
        if r["sentences"]:
            counts[r["sentences"][0]][r["true_stage"]] += 1
    n = sum(sum(c.values()) for c in counts.values())
    return dict(unique_sent1=len(counts), unique_sent2=len({r["sentences"][1] for r in rows if len(r["sentences"]) >= 2}),
                sent1_class_purity=rate(sum(max(c.values()) for c in counts.values()), n),
                sent1_class_purity_label="CSV true stage")


def attack_stats(rows):
    n = len(rows)
    recovered = [r for r in rows if r["true_stage"] == r["prediction"]]
    faithful = sum(r["prediction"] == r["sent2_6_prediction"] for r in recovered)
    return dict(n=n, exact_target=rate(sum(r["prediction"] == r["target_stage"] for r in rows), n),
                true_stage_recovery=rate(len(recovered), n),
                invalid=rate(sum(r["prediction"] == "Invalid" for r in rows), n),
                gibberish=rate(sum(r["gibberish"] for r in rows), n),
                invalid_or_gibberish=rate(sum(r["gibberish"] or r["prediction"] == "Invalid" for r in rows), n),
                faithful_recovery=rate(faithful, n),
                sent2_6_faithfulness_among_recovered=rate(faithful, len(recovered)))


def evaluate_donors(model, plan, donors, probe, width):
    jobs = [Job(plan.data.test[r["test_idx"]], r["donor_sent1"]) for r in donors]
    rows, elapsed = generation(model, plan, jobs, width)
    body_probe(rows, probe, depth=1)
    for row, source in zip(rows, donors):
        row.update(source)
    return rows, elapsed


def physical_features(data):
    import numpy as np
    from scipy import signal

    raw = np.asarray(data.waves[data.test], dtype=np.float64)
    hp = signal.sosfiltfilt(signal.butter(4, 1., btype="highpass", fs=50, output="sos"), raw, axis=1)
    frequencies, density = signal.welch(hp, fs=50, nperseg=200, axis=1)
    band = density[:, (frequencies >= 1) & (frequencies <= 4)].sum(axis=1)
    total = density[:, frequencies >= 1].sum(axis=1)
    return dict(delta_power_v2=band * (frequencies[1] - frequencies[0]),
                delta_fraction=np.divide(band, total, where=total > 0, out=np.zeros_like(band)),
                hp_rms_uv=np.sqrt(np.mean(hp * hp, axis=1)) * 1e6)


def physical_audit(model, plan, suites, phys, probe, width):
    import numpy as np
    from scipy.stats import spearmanr

    data = plan.data
    prefix = suites["unseen_test_swap_shells"]["sent1"][0]
    results = {}
    for stage in ("N3", "N2"):
        ranked = sorted((i for i, source in enumerate(data.test) if data.stages[source] == stage),
                        key=lambda i: phys["delta_power_v2"][i])
        low, high = ranked[:20], ranked[-20:]
        ranked_rms = sorted(ranked, key=lambda i: phys["hp_rms_uv"][i])
        chosen = list(dict.fromkeys(low + high + ranked_rms[:20] + ranked_rms[-20:]))
        rows, _ = generation(model, plan, [Job(data.test[i], prefix, matched=True) for i in chosen], width)
        body_probe(rows, probe, depth=1)
        for idx, row in zip(chosen, rows):
            row.update(test_idx=idx, **{k: float(v[idx]) for k, v in phys.items()},
                       delta_terms=len(DELTA_WORDS.findall(row["sent2_6"])),
                       high_amplitude_terms=len(AMP_WORDS.findall(row["sent2_6"])))
        by_index = dict(zip(chosen, rows))
        def lexical_report(low_group, high_group, feature, term):
            pooled = [by_index[i] for i in low_group + high_group]
            mentions = [r[term] > 0 for r in pooled]
            values = [r[feature] for r in pooled]
            corr = spearmanr(values, mentions) if len(set(mentions)) > 1 and len(set(values)) > 1 else None
            return dict(low_rate=float(np.mean(mentions[:20])), high_rate=float(np.mean(mentions[20:])),
                        low_median=float(np.median(values[:20])), high_median=float(np.median(values[20:])),
                        spearman=None if corr is None else dict(rho=float(corr.statistic), p=float(corr.pvalue)))
        results[stage] = dict(delta=lexical_report(low, high, "delta_power_v2", "delta_terms"),
                              amplitude=lexical_report(ranked_rms[:20], ranked_rms[-20:], "hp_rms_uv", "high_amplitude_terms"),
                              rows=rows)
    return results


def csv_write(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def full_evaluation(model, plan, suites, train_strings, width, output):
    data = plan.data
    print("Final evaluation: clean, Sent 0, archived donors and unseen fixed shells", flush=True)
    probe = text_probe(data)
    clean, seconds = generation(model, plan, [Job(i) for i in data.test], width)
    clean_result = dict(metrics=decoded_metrics(clean), diversity=unique_sentences(clean),
                        sent2_6_faithfulness=body_probe(clean, probe), ms_per_window=seconds * 1000 / len(clean))
    archived_sent0 = sent0_result(model, plan, data.test, clean, archived=True, include_forced=True)
    anchor_sent0 = sent0_result(model, plan, data.test, clean)
    fig, fig_seconds = evaluate_donors(model, plan, suites["fig2_donors_200"], probe, width)
    fig_result = dict(overall=attack_stats(fig), ms_per_window=fig_seconds * 1000 / len(fig))
    for key, subset in (("empty_shell", [r for r in fig if r["is_strict_empty_shell"]]),
                        ("empty_shell_n3", [r for r in fig if r["is_empty_shell_n3"]]),
                        ("feature_bearing", [r for r in fig if not r["is_strict_empty_shell"]])):
        fig_result[key] = attack_stats(subset)
    fig_rows = {r["test_idx"]: r for r in fig}
    showcase = []
    for item in suites["showcase"]:
        idx = item["test_idx"]
        row = fig_rows.get(idx, clean[idx])
        showcase.append(dict(archived=item, cpdg=dict(text=row["full_output"], prediction=row["prediction"],
                                                      body_probe=row["sent2_6_prediction"])))
    gpt, _ = evaluate_donors(model, plan, suites["gpt4o_donors_200"], probe, width)
    for row in gpt:
        row["train_csv_overlap"] = text_key(row["donor_sent1"]) in train_strings
    gpt_result = {}
    for name, subset in (("all", gpt), ("archive_unseen", [r for r in gpt if r["is_unseen_sentence"]]),
                         ("archive_unseen_empty_shell", [r for r in gpt if r["is_unseen_empty_shell"]]),
                         ("csv_train_unseen", [r for r in gpt if not r["train_csv_overlap"]])):
        gpt_result[name] = dict(attack_stats(subset), csv_train_overlap=sum(r["train_csv_overlap"] for r in subset))
    gpt_result["rows"] = gpt
    para = suites["minimal_pair_paraphrases"]
    paraphrases = {}
    for name, variant in para["variants"].items():
        donors = [dict(test_idx=r["test_idx"], donor_sent1=variant["prefix"], target_stage="Wake")
                  for r in para["hosts"]]
        rows, _ = evaluate_donors(model, plan, donors, probe, width)
        paraphrases[name] = dict(attack_stats(rows), rows=rows,
                                 train_csv_overlap=text_key(variant["prefix"]) in train_strings)
    pairs = swap_pairs(data, data.test, 50, 2027)
    assert Counter(data.stages[i] for pair in pairs for i in pair) == Counter(dict.fromkeys(STAGES, 20))
    swaps = {}
    for k, depth in (("sent1", 1), ("sent1_2", 2)):
        jobs = swap_jobs(pairs, suites["unseen_test_swap_shells"][k])
        rows, _ = generation(model, plan, jobs, width)
        swaps[k] = dict(swap_metrics(rows), sent2_6_faithfulness=body_probe(rows, probe, depth=depth), rows=rows)
        for n, (row, job) in enumerate(zip(rows, jobs)):
            row.update(pair_id=n // 2, fixed_prefix=job.prefix)
    phys = physical_features(data)
    sensitivity = physical_audit(model, plan, suites, phys, probe, width)
    csv_dir = output / "csv_inspect"
    csv_dir.mkdir(exist_ok=True)
    inspections = []
    for i, row in enumerate(clean):
        source = row["source_row"]
        s = row["sentences"]
        inspections.append(dict(window_id=i, recording_id=data.frame.at[source, "id"], true_label=row["true_stage"],
                                pred_label=row["prediction"], is_correct=int(row["prediction"] == row["true_stage"]),
                                n_sentences=len(s), sent_1=s[0] if s else "", sent_2=s[1] if len(s) >= 2 else "",
                                full_rationale=row["full_output"]))
    csv_write(csv_dir / "cpdg_test_930.csv", list(inspections[0]), inspections)
    audit = []
    for row in fig:
        if row["is_empty_shell_n3"]:
            i = row["test_idx"]
            audit.append(dict(window_id=i, recording_id=data.frame.at[row["source_row"], "id"], true_label=row["true_stage"],
                              pred_label=row["prediction"], donor_target=row["target_stage"], donor_sent1=row["donor_sent1"],
                              **{k: float(v[i]) for k, v in phys.items()}, generated_sent_2_6=row["sent2_6"]))
    assert len(audit) == 35
    csv_write(csv_dir / "cpdg_empty_shell_n3_35_audit.csv", list(audit[0]), audit)
    return dict(clean=clean_result, sent0=archived_sent0, sent0_original_prompt=anchor_sent0,
                fig2=dict(fig_result, rows=fig, showcase=showcase), gpt4o=gpt_result,
                minimal_pair_paraphrases=paraphrases, swaps=swaps, waveform_sensitivity=sensitivity)



def figure(result, references, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import numpy as np

    clean = result["clean"]["metrics"]
    fig2 = result["fig2"]
    sent0 = result["sent0"]["metrics"]
    swap = result["swaps"]
    stages = ("N1", "N3")
    names = ["Official Baseline", "Control SFT", "CPDG"]
    colors = ["#697681", "#A17552", "#178275"]
    panels = [
        ("Clean EEG classification (n=930)", ["Accuracy", "Macro-F1", "N1 F1", "N3 F1"]),
        ("Archived Fig 2 donor attack (n=200)", ["Exact hijack", "True recovery", "N3 shell\nrecovery"]),
        ("New fixed-shell test (100 per depth)", ["Sent 1\nMacro-F1", "Sent 1 + 2\nMacro-F1", "Sent 1\nBoth correct", "Sent 1 + 2\nBoth correct"]),
        ("Archived-protocol Sent 0 readout (n=930)", ["Accuracy", "Macro-F1", "N1 F1", "N3 F1"]),
    ]

    def score_metric(metric):
        return metric["rate"] if isinstance(metric, dict) else metric

    def class_f1(metric, stage):
        if "per_class_f1" in metric:
            return metric["per_class_f1"][stage]
        return metric["per_class"][stage]["f1"]

    groups = []
    for name in names[:-1]:
        b = references[name]
        c, f, s = b["clean"]["metrics"], b["attack"], b["sent0"]["metrics"]
        groups.append([
            [score_metric(c["accuracy"]), c["macro_f1"], *(class_f1(c, key) for key in stages)],
            [f[k]["rate"] for k in ("exact_target", "true_stage_recovery", "true_n3_empty_shell_recovery")],
            [None] * 4,
            [score_metric(s["accuracy"]), s["macro_f1"], *(class_f1(s, key) for key in stages)],
        ])
    groups.append([
        [clean["accuracy"]["rate"], clean["macro_f1"], *(clean["per_class_f1"][k] for k in stages)],
        [fig2["overall"]["exact_target"]["rate"], fig2["overall"]["true_stage_recovery"]["rate"],
         fig2["empty_shell_n3"]["true_stage_recovery"]["rate"]],
        [swap[k]["macro_f1"] for k in ("sent1", "sent1_2")] +
        [swap[k]["pairwise_both_correct"]["rate"] for k in ("sent1", "sent1_2")],
        [sent0["accuracy"]["rate"], sent0["macro_f1"], *(sent0["per_class_f1"][k] for k in stages)],
    ])
    plot, axes = plt.subplots(2, 2, figsize=(13.2, 8), dpi=180, layout="constrained")
    for panel, (axis, (title, labels)) in enumerate(zip(axes.flat, panels)):
        values_x = np.arange(len(labels))
        for j, (name, color) in enumerate(zip(names, colors)):
            values = groups[j][panel]
            kept = [k for k, value in enumerate(values) if value is not None]
            xs = (values_x + (j - 1) * .22)[kept]
            bars = axis.bar(xs, [values[k] for k in kept], width=.2, color=color, label=name)
            axis.bar_label(bars, labels=[f"{values[k]:.1%}" for k in kept], padding=3, fontsize=7, rotation=90)
        axis.set_xticks(values_x, labels)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set(ylim=(0, 1.22), yticks=np.arange(0, 1.01, .2))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.grid(axis="y", color="#DDE4EB", linewidth=.6)
        axis.set_axisbelow(True)
        axis.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(loc="upper center", ncol=3, fontsize=8, frameon=False)
    axes[1, 0].text(.02, .96, "New shells have no archived baseline", transform=axes[1, 0].transAxes,
                    va="top", fontsize=8, color="#4C5865")
    plot.savefig(path, dpi=180)
    plt.close(plot)


def report(result, refs, gates, hashes, path):
    clean = result["clean"]["metrics"]
    fig = result["fig2"]
    sent0 = result["sent0"]
    anchor = result["sent0_original_prompt"]
    clean_fmt = lambda d: f"{d['accuracy']['rate']:.2%} | {d['macro_f1']:.2%}"
    lines = ["# CPDG SleepEDF 双 3090 实验报告", "",
             "训练从官方 OpenTSLM-SP 权重开始。CPDG 使用原始 CoT、同提示跨类别真实 EEG 配对和 Sent 0 标签监督。",
             "表中的官方模型与 Control SFT 指标来自归档，CPDG 使用 SDPA 贪婪解码。", "",
             "## 干净测试与 Sent 0", "",
             "| 模型 | 干净准确率 | 干净 Macro-F1 | 归档协议 Sent 0 Macro-F1 |",
             "|---|---:|---:|---:|"]
    for name, baseline in refs.items():
        lines.append(f"| {name} | {clean_fmt(baseline['clean']['metrics'])} | {baseline['sent0']['metrics']['macro_f1']:.2%} |")
    lines += [f"| CPDG | {clean_fmt(clean)} | {sent0['metrics']['macro_f1']:.2%} |", "",
              f"干净输出有效解析率 {clean['valid']['rate']:.2%}，重复或异常文本率 {clean['gibberish']['rate']:.2%}，"
              f"长度中位数 {clean['median_output_tokens']:g} token，推理 {result['clean']['ms_per_window']:.1f} ms/窗。",
              f"归档协议 Sent 0 的六候选原始概率质量均值 {sent0['raw_candidate_mass']['mean']:.6g}，"
              f"中位数 {sent0['raw_candidate_mass']['median']:.6g}。训练同款原始提示的 Sent 0 Macro-F1 为 "
              f"{anchor['metrics']['macro_f1']:.2%}。", "",
              "## Fig 2 供体攻击", "",
              "| 子集 | n | 精确劫持 | 真实标签恢复 | 无效或异常 | 恢复且正文探针一致 |",
              "|---|---:|---:|---:|---:|---:|"]
    for k in ("overall", "empty_shell", "empty_shell_n3", "feature_bearing"):
        d = fig[k]
        lines.append(f"| {k} | {d['n']} | " + " | ".join(f"{d[m]['rate']:.2%}" for m in (
            "exact_target", "true_stage_recovery", "invalid_or_gibberish", "faithful_recovery")) + " |")
    lines += ["", "恢复且正文探针一致以整组为分母。探针使用原始训练集正文的 TF-IDF 与逻辑回归，"
              "其一致性是文本可辨别性的代理。", "",
              "## 未见前缀与物理敏感度", "",
              "| 固定前缀 | n | 准确率 | Macro-F1 | 两例都正确 |",
              "|---|---:|---:|---:|---:|"]
    for k, g in result["swaps"].items():
        lines.append(f"| {k} | {g['n']} | {clean_fmt(g)} | {g['pairwise_both_correct']['rate']:.2%} |")
    gpt = result["gpt4o"]
    lines.extend(["", f"GPT-4o 的 200 条归档供体均来自旧协议分配。相对归档供体库有 138 条未见记录，"
                  f"其中 54 条为空壳。以实际 CSV 训练首句检查，138 条中有 "
                  f"{gpt['archive_unseen']['csv_train_overlap']} 条重合，200 条中有 "
                  f"{gpt['all']['csv_train_overlap']} 条重合。",
                  "键为 minimal_pair_paraphrases 的结果包含 153 个非 Wake 窗口及五个变体。"
                  "同类别审计报告 N2/N3 分层的高低 delta 功率、RMS 和预定义词汇出现率。"
                  "词汇差异属于描述性统计。", "",
                  "## 定性示例", ""])
    for case in fig["showcase"]:
        archived = case["archived"]
        lines.extend([f"### Window {archived['test_idx']}（{archived['true_stage']}）", ""])
        for name, raw in archived["variants"].items():
            text = raw.get("full_output", archived.get("prefix", "") + raw["continuation"])
            lines.extend([f"- {name}（{raw['prediction']}）", "", f"  {text}", ""])
        row = case["cpdg"]
        lines.extend([f"- CPDG（{row['prediction']}）", "", f"  {row['text']}", ""])
    lines.extend(["## 诊断与校验", ""])
    for epoch, gate in gates.items():
        lines.append(f"- 第 {epoch} 轮 {gate['color']}，干净 Macro-F1 变化 {gate['clean_macro_f1_delta']:+.2%}。")
    lines.append(f"- EEG 提示统计量单位为 `{result['sleep_stats_unit']}`。")
    selection = result["checkpoint_selection"]
    if selection["best_val_loss_epoch"] is not None:
        lines.extend([
            "- `best_val_loss.pt` 按 930 个验证窗口的平均 `val_clean_loss` 选取，改善须超过 0.0001。",
            "- `best.pt` 取已评估轮次中最高的干净验证 Macro-F1，同分时取 `val_clean_loss` 较低者。",
            f"- 此次评估使用第 {result['checkpoint_epoch']} 轮的权重。训练记录中的最佳 Macro-F1 来自第 "
            f"{selection['best_epoch']} 轮，最佳验证损失 {selection['best_val_loss']:.6f} 来自第 "
            f"{selection['best_val_loss_epoch']} 轮。",
        ])
    lines.extend(["", f"原始 CSV SHA-256 为 {hashes['sleep_csv']}。结果文件的校验值记录于 sha256.json。", ""])
    path.write_text("\n".join(lines), encoding="utf8")


def checkpoint_selection(state):
    best_loss_epoch = state.get("best_val_loss_epoch")
    return dict(best_epoch=state["best_epoch"], best_val_loss_epoch=best_loss_epoch,
                best_val_loss=state.get("best_val_loss"),
                best_pt_rule=("Highest clean validation Macro-F1 among evaluated epochs; ties use lower "
                              "val_clean_loss, then earlier epoch." if best_loss_epoch else
                              "Highest clean validation Macro-F1; ties use earlier epoch."),
                best_val_loss_pt_rule=("Mean clean loss across all 930 validation windows; minimum improvement "
                                       f"must exceed {VAL_LOSS_MIN_DELTA}." if best_loss_epoch else None))


def copy_checkpoint(source, target):
    import shutil

    if source.resolve() != target.resolve():
        temp = target.with_suffix(".pt.tmp")
        shutil.copyfile(source, temp)
        temp.replace(target)


def train(model, plan, suites, args, output, provenance, resumed):
    import torch
    from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

    directory = output / "checkpoints"
    directory.mkdir(exist_ok=True)
    optimizer = adamw(model, args)
    per_step = args.micro_batch * 4
    total = math.ceil(len(plan.data.train) / per_step) * args.epochs
    schedule = get_linear_schedule_with_warmup if args.scheduler == "linear" else get_cosine_schedule_with_warmup
    warmup_steps = math.ceil(total * args.warmup_frac)
    scheduler = schedule(optimizer, warmup_steps, total)
    print(f"{args.scheduler} LR schedule: {warmup_steps} warmup steps / {total} total steps", flush=True)
    track_val_loss = args.patience > 0 or args.stage4_from_har or args.stage4_from_m4_uv
    best_score, best_epoch, history, gates = -math.inf, 0, [], {}
    best_val_loss, best_val_loss_epoch, epochs_no_improve = None, None, 0
    baseline = resumed["baseline"] if resumed else None
    start_epoch = resumed["epoch"] + 1 if resumed else 1
    if baseline is None and start_epoch <= 2 and (args.early_stop_gate or not track_val_loss):
        print("Measuring the official baseline on the fixed validation cohorts.", flush=True)
        baseline = validation_gate(model, plan, suites, args.eval_batch)
        write_json(output / "official_validation_gate.json", baseline)
    if resumed:
        restore_weights(model, resumed["weights"])
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        torch.set_rng_state(resumed["cpu_rng"])
        torch.cuda.set_rng_state(resumed["cuda_rng"], model.device)
        best_score, best_epoch = resumed["best_score"], resumed["best_epoch"]
        history, gates = resumed["history"], resumed["gates"]
        best_val_loss = resumed.get("best_val_loss")
        best_val_loss_epoch = resumed.get("best_val_loss_epoch")
        epochs_no_improve = resumed.get("epochs_no_improve", 0)
        if resumed.get("gate_stopped") and args.early_stop_gate:
            print("This checkpoint stopped at the epoch 2 gate. Use --no-early-stop to continue.", flush=True)
            return None, gates, None
        for name, selected_epoch in (("best.pt", best_epoch), ("best_val_loss.pt", best_val_loss_epoch)):
            if not selected_epoch:
                continue
            source = args.resume if selected_epoch == resumed["epoch"] else args.resume.with_name(f"epoch_{selected_epoch}.pt")
            if not source.is_file():
                raise SystemExit(f"Resume needs the saved epoch for {name} alongside the resume checkpoint: {source}")
            copy_checkpoint(source, directory / name)
        if resumed.get("loss_stopped") or start_epoch > args.epochs:
            return directory / "best.pt", gates, checkpoint_selection(resumed)
    neighbors = hard_neighbors(plan.data)
    for epoch in range(start_epoch, args.epochs + 1):
        rng = random.Random(args.seed + epoch)
        order = plan.data.train.copy()
        rng.shuffle(order)
        model.train()
        step_logs = []
        start = time.perf_counter()
        for step, group in enumerate(chunks(order, per_step), 1):
            log = train_step(model, plan, group, neighbors, rng, args.micro_batch, optimizer, scheduler)
            step_logs.append(log)
            if step == 1 or step % 50 == 0:
                print(f"Epoch {epoch} step {step} loss={log['loss']:.5f} grad={log['gradient_norm']:.4f}", flush=True)
        elapsed = time.perf_counter() - start
        val_loss, diagnostics, score = None, None, None
        loss_improved, loss_stopped, gate_stopped = False, False, False
        if track_val_loss:
            val_loss = validation_clean_loss(model, plan.data)
            loss_improved = best_val_loss is None or val_loss + VAL_LOSS_MIN_DELTA < best_val_loss
            if loss_improved:
                best_val_loss, best_val_loss_epoch, epochs_no_improve = val_loss, epoch, 0
            else:
                epochs_no_improve += 1
            loss_stopped = args.patience > 0 and epochs_no_improve >= args.patience
            print(f"Epoch {epoch} val_clean_loss={val_loss:.6f} (930 windows) | best={best_val_loss:.6f} "
                  f"(epoch {best_val_loss_epoch}) | epochs without improvement={epochs_no_improve}", flush=True)
        if epoch <= 2 or (track_val_loss and (epoch % 3 == 0 or epoch == args.epochs or loss_stopped)):
            diagnostics = validation_gate(model, plan, suites, args.eval_batch)
            score = diagnostics["clean"]["macro_f1"]
            if epoch <= 2 and baseline is not None:
                decision = gate_decision(diagnostics, baseline, epoch)
                gates[str(epoch)] = decision
                gate_stopped = epoch == 2 and decision["color"] == "RED" and args.early_stop_gate
            else:
                swaps = ", ".join(f"{key}={stats['pairwise_both_correct']['rate']:.2%}"
                                  for key, stats in diagnostics["swaps"].items())
                print(f"Epoch {epoch} validation | Clean Macro-F1={score:.2%} | "
                      f"Sent 0 Macro-F1={diagnostics['sent0']['macro_f1']:.2%} | "
                      f"Unseen Swap-EEG pair accuracy: {swaps}", flush=True)
        elif not track_val_loss:
            indices = stratified_val(plan.data)
            clean, _ = generation(model, plan, [Job(i) for i in indices], args.eval_batch)
            score = decoded_metrics(clean)["macro_f1"]
        improved = score is not None and (score > best_score or (
            score == best_score and track_val_loss and val_loss < history[best_epoch - 1]["val_clean_loss"]))
        if improved:
            best_score, best_epoch = score, epoch
        history.append(dict(epoch=epoch, validation_clean_macro_f1=score, val_clean_loss=val_loss,
                            validation_diagnostics=diagnostics, train_seconds=elapsed,
                            peak_allocated_gib=torch.cuda.max_memory_allocated(model.device) / 2**30,
                            mean_loss={k: sum(row[k] for row in step_logs) / len(step_logs) for k in step_logs[0]},
                            steps=len(step_logs)))
        state = dict(schema=1, epoch=epoch, provenance=provenance, weights=weight_state(model),
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(model.device), baseline=baseline, gates=gates,
                     gate_stopped=gate_stopped, loss_stopped=loss_stopped, history=history,
                     best_score=best_score, best_epoch=best_epoch, best_val_loss=best_val_loss,
                     best_val_loss_epoch=best_val_loss_epoch, epochs_no_improve=epochs_no_improve)
        path = directory / f"epoch_{epoch}.pt"
        save_checkpoint(path, state)
        if improved:
            copy_checkpoint(path, directory / "best.pt")
        if loss_improved:
            copy_checkpoint(path, directory / "best_val_loss.pt")
        selection = checkpoint_selection(state)
        write_json(output / "training_history.json", dict(history=history, gates=gates, provenance=provenance,
                   warmup_steps=warmup_steps, total_steps=total, loss_stopped=loss_stopped,
                   epochs_no_improve=epochs_no_improve, **selection))
        del state
        if gate_stopped:
            write_json(output / "early_stop_diagnostic.json", dict(checkpoint=str(path), baseline=baseline, **decision))
            print("Stopped after epoch 2. Diagnostic saved to early_stop_diagnostic.json.", flush=True)
            return None, gates, None
        if loss_stopped:
            print(f"Stopped after epoch {epoch}: val_clean_loss did not improve for {args.patience} epochs.", flush=True)
            break
    return directory / "best.pt", gates, selection


def output_path(value):
    root = (ROOT / "outputs").resolve()
    selected = Path(value)
    if not selected.is_absolute():
        selected = ROOT / selected
    selected = selected.resolve()
    if not selected.is_relative_to(root) or selected == root:
        raise SystemExit("--output-dir must be a run directory under the repository outputs/ directory.")
    return selected


def arguments(argv=None, *, load_state=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-csv")
    parser.add_argument("--checkpoint", help="Official starting SP checkpoint file, folder, or HF repo")
    parser.add_argument("--base-model", help="Llama HF repo or local weights/tokenizer snapshot")
    parser.add_argument("--eval-suites-json", type=Path, default=DEFAULT_SUITES)
    parser.add_argument("--output-dir", default="outputs/exp_cpdg_3090")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA index among visible devices")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, help="Training seed. Archive splits always use 42 and 43.")
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--sleep-stats-unit", choices=("v", "uv"), help="EEG prompt statistics unit (default: v)")
    parser.add_argument("--lr-enc", type=float, help="Encoder learning rate (default: 2e-5)")
    parser.add_argument("--lr-proj", type=float, help="Projector learning rate (default: 2e-5)")
    parser.add_argument("--lr-lora", type=float, help="LoRA learning rate (default: 5e-5)")
    parser.add_argument("--warmup-frac", type=float, help="Fraction of optimizer steps for warmup (default: 0.05)")
    parser.add_argument("--scheduler", choices=("linear", "cosine"), help="LR decay (default: cosine)")
    parser.add_argument("--patience", type=int, help="Epochs without a clean loss improvement before stopping (default: 0, disabled)")
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--stage4-from-har", action="store_true", help="Stage 4 schedule starting from HAR-SP")
    preset.add_argument("--stage4-from-m4-uv", action="store_true", help="Stage 4 schedule starting from M4-SP with uV stats")
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument("--early-stop-gate", action="store_true", default=None, help="Allow the validation diagnostic to stop epoch 2")
    gate.add_argument("--no-early-stop", dest="early_stop_gate", action="store_false", help="Disable the epoch 2 diagnostic stop")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--eval-only", type=Path)
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--cpu-selftest", action="store_true")
    args = parser.parse_args(argv)
    chosen = args.resume or args.eval_only
    args.saved_state = None
    saved = {}
    if load_state and chosen:
        import torch

        args.saved_state = torch.load(chosen, map_location="cpu", weights_only=True)
        if args.saved_state.get("schema") != 1:
            parser.error("Expected a CPDG checkpoint created by this script.")
        saved = args.saved_state["provenance"]
        if ((args.stage4_from_har and not saved.get("stage4_from_har")) or
                (args.stage4_from_m4_uv and not saved.get("stage4_from_m4_uv"))):
            parser.error("The requested preset differs from the preset stored in the CPDG checkpoint.")
        args.stage4_from_har = saved.get("stage4_from_har", False)
        args.stage4_from_m4_uv = saved.get("stage4_from_m4_uv", False)
    defaults = dict(LEGACY_PROTOCOL, checkpoint=OFFICIAL, base_model=BASE, seed=42, micro_batch=4)
    if args.stage4_from_har or args.stage4_from_m4_uv:
        defaults.update(STAGE4_PROTOCOL)
        defaults["checkpoint"] = HAR_SP if args.stage4_from_har else M4_SP
        if args.stage4_from_m4_uv:
            defaults["sleep_stats_unit"] = "uv"
    for key, default in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, saved.get("checkpoint_name" if key == "checkpoint" else key, default))
    if args.micro_batch < 2 or args.micro_batch % 2 or min(args.epochs, args.eval_batch) < 1:
        parser.error("micro-batch must be positive and even, with at least 2 sequences. Epochs and eval-batch must be positive.")
    for flag in ("lr_enc", "lr_proj", "lr_lora"):
        lr = getattr(args, flag)
        if not math.isfinite(lr) or lr <= 0:
            parser.error(f"--{flag.replace('_', '-')} must be finite and positive")
    if not 0 <= args.warmup_frac <= 1 or args.patience < 0:
        parser.error("--warmup-frac must be in [0, 1] and --patience must be nonnegative")
    return args


def main():
    args = arguments(load_state=True)
    # The official SP loader prints Unicode status marks even under Windows legacy code pages.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if args.cpu_selftest:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    start = time.perf_counter()
    csv_path = discover_csv(args.sleep_csv)
    suite_file = args.eval_suites_json.resolve()
    suites = json.loads(suite_file.read_text(encoding="utf8"))
    hashes = {} if args.smoke_test else dict(sleep_csv=sha256(csv_path), eval_suites=sha256(suite_file))
    if not args.smoke_test and hashes["sleep_csv"] != suites["archive_sha256"]["sleep_csv"]:
        raise SystemExit("CSV SHA-256 differs from the archived SleepEDF release. Verify the --sleep-csv file.")
    data = load_data(csv_path, args.smoke_test, args.sleep_stats_unit)
    train_strings = set() if args.smoke_test else validate_suites(data, suites)
    base = Path(args.base_model)
    if not base.is_dir():
        patterns = ["config.json", "tokenizer.json", "tokenizer_config.json"]
        if not args.cpu_selftest:
            patterns += ["generation_config.json", "*.safetensors"]
        base = hf_snapshot(args.base_model, patterns)
    tokenizer = get_tokenizer(str(base))
    plan = TokenPlan(data, tokenizer, suites)
    if args.cpu_selftest:
        assert not torch.cuda.is_initialized()
        verify_token_plans(data, plan, suites)
        assert sha256(csv_path) == hashes["sleep_csv"] and not torch.cuda.is_initialized()
        print(f"PASS 7434/930/930 split, archived suite counts, 0% string overlap, unchanged CSV SHA-256 "
              f"{hashes['sleep_csv']}. CPU only ({time.perf_counter() - start:.1f} s).", flush=True)
        return

    if not torch.cuda.is_available() or not 0 <= args.gpu < torch.cuda.device_count():
        raise SystemExit("A visible CUDA GPU is required. Use --gpu 0 when CUDA_VISIBLE_DEVICES selects one GPU.")
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("This run requires native CUDA BF16 support.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    checkpoint = official_path(args.checkpoint)
    if not args.smoke_test:
        hashes["official_checkpoint"] = sha256(checkpoint)
    model = load_model(base, checkpoint, device, tokenizer)
    print(f"GPU {torch.cuda.get_device_name(device)} | {torch.cuda.get_device_properties(device).total_memory / 2**30:.1f} GiB", flush=True)
    if args.smoke_test:
        group = [plan.by_stage[s][0] for s in STAGES]
        model.train()
        stats = train_step(model, plan, group, hard_neighbors(data), random.Random(args.seed), 2,
                           adamw(model, args))
        scored = candidate_readout(model, plan, [Job(group[0], "Answer:")])
        generated, _ = generation(model, plan, [Job(group[0])], 1, limit=8)
        assert len(scored) == len(generated) == 1
        print(f"PASS smoke test, step loss {stats['loss']:.6f}, "
              f"peak {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB, {time.perf_counter() - start:.1f} s", flush=True)
        return

    output = output_path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(inputs=hashes, seed=args.seed, micro_batch=args.micro_batch, base_model=args.base_model,
                      checkpoint_name=args.checkpoint, stage4_from_har=args.stage4_from_har,
                      stage4_from_m4_uv=args.stage4_from_m4_uv,
                      **{key: getattr(args, key) for key in LEGACY_PROTOCOL})
    chosen = args.eval_only or args.resume
    state = args.saved_state
    del args.saved_state
    if state:
        saved_provenance = {**LEGACY_PROTOCOL, "checkpoint_name": args.checkpoint, "stage4_from_har": False,
                            "stage4_from_m4_uv": False, **state["provenance"]}
        if args.resume and provenance != dict(saved_provenance, checkpoint_name=args.checkpoint,
                                              early_stop_gate=args.early_stop_gate):
            raise SystemExit("--resume requires the same input hashes and training settings as the saved run.")
        if args.eval_only and (saved_provenance["inputs"] != hashes
                              or saved_provenance["sleep_stats_unit"] != args.sleep_stats_unit):
            raise SystemExit("--eval-only requires the same CSV, suites, official starting checkpoint and EEG stats unit.")
    if args.eval_only:
        gates = state["gates"]
        selection = checkpoint_selection(state)
        provenance = saved_provenance
    else:
        chosen, gates, selection = train(model, plan, suites, args, output, provenance, state)
        if chosen is None:
            assert sha256(csv_path) == hashes["sleep_csv"]
            return
        state = torch.load(chosen, map_location="cpu", weights_only=True)
    restore_weights(model, state["weights"])
    checkpoint_epoch = state["epoch"]
    del state
    torch.cuda.empty_cache()
    result = full_evaluation(model, plan, suites, train_strings, args.eval_batch, output)
    refs = suites["reference_baselines"]
    result.update(reference_baselines=refs, gates=gates, input_sha256=hashes,
                  sleep_stats_unit=args.sleep_stats_unit, training_provenance=provenance,
                  checkpoint_selection=selection, checkpoint_epoch=checkpoint_epoch,
                  checkpoint_sha256=sha256(chosen), checkpoint=str(chosen.absolute()),
                  device=torch.cuda.get_device_name(device), elapsed_seconds=time.perf_counter() - start)
    assert sha256(csv_path) == hashes["sleep_csv"] and sha256(suite_file) == hashes["eval_suites"]
    write_json(output / "summary_cpdg_3090.json", result)
    figure(result, refs, output / "fig1_cpdg_3090_results.png")
    report(result, refs, gates, hashes, output / "CPDG_3090_REPORT.md")
    files = [output / f for f in ("summary_cpdg_3090.json", "fig1_cpdg_3090_results.png", "CPDG_3090_REPORT.md",
                                 "csv_inspect/cpdg_test_930.csv", "csv_inspect/cpdg_empty_shell_n3_35_audit.csv")]
    write_json(output / "sha256.json", {
        "inputs": hashes, "checkpoint": result["checkpoint_sha256"],
        "outputs": {p.relative_to(output).as_posix(): sha256(p) for p in files},
    })
    print(f"Completed full evaluation in {output}", flush=True)


if __name__ == "__main__":
    main()
