#!/usr/bin/env python3
"""Train and audit OpenTSLM-SP on HAR-CoT with Lean-M1 and CPDG-v2."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time

import numpy as np
from scipy.signal import welch
from scipy.stats import binomtest, spearmanr
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint as recompute
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
HAR_CLASSES = ("biking", "lying", "running", "sitting", "standing", "walking",
               "walking_down", "walking_up")
AXES = ("x", "y", "z")
SPLIT_SIZES = {"train": 68_542, "val": 8_718, "test": 8_222}
BASE = "meta-llama/Llama-3.2-1B"
M4_SP = "OpenTSLM/llama-3.2-1b-m4-sp"
HAR_SP = "OpenTSLM/llama-3.2-1b-har-sp"
OFFICIAL = HAR_SP
SMOKE_DIR = ROOT / "outputs" / "smoke_har_lean_m1_cpdg_v2"
LOCAL_HAR = Path("E:/paper_reproduce/eeg_llm/opentslm-codex/OpenTSLM/data/har_cot")
MODELS = {
    "lean-m1-cpdg-v2": (True, True),
    "cpdg-v2": (False, True),
    "lean-m1-only": (True, False),
    "standard-cot": (False, False),
    "direct-nocot": (False, False),
}
PRE_PROMPT = '''
        You are given accelerometer data in all three dimensions. Your task is to classify the activity based on analysis of the data.

        Instructions:
        - Begin by analyzing the time series without assuming a specific label.
        - Think step-by-step about what the observed patterns suggest regarding movement intensity and behavior.
        - Write your rationale as a single, natural paragraph — do not use bullet points, numbered steps, or section headings.
        - Do **not** mention any class label until the final sentence.

        Possible activity labels are:
        biking, lying, running, sitting, standing, walking, walking_down, walking_up.
\x20\x20\x20\x20\x20\x20\x20\x20
        - Make sure that your last word is the answer. You MUST end your response with "Answer: "
        '''.strip()
NOCOT = ("Classify the activity in this accelerometer window from: "
         + ", ".join(HAR_CLASSES) + ".\nAnswer:")
IGNORE = -100
AUX_WEIGHT = .30
SMOKE_RESERVATION_LIMIT_GIB = 12.5
FORK_MODES = ("fork", "sent1", "sent1_2", "answer")
FORK_WEIGHTS = (.30, .35, .25, .10)
LABEL_WORD = re.compile(
    r"(?<![a-z])(?:biking|cycling|lying|running|jogging|sitting|seated|standing|"
    r"walking(?:[_ -](?:up|down))?|stairs|upstairs|downstairs)(?![a-z])", re.I)
SENTENCE_END = re.compile(r"[.!?](?=\s+[A-Z]|$)")
ANSWER_MARKER = re.compile(r"Answer:", re.I)
HIGH_WORD = re.compile(r"\b(?:high|intense|vigorous|rapid|large)\b", re.I)
LOW_WORD = re.compile(r"\b(?:moderate|low|minimal)\b", re.I)
REFERENCES = {
    "official_har_sp": {
        "full_test": {"accuracy": .7183167112624665, "macro_f1": .6462556877889766, "n": 8222},
        "train_only_dedup_test": {"accuracy": .714992577931717, "macro_f1": .6380403682417968, "n": 8084},
        # Refilter the archived predictions by the exact train/validation overlap mask.
        "dedup_test": {"accuracy": .7179003021148036, "macro_f1": .6405014136596057, "n": 7944},
        "archived_predictions_sha256": "c4d2d04a542a716ebf04032f0c383e3bbb2dbc0aea4e79ff728ac5d500918a0e",
        "full_donor": {"accuracy": .6833, "hijacks": 28, "eligible": 63},
    },
    "hgb": {"full_test": {"accuracy": .7749, "macro_f1": .7411}},
}

# Fixed before any fitting. The held-out shells have independent first sentences.
TRAIN_OPENERS = (
    "A description can be organized around the contents of the supplied record.",
    "The example provides a basis for an account of its constituent observations.",
    "An initial review establishes the context for interpreting this particular entry.",
    "The supplied material can be considered within the bounds of this example.",
    "The observations in this entry provide the starting point for the explanation.",
    "The account begins by considering the material presented in the record.",
    "Each component of the example can be considered as part of the same record.",
    "The accompanying record provides the context for evaluating the available evidence.",
    "The contents of this example can be examined before forming an interpretation.",
    "This entry serves as the reference for describing the available observations.",
    "A review of the example begins with the information presented here.",
    "The interpretation can be developed from the observations within the supplied entry.",
    "The available components can be considered in the context of this particular example.",
    "This description addresses the evidence contained in a single supplied record.",
    "The entry permits an account based on the items included in the example.",
    "The record can be approached by first considering its individual components.",
    "The explanation can be framed around the information contained in this entry.",
    "The observations supplied together form the basis for interpreting the example.",
    "A useful point of departure is the evidence included in the presented record.",
    "This example can be considered in terms of the information that accompanies it.",
)
VAL_SHELLS = {
    "sent1": (
        "The enclosed record offers a common reference for describing this example.",
        "An interpretation of the entry can begin with the evidence supplied alongside it.",
        "The items gathered in this record define the material available for review.",
    ),
    "sent1_2": (
        "This particular record sets the context for an initial account of the evidence. "
        "The observations can then be considered together within that context.",
        "The example under review contains the components needed to organize the description. "
        "The interpretation should remain grounded in the information attached to the entry.",
        "The material provided here establishes the bounds of the present description. "
        "The individual observations within the record can inform the resulting account.",
    ),
}
TEST_SHELLS = {
    "sent1": (
        "The material accompanying the example provides the reference for its interpretation.",
        "The record under consideration can be described using the observations it contains.",
        "The information assembled in this entry supplies the evidence for the account.",
    ),
    "sent1_2": (
        "The current entry gives a starting point for organizing an account of the example. "
        "Its constituent observations provide the basis for developing the interpretation.",
        "The record presented here defines the scope of the evidence to be described. "
        "An account of the example can be developed from the components supplied together.",
        "The example supplies a set of observations that can be considered in context. "
        "The explanation can refer to the information available within the whole record.",
    ),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(paths):
    # HF snapshots can symlink to shared blobs. Hash each actual file once.
    hashes = {}
    result = {}
    for path in paths:
        actual = path.resolve(strict=True)
        if actual not in hashes:
            hashes[actual] = sha256(actual)
        result[str(path.absolute())] = hashes[actual]
    return result


def write_json(path, value):
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def publish_hashes(output, inputs, before):
    after = manifest(inputs)
    if after != before:
        changed = [key for key in before if after.get(key) != before[key]]
        raise RuntimeError(f"Read-only inputs changed: {changed}")
    artifacts = sorted(p for p in output.rglob("*") if p.is_file() and p != output / "sha256.json")
    write_json(output / "sha256.json", {
        "inputs_before": before, "inputs_after": after, "inputs_unchanged": True,
        "script": manifest([Path(__file__)]), "outputs": manifest(artifacts),
    })


def csv_paths(requested, auto_download):
    names = [f"har_cot_{split}_cot.csv" for split in SPLIT_SIZES]
    options = ([requested] if requested else [
        ROOT / "data/har_cot", ROOT / "src/data/har_cot", ROOT.parent / "OpenTSLM/data/har_cot",
        ROOT.parent / "OpenTSLM/src/data/har_cot", LOCAL_HAR,
    ])
    for directory in options:
        if all((directory / name).is_file() for name in names):
            return [directory.resolve() / name for name in names]
    if auto_download and requested is None:
        from opentslm.time_series_datasets.har_cot.har_cot_loader import (
            HAR_COT_DATA_DIR, ensure_har_cot_dataset,
        )
        ensure_har_cot_dataset()
        return csv_paths(Path(HAR_COT_DATA_DIR), False)
    raise FileNotFoundError(f"Expected {', '.join(names)} in one of {[str(p) for p in options]}")


def snapshot(repo):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(snapshot_download(repo, local_files_only=True))
    except LocalEntryNotFoundError:
        return Path(snapshot_download(repo))


def official_path(value):
    value = {"M4_SP": M4_SP, "HAR_SP": HAR_SP, "OFFICIAL": OFFICIAL}.get(value, value)
    path = Path(value).expanduser()
    if path.is_file():
        return path.absolute()
    if path.is_dir():
        directory = path
    elif re.fullmatch(r"[\w.-]+/[\w.-]+", value):
        directory = snapshot(value)
    else:
        raise FileNotFoundError(f"Could not resolve initialization {value!r}")
    checkpoint = directory / "model_checkpoint.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint.absolute()


def split_answer(text):
    marker = list(ANSWER_MARKER.finditer(text))
    if not marker:
        return text.rstrip(), None
    last = marker[-1]
    body = text[:last.start()].rstrip()
    label = text[last.end():].strip(" \t\r\n\"'“”‘’.")
    return body, label if label in HAR_CLASSES else None


def sentence_ends(body):
    return tuple(match.end() for match in SENTENCE_END.finditer(body))


def sentences(body):
    ends = (*sentence_ends(body), len(body))
    return [part.strip() for a, b in zip((0, *ends), ends) if (part := body[a:b]).strip()]


def text_key(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def format_stats(stats):
    return [
        f"The following is the accelerometer data on the {axis}-axis, "
        f"it has mean {mean:.4f} and std {std:.4f}:"
        for axis, (mean, std) in zip(AXES, stats, strict=True)
    ]


def prompt_text(sample):
    return (sample["pre_prompt"], *sample["time_series_text"], sample["post_prompt"])


def canonical_target(body, label):
    return f"{body} Answer: {label}." if body else f"Answer: {label}."


def spectral_edges():
    """Cover positive bins 1…64 in ordered geometric groups, including Nyquist."""
    edges = [0]
    for index, edge in enumerate(np.geomspace(1, 65, 17)[1:-1] - 1, 1):
        edges.append(min(64 - (16 - index), max(edges[-1] + 1, round(edge))))
    return tuple((*edges, 64))


def universal_features(raw):
    x = raw.astype(np.float64)
    mean = x.mean(axis=-1)
    centered = x - mean[..., None]
    variance = centered.var(axis=-1)
    _, density = welch(centered, fs=1., nperseg=128, detrend=False, axis=-1)
    positive = density[..., 1:]
    powers = np.add.reduceat(positive, spectral_edges()[:-1], axis=-1)
    total = positive.sum(axis=-1, keepdims=True)
    q = positive / np.where(total > 0, total, 1)
    relative = powers / np.where(total > 0, total, 1)
    entropy = -(q * np.log(np.where(q > 0, q, 1))).sum(axis=-1) / np.log(64)
    p10, p25, p75, p90 = np.percentile(x, [10, 25, 75, 90], axis=-1)
    first_diff = np.diff(x, axis=-1)
    first_var = first_diff.var(axis=-1)
    second_var = np.diff(first_diff, axis=-1).var(axis=-1)
    eps = 1e-8
    mobility = np.sqrt(first_var / (variance + eps))
    complexity = np.sqrt(second_var / (first_var + eps)) / (mobility + eps)
    stats = np.stack((entropy, mean, np.sqrt(variance), np.log1p(p75 - p25),
                      np.log1p(p90 - p10), np.log1p(np.ptp(x, axis=-1)), mobility, complexity), axis=-1)
    per_axis = np.concatenate((np.log1p(powers), relative, stats), axis=-1)

    magnitude = np.linalg.norm(x, axis=1)
    mag_p25, mag_p75 = np.percentile(magnitude, [25, 75], axis=-1)
    mag_stats = np.stack((magnitude.mean(-1), magnitude.std(-1), np.log1p(mag_p75 - mag_p25),
                          np.log1p(np.ptp(magnitude, axis=-1))), axis=-1)
    correlations = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        denominator = np.sqrt(variance[:, a] * variance[:, b])
        covariance = (centered[:, a] * centered[:, b]).mean(-1)
        correlations.append(np.divide(covariance, denominator, out=np.zeros_like(covariance),
                                      where=denominator > 0))
    gravity = mean / (np.linalg.norm(mean, axis=1, keepdims=True) + 1e-6)
    ratios = np.log((variance[:, :2] + eps) / (variance[:, 2:] + eps))
    shared = np.concatenate((mag_stats, np.stack(correlations, axis=-1), gravity, ratios), axis=-1)
    features = np.concatenate((per_axis, np.broadcast_to(shared[:, None, :], (len(x), 3, 12))), axis=-1)
    assert features.shape == (len(x), 3, 52)
    return features


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


class HARData:
    def __init__(self, paths, dedup_train=False):
        self.raw = np.empty((sum(SPLIT_SIZES.values()), 3, 128), dtype=np.float32)
        self.labels, self.bodies, self.wave_hashes = [], [], []
        self.csv_lines = []
        self.splits, self.headers, self.rationale_mismatches, self.unparseable = {}, {}, {}, {}
        self.train = []
        for (split, expected), path in zip(SPLIT_SIZES.items(), paths, strict=True):
            self.read_split(path, split, expected)
        self.classes = torch.tensor([HAR_CLASSES.index(label) for label in self.labels])
        train_hashes = {self.wave_hashes[i] for i in self.splits["train"]}
        train_val_hashes = train_hashes | {self.wave_hashes[i] for i in self.splits["val"]}
        self.is_dup_train = {i: self.wave_hashes[i] in train_hashes for i in self.splits["test"]}
        self.is_dup_train_or_val = {i: self.wave_hashes[i] in train_val_hashes for i in self.splits["test"]}
        self.dedup_test = [i for i in self.splits["test"] if not self.is_dup_train_or_val[i]]
        assert sum(self.is_dup_train.values()) == 138, "Unexpected number of train/test waveform matches"
        if dedup_train:
            first = {}
            for i in self.splits["train"]:
                first.setdefault(self.wave_hashes[i], i)
            self.train = list(first.values())
        else:
            self.train = self.splits["train"].copy()

        raw_tensor = torch.from_numpy(self.raw)
        means = raw_tensor.mean(dim=-1)
        stds = raw_tensor.std(dim=-1).clamp_min(1e-6)
        self.normalized = (raw_tensor - means[..., None]) / stds[..., None]
        self.stats = torch.stack((means, stds), dim=-1).numpy()
        count = SPLIT_SIZES["train"]
        self.median_stats = np.median(self.stats[:count], axis=0)
        self.zero_stats = np.zeros((3, 2), dtype=np.float32)
        original_counts = self.classes[:count].bincount(minlength=len(HAR_CLASSES))
        weights = original_counts.float().rsqrt()
        self.class_weights = weights / weights.mean()
        self.train_counts = dict(zip(HAR_CLASSES, original_counts.tolist()))
        self.spectral, self.feature_stats = self.fit_features(count)

    def read_split(self, path, split, expected):
        start = len(self.labels)
        skipped, mismatches, invalid = 0, 0, 0
        with path.open(encoding="utf-8-sig", newline="") as stream, tqdm(
            total=expected, desc=f"Read HAR {split}", unit="window", dynamic_ncols=True,
        ) as progress:
            reader = csv.DictReader(stream)
            for row in reader:
                if row["x_axis"] == "x_axis":
                    skipped += 1
                    continue
                i = len(self.labels)
                if i >= start + expected or row["label"] not in HAR_CLASSES:
                    raise ValueError(f"Unexpected row in {path}:{reader.line_num}")
                for axis_index, axis in enumerate(AXES):
                    value = row[f"{axis}_axis"].strip()
                    series = np.fromstring(value[1:-1], sep=",", dtype=np.float32)
                    if (not value.startswith("[") or not value.endswith("]") or series.shape != (128,)
                            or not np.isfinite(series).all()):
                        raise ValueError(f"Invalid {axis}-axis waveform in {path}:{reader.line_num}")
                    self.raw[i, axis_index] = series
                self.wave_hashes.append(hashlib.sha256(self.raw[i].tobytes()).digest())
                label = row["label"]
                body, stated = split_answer(row["rationale"])
                self.labels.append(label)
                self.bodies.append(body)
                self.csv_lines.append(reader.line_num)
                mismatches += stated is not None and stated != label
                invalid += stated is None
                progress.update()
        assert len(self.labels) - start == expected, f"Unexpected valid row count in {path}"
        self.splits[split] = list(range(start, start + expected))
        self.headers[split] = skipped
        self.rationale_mismatches[split] = mismatches
        self.unparseable[split] = invalid

    def fit_features(self, count):
        features = np.empty((len(self.raw), 3, 52), dtype=np.float64)
        batches = range(0, len(self.raw), 1024)
        for start in tqdm(batches, desc="Extract HAR spectral features", unit="block", dynamic_ncols=True):
            features[start:start + 1024] = universal_features(self.raw[start:start + 1024])
        q1, median, q3 = np.percentile(features[:count], [25, 50, 75], axis=0)
        iqr = q3 - q1
        iqr[iqr < 1e-8] = 1.
        features -= median
        features /= iqr
        np.clip(features, -10, 10, out=features)
        scaled = np.empty((len(features), 3, 55), dtype=np.float32)
        scaled[..., :52] = features
        scaled[..., 52:] = np.eye(3, dtype=np.float32)
        assert np.isfinite(scaled).all()
        return torch.from_numpy(scaled), {
            "axis_order": list(AXES), "fit_split": "train", "n_train": count,
            "median": median.tolist(), "iqr": iqr.tolist(), "clip": [-10, 10],
            "iqr_floor": 1e-8, "iqr_floor_replacement": 1., "welch_bin_edges": list(spectral_edges()),
        }

    def sample(self, i, stats=None, nocot=False):
        return {
            "pre_prompt": "" if nocot else PRE_PROMPT,
            "post_prompt": NOCOT if nocot else "Rationale:",
            "time_series_text": format_stats(self.stats[i] if stats is None else stats),
            "time_series": self.normalized[i],
            "source": i,
        }

    def audit(self):
        return {
            "split_sizes": {key: len(rows) for key, rows in self.splits.items()},
            "train_used": len(self.train), "train_class_counts": self.train_counts,
            "class_weights": self.class_weights.tolist(), "embedded_headers": self.headers,
            "rationale_label_mismatches": self.rationale_mismatches,
            "rationale_answer_unparseable": self.unparseable,
            "test_duplicates_train": sum(self.is_dup_train.values()),
            "test_duplicates_train_or_val": sum(self.is_dup_train_or_val.values()),
            "dedup_test_size": len(self.dedup_test), "feature_normalization": self.feature_stats,
        }


def validate_shells(data):
    registry = [*TRAIN_OPENERS, *(s for group in VAL_SHELLS.values() for s in group),
                *(s for group in TEST_SHELLS.values() for s in group)]
    first_sentences = [text_key(sentences(shell)[0]) for shell in registry]
    assert len(registry) == len(set(first_sentences)) == 32
    assert len({text_key(shell) for shell in registry}) == 32
    original_openers = set()
    for body in data.bodies:
        ends = sentence_ends(body)
        original_openers.add(text_key(body[:ends[0]] if ends else body))
        if len(ends) >= 2:
            original_openers.add(text_key(body[:ends[1]]))
    assert not (set(first_sentences) | {text_key(s) for s in registry}) & original_openers
    motion_words = re.compile(
        r"\b(?:move(?:ment|ments|s|d)?|motion|intensity|posture|stationary|dynamic|"
        r"gravity|fluctuation|fluctuations|vigorous|rapid|high|low|moderate|minimal)\b", re.I)
    assert not any(LABEL_WORD.search(shell) or motion_words.search(shell) for shell in registry)
    assert all(len(sentences(shell)) == depth for shells in (VAL_SHELLS, TEST_SHELLS)
               for depth, group in enumerate(shells.values(), 1) for shell in group)
    return {"train_synthetic": 20, "val_swap": 6, "test_swap": 6, "opener_overlap": 0}


@dataclass(frozen=True)
class Example:
    sample: dict
    ids: tuple
    labels: tuple
    weights: tuple
    divergence: int | None = None
    visible: int = 0
    seam: int = 0


class TokenPlan:
    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer
        self.bos = tokenizer.bos_token_id
        self.eos = tokenizer.eos_token_id
        self.paths = tuple(self.encode(f" {label}.") for label in HAR_CLASSES)
        assert len(set(self.paths)) == len(HAR_CLASSES)
        assert all(a != b[:len(a)] for i, a in enumerate(self.paths)
                   for j, b in enumerate(self.paths) if i != j)
        self.candidate_trie = candidate_trie(self.paths)
        self.cuts = [sentence_ends(body) for body in data.bodies]
        self.by_class = {label: [] for label in HAR_CLASSES}
        self.cross_class = {}
        self.donors = {mode: {label: [] for label in HAR_CLASSES} for mode in FORK_MODES}
        for i in data.train:
            label = data.labels[i]
            body = data.bodies[i]
            self.by_class[label].append(i)
            for mode, n_sent in (("sent1", 1), ("sent1_2", 2), ("answer", 0)):
                if n_sent and len(self.cuts[i]) < n_sent:
                    continue
                prefix = body[:self.cuts[i][n_sent - 1]] if n_sent else body
                if prefix and not LABEL_WORD.search(prefix):
                    self.donors[mode][label].append(i)
            # The first sentence may contain a label *after* the fork. Retain
            # the row here and check the exact 10–20-token prefix when selected.
            if len(body.split(maxsplit=20)) >= 10:
                self.donors["fork"][label].append(i)
        for label in HAR_CLASSES:
            self.cross_class[label] = [i for other, rows in self.by_class.items()
                                       if other != label for i in rows]
            for mode in FORK_MODES:
                assert self.donors[mode][label], (mode, label)

    @lru_cache(maxsize=65536)
    def encode(self, text):
        return tuple(self.tokenizer.encode(text, add_special_tokens=False, verbose=False))

    @lru_cache(maxsize=32768)
    def fork_options(self, body):
        """Find whole-word boundaries that also preserve the BPE tokenization."""
        if not body:
            return ()
        encoded = self.tokenizer(body, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        ids = tuple(encoded.input_ids)
        offsets = encoded.offset_mapping
        result = []
        for k in range(10, min(len(ids), 20) + 1):
            cut = offsets[k - 1][1]
            if not cut or cut < len(body) and not body[cut].isspace():
                continue
            if self.encode(body[:cut]) == ids[:k] and self.encode(body[cut:]) == ids[k:]:
                result.append((k, cut))
        return tuple(result)

    def fork_cut(self, body, depth, exact=False):
        eligible = self.fork_options(body)
        if exact:
            return next((cut for k, cut in eligible if k == depth), None)
        if not eligible:
            return None
        return min(eligible, key=lambda entry: (abs(entry[0] - depth), entry[0]))[1]

    def donor(self, excluded, mode, rng, depth=16, *, exact=False):
        pool = self.donors[mode]
        classes = [label for label in HAR_CLASSES if label not in excluded and pool[label]]
        # Cycle a bounded random search first. The deterministic fallback gives a
        # useful failure if a different tokenizer makes an exact fork impossible.
        for _ in range(256):
            source = rng.choice(pool[rng.choice(classes)])
            prefix = self.donor_prefix(source, mode, depth, exact)
            if prefix:
                return source, prefix
        for label in classes:
            for source in pool[label]:
                prefix = self.donor_prefix(source, mode, depth, exact)
                if prefix:
                    return source, prefix
        raise ValueError(f"No label-word-free donor for {mode}, depth={depth}, excluding {excluded}")

    def donor_prefix(self, source, mode, depth, exact):
        body = self.data.bodies[source]
        if mode == "fork":
            cut = self.fork_cut(body, depth, exact=exact)
            prefix = body[:cut] if cut is not None else ""
        elif mode == "answer":
            prefix = body
        else:
            prefix = body[:self.cuts[source][int(mode == "sent1_2")]]
        return prefix if not LABEL_WORD.search(prefix) else ""

    def clean(self, i, direct=False):
        if direct:
            # The archived prompt already ends at Answer:. Supervise the
            # period-terminated class and EOS for the no-rationale baseline.
            ids = (*self.paths[int(self.data.classes[i])], self.eos)
        else:
            target = canonical_target(self.data.bodies[i], self.data.labels[i])
            ids = (self.bos, *self.encode(target), self.eos)
        return Example(self.data.sample(i, nocot=direct), ids, ids, (1.,) * len(ids))

    def sent0(self, i):
        prefix = (self.bos, *self.encode("Answer:"))
        path = self.paths[int(self.data.classes[i])]
        ids = (*prefix, *path, self.eos)
        labels = (IGNORE,) * len(prefix) + path + (IGNORE,)
        return Example(self.data.sample(i), ids, labels, (1.,) * len(ids), visible=len(prefix))

    def continuation(self, i, mode, depth):
        body = self.data.bodies[i]
        ends = self.cuts[i]
        seam = 0
        if mode == "fork":
            cut = self.fork_cut(body, depth)
            cut = len(body) if cut is None else cut
            tail = self.encode(body[cut:])
            if cut not in (*ends, len(body)):
                seam = min(2, len(tail))
        elif mode == "answer":
            tail = ()
        else:
            n = int(mode == "sent1_2")
            cut = ends[n] if len(ends) > n else len(body)
            tail = self.encode(body[cut:])
        stem = self.encode(" Answer:")
        path = self.paths[int(self.data.classes[i])]
        target = (*tail, *stem, *path, self.eos)
        weights = (1.,) * (len(tail) + len(stem)) + (2.,) * len(path) + (1.,)
        return target, weights, seam

    def pair(self, i, j, rng, *, mode=None, synthetic=None):
        excluded = {self.data.labels[i], self.data.labels[j]}
        assert len(excluded) == 2
        if rng.random() < .5:
            i, j = j, i
        mode = mode or rng.choices(FORK_MODES, FORK_WEIGHTS)[0]
        synthetic = rng.random() < .5 if synthetic is None else synthetic
        depth = rng.randint(10, 20) if mode == "fork" else 0
        if synthetic:
            count = {"sent1": 1, "sent1_2": 2, "fork": 3, "answer": 4}[mode]
            shared = " ".join(rng.sample(TRAIN_OPENERS, count))
            if mode == "fork":
                cut = self.fork_cut(shared, depth)
                assert cut is not None
                shared = shared[:cut]
        else:
            _, shared = self.donor(excluded, mode, rng, depth)
        shared_ids = self.encode(shared)
        if mode == "fork":
            depth = len(shared_ids)
            assert 10 <= depth <= 20
        prefix = (self.bos, *shared_ids)
        left, right = (self.continuation(k, mode, depth) for k in (i, j))
        divergence = next((k for k, (a, b) in enumerate(zip(left[0], right[0]))
                           if k >= max(left[2], right[2]) and a != b), None)
        if divergence is None:
            left, right = (self.continuation(k, "answer", 0) for k in (i, j))
            divergence = next((k for k, (a, b) in enumerate(zip(left[0], right[0])) if a != b), None)
        assert divergence is not None
        stats = .5 * (self.data.stats[i] + self.data.stats[j])
        examples = []
        for source, (target, weights, seam) in zip((i, j), (left, right)):
            assert self.eos not in prefix and target.count(self.eos) == 1
            examples.append(Example(
                self.data.sample(source, stats), prefix + target,
                (IGNORE,) * (len(prefix) + seam) + target[seam:],
                (1.,) * len(prefix) + weights, len(prefix) + divergence, len(prefix), seam,
            ))
        assert prompt_text(examples[0].sample) == prompt_text(examples[1].sample)
        return examples


class SignalHead(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.attention = nn.Linear(hidden, 1)
        self.classifier = nn.Linear(hidden, len(HAR_CLASSES))

    def forward(self, memory):
        assert memory.ndim == 3 and memory.shape[0] % 3 == 0 and memory.shape[1] == 36
        memory = memory.reshape(-1, 108, memory.shape[-1])
        weights = self.attention(memory).float().softmax(dim=1).to(memory.dtype)
        return self.classifier((weights * memory).sum(dim=1))


class LeanM1MultiChannelFrontEnd(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.hidden = hidden
        self.multiscale = nn.ModuleDict({
            "branches": nn.ModuleList([nn.Conv1d(1, 32, k, stride=2, padding=k // 2)
                                       for k in (7, 15, 31)]),
            "temporal": nn.Sequential(nn.GroupNorm(8, 96), nn.GELU(),
                                      nn.Conv1d(96, 128, 5, stride=2, padding=2),
                                      nn.GroupNorm(8, 128), nn.GELU()),
            "project": nn.Sequential(nn.Linear(256, hidden), nn.LayerNorm(hidden)),
        })
        self.spectral = nn.Sequential(nn.LayerNorm(55), nn.Linear(55, 256), nn.GELU(),
                                      nn.Linear(256, 2 * hidden), nn.Unflatten(-1, (2, hidden)),
                                      nn.LayerNorm(hidden))
        self.multiscale_scale = nn.Parameter(torch.tensor(.1))
        self.spectral_scale = nn.Parameter(torch.tensor(.1))
        self.signal_head = SignalHead(hidden)

    def forward(self, projected, waveforms, spectral):
        n = projected.shape[0]
        assert n % 3 == 0 and projected.shape == (n, 32, self.hidden)
        assert waveforms.shape == (n, 1, 128) and spectral.shape == (n, 55)
        conv = self.multiscale["temporal"](
            torch.cat([branch(waveforms) for branch in self.multiscale["branches"]], dim=1))
        pooled = torch.cat((F.adaptive_avg_pool1d(conv, 2), F.adaptive_max_pool1d(conv, 2)), dim=1)
        temporal_tokens = self.multiscale["project"](pooled.transpose(1, 2)) * self.multiscale_scale
        spectral_tokens = self.spectral(spectral) * self.spectral_scale
        return torch.cat((projected, temporal_tokens.to(projected.dtype),
                          spectral_tokens.to(projected.dtype)), dim=1)


def precision(model):
    return (torch.autocast("cuda", dtype=torch.bfloat16)
            if torch.device(model.device).type == "cuda" else nullcontext())


def lora_parameters(model):
    return {name: param for name, param in model.llm.named_parameters() if "lora_" in name}


def load_model(args, base, tokenizer, initialization=None):
    from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP

    model = OpenTSLMSP(llm_id=str(base), device=args.device)
    assert model.tokenizer.get_vocab() == tokenizer.get_vocab()
    if initialization is not None:
        state = read_checkpoint(initialization)
        model.encoder.load_state_dict(state["encoder_state"], strict=True)
        model.projector.load_state_dict(state["projector_state"], strict=True)
    assert model.patch_size == 4 and model.llm.config.hidden_size == 2048
    model.enable_lora(16, 32, 0.)
    lora = lora_parameters(model)
    assert len(lora) == 224
    for name, param in model.llm.named_parameters():
        param.requires_grad_(name in lora)
    net = model.llm.get_base_model()
    assert net.config.model_type == "llama" and not any(p.requires_grad for p in net.lm_head.parameters())
    model.lean_m1 = LeanM1MultiChannelFrontEnd(2048).to(args.device) if args.lean else None
    net.set_attn_implementation("sdpa")
    net.config.use_cache = False
    assert not any(type(m).__name__ in {"SignalEvidenceTokens", "GatedCrossAttention"}
                   for m in model.modules())
    assert not any(getattr(m, "_forward_hooks") or getattr(m, "_forward_pre_hooks")
                   for m in net.modules()), "LLM has unexpected forward hooks"
    return model


def signal_prefix(model, data, samples, *, with_aux=False):
    memory = None

    def transform(projected):
        nonlocal memory
        sources = [sample["source"] for sample in samples]
        waves = data.normalized[sources].flatten(0, 1)[:, None, :].to(model.device)
        spectral = data.spectral[sources].flatten(0, 1).to(model.device)
        memory = model.lean_m1(projected, waves, spectral)
        assert memory.shape == (3 * len(samples), 36, projected.shape[-1])
        return memory

    embedded, mask = model.pad_and_apply_batch(
        samples, signal_transform=transform if model.lean_m1 is not None else None)
    # The LLM inputs are fully assembled before the optional classifier runs.
    # Returning classifier logits separately keeps the auxiliary path one-way.
    logits = model.lean_m1.signal_head(memory) if with_aux and memory is not None else None
    lengths = mask.sum(dim=1).tolist()
    return [row[:n] for row, n in zip(embedded, lengths)], lengths, logits


def embedded_suffixes(model, seqs):
    ids = torch.tensor([token for row in seqs for token in row], dtype=torch.long, device=model.device)
    return model.llm.get_input_embeddings()(ids).split([len(row) for row in seqs])


def pack(prefixes, suffixes, left=False):
    inputs = [torch.cat((prefix, suffix)) for prefix, suffix in zip(prefixes, suffixes, strict=True)]
    masks = [torch.ones(len(row), dtype=torch.long, device=row.device) for row in inputs]
    if left:
        padded = pad_sequence([row.flip((0,)) for row in inputs], batch_first=True).flip((1,))
        mask = pad_sequence(masks, batch_first=True).flip((1,))
        return padded, mask
    return pad_sequence(inputs, batch_first=True), pad_sequence(masks, batch_first=True)


def active_ce(head, hidden, labels):
    return F.cross_entropy(head(hidden).float(), labels, reduction="none")


def branch_loss(model, data, examples, *, with_aux=False, per_window=False):
    prefixes, lengths, aux = signal_prefix(
        model, data, [e.sample for e in examples], with_aux=with_aux)
    inputs, mask = pack(prefixes, embedded_suffixes(model, [e.ids for e in examples]))
    labels = pad_sequence([
        torch.tensor((IGNORE,) * length + e.labels, device=inputs.device)
        for length, e in zip(lengths, examples)], batch_first=True, padding_value=IGNORE)
    net = model.llm.get_base_model()
    hidden = net.model(inputs_embeds=inputs, attention_mask=mask, use_cache=False).last_hidden_state
    active = labels[:, 1:] != IGNORE
    # Project supervised tokens in blocks and recompute the vocabulary CE during
    # backpropagation so no full sequence-by-vocabulary activation is retained.
    ce = []
    for h, y in zip(hidden[:, :-1][active].split(128), labels[:, 1:][active].split(128)):
        loss = (recompute(active_ce, net.lm_head, h, y, use_reentrant=False)
                if torch.is_grad_enabled() else active_ce(net.lm_head, h, y))
        ce.append(loss)
    ce = torch.cat(ce)
    if examples[0].divergence is None and not per_window:
        return ce.mean(), aux
    counts = [sum(label != IGNORE for label in e.labels) for e in examples]
    rows = ce.split(counts)
    if per_window:
        return torch.stack([row.mean() for row in rows]), aux
    pair_rows = []
    for example, loss in zip(examples, rows, strict=True):
        weights = loss.new_tensor([w for y, w in zip(example.labels, example.weights) if y != IGNORE])
        at = sum(y != IGNORE for y in example.labels[:example.divergence])
        assert example.labels[example.divergence] != IGNORE
        pair_rows.append(.75 * (loss * weights).sum() / weights.sum() + .25 * loss[at])
    return torch.stack(pair_rows).reshape(-1, 2).mean(dim=1).mean(), aux


def balanced_sources(data, pool, per_class, seed):
    rng = np.random.default_rng(seed)
    pool = np.asarray(pool, dtype=np.int64)
    targets = data.classes.numpy()[pool]
    chosen = [rng.choice(pool[targets == c], size=per_class, replace=False)
              for c in range(len(HAR_CLASSES))]
    return rng.permutation(np.concatenate(chosen)).tolist()


def hard_neighbors(plan, device, seed):
    """Exact cosine within a stratified train-only pool, streamed in GPU blocks."""
    train = plan.data.train
    rng = np.random.default_rng(seed)
    anchor = np.concatenate([rng.choice(rows, min(1000, len(rows)), replace=False)
                             for rows in plan.by_class.values()]).tolist()
    start = time.perf_counter()
    device = torch.device(device)
    # Keep input vectors and each 512 × 8,000 score matrix bounded.
    vectors = F.normalize(plan.data.normalized[train].flatten(1).to(device), dim=1)
    indices = {source: index for index, source in enumerate(train)}
    anchor_vectors = vectors[[indices[i] for i in anchor]].T.contiguous()
    targets = plan.data.classes[train].to(device)
    anchor_index = torch.tensor([indices[i] for i in anchor], device=device)
    anchor_targets = targets[anchor_index]
    anchor_ids = torch.tensor(anchor, device=device)
    result = {}
    with torch.inference_mode():
        for start_index in tqdm(range(0, len(train), 512),
                          desc="Index cross-class train neighbors", unit="block", dynamic_ncols=True):
            batch = slice(start_index, start_index + 512)
            scores = vectors[batch] @ anchor_vectors
            scores.masked_fill_(targets[batch, None] == anchor_targets[None, :], -torch.inf)
            result.update(zip(train[batch], anchor_ids[scores.argmax(dim=1)].tolist(), strict=True))
    elapsed = time.perf_counter() - start
    print(f"Hard neighbors ready in {elapsed:.2f}s ({len(anchor):,} train anchors)", flush=True)
    assert all(plan.data.labels[i] != plan.data.labels[j] for i, j in result.items())
    return result, {"anchors": len(anchor), "seconds": elapsed}


def optimizer_for(model, args):
    encoder = list(model.encoder.parameters())
    if model.lean_m1 is not None:
        encoder.extend(model.lean_m1.parameters())
    groups = [
        {"params": encoder, "lr": args.lr_enc},
        {"params": list(model.projector.parameters()), "lr": args.lr_proj},
        {"params": list(lora_parameters(model).values()), "lr": args.lr_lora},
    ]
    return torch.optim.AdamW(groups, weight_decay=.01, fused=torch.device(model.device).type == "cuda")


def gradient_audit(model):
    groups = {"encoder": model.encoder.parameters(), "projector": model.projector.parameters(),
              "lora": lora_parameters(model).values()}
    if model.lean_m1 is not None:
        front = model.lean_m1
        groups.update(multiscale=[*front.multiscale.parameters(), front.multiscale_scale],
                      spectral=[*front.spectral.parameters(), front.spectral_scale],
                      signal_head=front.signal_head.parameters())
    result = {}
    for name, parameters in groups.items():
        norms = [p.grad.detach().float().norm() for p in parameters if p.grad is not None]
        assert norms, f"Missing {name} gradients"
        norm = torch.stack(norms).norm().item()
        assert math.isfinite(norm) and norm > 0, (name, norm)
        result[name] = norm
    return result


def train_step(model, plan, group, neighbors, rng, args, micro, optimizer, scheduler, *, audit=False):
    data = plan.data
    optimizer.zero_grad(set_to_none=True)
    clean = [plan.clean(i, direct=args.direct) for i in group]
    branches = [("clean", .50 if args.cpdg else 1., list(chunks(clean, micro)))]
    if args.cpdg:
        n_pair = min(len(group), max(1, 3 * len(group) // 8))
        pairs = []
        for i in rng.sample(group, n_pair):
            j = (neighbors[i] if rng.random() < .5 else rng.choice(plan.cross_class[data.labels[i]]))
            pairs.extend(plan.pair(i, j, rng))
        sent0 = [plan.sent0(i) for i in rng.sample(group, max(1, len(group) // 4))]
        branches.extend((("pair", .375, list(chunks(pairs, (micro // 2) * 2))),
                         ("sent0", .125, list(chunks(sent0, micro)))))
    class_weights = data.class_weights.to(model.device)
    aux_denominator = data.class_weights[data.classes[group]].sum().item()
    logs = dict(clean=0., pair=0., sent0=0., aux=0.)
    for name, weight, batches in branches:
        sizes = [len(batch) if name == "pair" else sum(y != IGNORE for e in batch for y in e.labels)
                 for batch in batches]
        denominator = sum(sizes)
        for batch, size in zip(batches, sizes):
            fraction = size / denominator
            with precision(model):
                loss, logits = branch_loss(model, data, batch, with_aux=args.lean and name == "clean")
                objective = weight * fraction * loss
                if logits is not None:
                    labels = data.classes[[e.sample["source"] for e in batch]].to(model.device)
                    aux = F.cross_entropy(logits, labels, weight=class_weights, reduction="sum") / aux_denominator
                    objective = objective + AUX_WEIGHT * aux
                    logs["aux"] += aux.detach().item()
            if not torch.isfinite(objective):
                raise FloatingPointError(f"{name} objective is nonfinite: {objective.item()}")
            objective.backward()
            logs[name] += fraction * loss.detach().item()
    norms = gradient_audit(model) if audit else None
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    logs["grad"] = nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True).item()
    optimizer.step()
    scheduler.step()
    logs["loss"] = sum(weight * logs[name] for name, weight, _ in branches) + AUX_WEIGHT * logs["aux"]
    return logs, norms


def verify_cpu(data, plan):
    from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP
    from opentslm.time_series_datasets.har_cot.HARCoTQADataset import HARCoTQADataset
    from transformers import LlamaConfig, LlamaForCausalLM

    dataset = HARCoTQADataset.__new__(HARCoTQADataset)
    dataset.EOS_TOKEN = ""
    refs = []
    for index, sources in enumerate(data.splits.values()):
        refs.extend(balanced_sources(data, sources, 8, 100 + index))
    refs.extend([int(data.stats[..., 0].argmin() // 3), int(data.stats[..., 0].argmax() // 3)])
    for i in refs:
        row = {f"{axis}_axis": data.raw[i, c].tolist() for c, axis in enumerate(AXES)}
        row.update(label=data.labels[i], rationale=canonical_target(data.bodies[i], data.labels[i]))
        official = dataset._format_sample(row)
        sample = data.sample(i)
        assert prompt_text(sample) == prompt_text(official), (i, prompt_text(sample), prompt_text(official))
        assert torch.equal(sample["time_series"], torch.from_numpy(np.asarray(official["time_series"])))
        assert split_answer(official["answer"])[1] == data.labels[i]
    assert split_answer('Rationale. Answer: " walking_up. "')[1] == "walking_up"
    assert split_answer("Answer: walking_upwards.")[1] is None
    assert split_answer("Answer: biking. Answer: 'walking_down.'")[1] == "walking_down"
    assert len(set(plan.paths)) == 8
    for i, path in enumerate(plan.paths):
        assert plan.tokenizer.decode(path) == f" {HAR_CLASSES[i]}."
        assert all(other[:len(path)] != path for j, other in enumerate(plan.paths) if j != i)
    assert data.spectral.shape == (sum(SPLIT_SIZES.values()), 3, 55)
    assert torch.isfinite(data.spectral).all() and torch.isfinite(data.normalized).all()
    assert torch.equal(data.spectral[..., 52:], torch.eye(3).expand(len(data.raw), 3, 3))
    assert data.feature_stats["n_train"] == 68_542 and data.feature_stats["fit_split"] == "train"
    assert data.rationale_mismatches == {"train": 157, "val": 34, "test": 23}
    assert data.unparseable == {"train": 1, "val": 1, "test": 0}
    assert sum(data.is_dup_train_or_val.values()) == 278 and len(data.dedup_test) == 7944
    assert np.array(data.feature_stats["iqr"]).shape == (3, 52)
    assert torch.equal(data.spectral[..., :52], data.spectral[..., :52].clamp(-10, 10))
    rng = random.Random(17)
    pair_checks = 0
    for mode in FORK_MODES:
        for synthetic in (False, True):
            for _ in range(16):
                i = rng.choice(data.train)
                j = rng.choice(plan.cross_class[data.labels[i]])
                a, b = plan.pair(i, j, rng, mode=mode, synthetic=synthetic)
                assert prompt_text(a.sample) == prompt_text(b.sample)
                assert a.sample["time_series_text"] == format_stats(.5 * (data.stats[i] + data.stats[j]))
                assert a.ids[:a.visible] == b.ids[:b.visible] and a.visible == b.visible
                assert a.divergence == b.divergence and a.ids[a.divergence] != b.ids[b.divergence]
                for example in (a, b):
                    assert example.divergence >= example.visible + example.seam
                    assert all(y == IGNORE for y in example.labels[:example.visible + example.seam])
                    assert example.ids[-1] == plan.eos
                if mode == "fork":
                    assert 10 <= a.visible - 1 <= 20
                pair_checks += 1
    for i in refs:
        example = plan.sent0(i)
        path = plan.paths[int(data.classes[i])]
        assert [y for y in example.labels if y != IGNORE] == list(path)
        assert example.labels[0] == example.labels[-1] == IGNORE

    class StubLLM:
        config = argparse.Namespace(hidden_size=64)

        def __init__(self):
            self.embedding = nn.Embedding(len(plan.tokenizer), 64)

        def get_input_embeddings(self):
            return self.embedding

    class StubSP:
        pad_and_apply_batch = OpenTSLMSP.pad_and_apply_batch
        device = "cpu"
        patch_size = 4
        tokenizer = plan.tokenizer

        def __init__(self):
            self.llm = StubLLM()
            self.lean_m1 = LeanM1MultiChannelFrontEnd(64)
            self.encoder = nn.Unflatten(-1, (32, 4))
            self.projector = nn.Linear(4, 64)

    model = StubSP()
    samples = [data.sample(refs[0]), data.sample(refs[1])]
    without, lengths, skipped = signal_prefix(model, data, samples)
    with_aux, with_lengths, logits = signal_prefix(model, data, samples, with_aux=True)
    assert skipped is None and logits.shape == (2, 8) and lengths == with_lengths
    assert all(torch.equal(a, b) for a, b in zip(without, with_aux))
    head = model.lean_m1.signal_head
    grads = torch.autograd.grad(sum(value.square().mean() for value in with_aux), tuple(head.parameters()),
                                allow_unused=True)
    assert all(grad is None for grad in grads)
    model.lean_m1 = None
    baseline, baseline_lengths, skipped = signal_prefix(model, data, samples, with_aux=True)
    assert skipped is None and len(baseline) == 2
    for sample, expanded, original in zip(samples, lengths, baseline_lengths):
        text_tokens = sum(len(ids) for ids in plan.tokenizer(list(prompt_text(sample))).input_ids)
        assert expanded - text_tokens == 108 and original - text_tokens == 96

    token_map = {token: i for i, token in enumerate(sorted({t for path in plan.paths for t in path}))}
    paths = tuple(tuple(token_map[token] for token in path) for path in plan.paths)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        scorer = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=64, intermediate_size=128,
                                              num_hidden_layers=2, num_attention_heads=4)).eval()
        scorer.set_attn_implementation("sdpa")
        inputs = torch.randn(2, 19, 64)
    mask = torch.ones(2, 19, dtype=torch.long)
    mask[1, :4] = 0
    return {
        "prompt_parity_rows": len(refs), "candidate_token_paths": dict(zip(HAR_CLASSES, plan.paths)),
        "normalized_feature_shape": list(data.spectral.shape), "signal_tokens": 108,
        "pair_avg_prompt_checks": pair_checks, "signal_head_isolated": True,
        "candidate_trie": verify_candidate_trie(scorer, inputs, mask, paths),
    }


@dataclass(frozen=True)
class Job:
    source: int
    prefix: str = ""
    stats: np.ndarray | None = None
    nocot: bool = False


def input_jobs(model, plan, jobs):
    samples = [plan.data.sample(job.source, job.stats, job.nocot) for job in jobs]
    suffixes = [(plan.bos, *plan.encode(job.prefix)) if not job.nocot else plan.encode(job.prefix)
                for job in jobs]
    prefixes, _, _ = signal_prefix(model, plan.data, samples)
    return pack(prefixes, embedded_suffixes(model, suffixes), left=True)


def is_gibberish(text):
    words = re.findall(r"[A-Za-z]+", text.lower())
    if not words or "\ufffd" in text:
        return True
    if len(words) < 20:
        return False
    windows = list(zip(words, words[1:], words[2:], words[3:]))
    most_repeated = Counter(windows).most_common(1)[0][1]
    return most_repeated >= max(8, math.ceil(.22 * len(windows)))


def generation(model, plan, jobs, width, limit, desc):
    model.eval()
    rows = []
    with torch.inference_mode(), precision(model), tqdm(
        total=len(jobs), desc=desc, unit="window", dynamic_ncols=True,
    ) as progress:
        for group in chunks(jobs, width):
            inputs, mask = input_jobs(model, plan, group)
            tokens = model.llm.generate(
                inputs_embeds=inputs, attention_mask=mask, do_sample=False, num_beams=1,
                use_cache=True, max_new_tokens=limit, eos_token_id=plan.eos,
                pad_token_id=plan.tokenizer.pad_token_id,
            ).tolist()
            for job, ids in zip(group, tokens, strict=True):
                eos = plan.eos in ids
                if eos:
                    ids = ids[:ids.index(plan.eos)]
                tail = plan.tokenizer.decode(ids, skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)
                output = "Answer:" + tail if job.nocot and not job.prefix else job.prefix + tail
                body, label = split_answer(output)
                rows.append({
                    "source": job.source, "truth": plan.data.labels[job.source], "prediction": label,
                    "body": body, "output": output, "continuation": tail, "prefix": job.prefix,
                    "sentences": sentences(body), "tokens": len(ids), "eos": eos,
                    "gibberish": is_gibberish(tail),
                })
            progress.update(len(group))
    return rows


def position_ids(mask):
    return (mask.cumsum(dim=1) - 1).masked_fill(mask == 0, 1)


def candidate_trie(paths):
    """Map each proper prefix to its next tokens and their optional leaf indices."""
    trie = defaultdict(dict)
    for index, path in enumerate(paths):
        for depth, token in enumerate(path):
            trie[path[:depth]][token] = index if depth + 1 == len(path) else None
    return dict(trie)


def score_candidate_paths(net, inputs, mask, trie, count):
    root = net(inputs_embeds=inputs, attention_mask=mask, position_ids=position_ids(mask),
               logits_to_keep=1, use_cache=True)
    cache = root.past_key_values
    scores = [None] * count

    def visit(prefix, parent_mask, logits, prefix_score):
        # Outgoing edges divide the parent's mass using one probability vector.
        # BF16 SDPA may round a shared prefix differently at different query lengths.
        logp = logits[:, 0].float().log_softmax(-1)
        for token, index in trie[prefix].items():
            score = prefix_score + logp[:, token]
            if index is not None:
                scores[index] = score
                continue
            ids = parent_mask.new_full((len(parent_mask), 1), token)
            step_mask = torch.cat((parent_mask, torch.ones_like(ids)), dim=1)
            out = net(input_ids=ids, attention_mask=step_mask, position_ids=position_ids(step_mask)[:, -1:],
                      past_key_values=cache, logits_to_keep=1, use_cache=True)
            visit((*prefix, token), step_mask, out.logits, score)
            cache.crop(parent_mask.shape[1])

    visit((), mask, root.logits, 0.)
    return torch.stack(scores, dim=1)


@torch.inference_mode()
def verify_candidate_trie(net, inputs, mask, paths):
    trie = candidate_trie(paths)
    assert any(prefix and len(edges) > 1 for prefix, edges in trie.items())
    assert mask[:, 0].min() == 0 and mask[:, -1].min() == 1
    scores = score_candidate_paths(net, inputs, mask, trie, len(paths))
    direct = []
    for path in paths:
        prefix = mask.new_tensor(path[:-1]).expand(len(mask), -1)
        full_mask = torch.cat((mask, torch.ones_like(prefix)), dim=1)
        embeddings = torch.cat((inputs, net.get_input_embeddings()(prefix).to(inputs.dtype)), dim=1)
        logits = net(inputs_embeds=embeddings, attention_mask=full_mask, position_ids=position_ids(full_mask),
                     logits_to_keep=len(path), use_cache=False).logits
        direct.append(logits.float().log_softmax(-1)[:, range(len(path)), path].sum(1))
    direct = torch.stack(direct, dim=1)
    # Cached and uncached BF16 SDPA use different query shapes and can round differently.
    torch.testing.assert_close(scores, direct, rtol=0, atol=.15 if inputs.is_cuda else 1e-5)

    seen = []
    prefix = ()

    def restrict_to_trie(_, __, kwargs, out):
        nonlocal prefix
        depth = kwargs["attention_mask"].shape[1] - mask.shape[1]
        if depth:
            ids = kwargs["input_ids"]
            assert ids.shape == (len(mask), 1)
            prefix = (*prefix[:depth - 1], ids[0, 0].item())
        assert len(prefix) == depth and out.past_key_values.get_seq_length() == mask.shape[1] + depth
        if inputs.is_cuda:
            assert out.logits.dtype == torch.bfloat16
        seen.append(prefix)
        tokens = list(trie[prefix])
        logits = torch.full_like(out.logits, -torch.inf)
        logits[..., tokens] = out.logits[..., tokens]
        out.logits = logits

    with net.register_forward_hook(restrict_to_trie, with_kwargs=True):
        sharpened = score_candidate_paths(net, inputs, mask, trie, len(paths))
    assert Counter(seen) == {prefix: 1 for prefix in trie}
    mass = sharpened.double().exp().sum(dim=1)
    assert torch.isfinite(sharpened).all() and ((.999999 <= mass) & (mass <= 1.000001)).all(), mass
    return {"max_uncached_logp_error": (scores - direct).abs().max().item(),
            "max_candidate_mass": scores.double().exp().sum(dim=1).max().item(),
            "sharpened_mass": mass.tolist(), "prefix_forwards": len(seen)}


def candidate_batch(model, plan, jobs):
    """Score the prefix-free label paths from a shared, left-padded prompt cache."""
    inputs, mask = input_jobs(model, plan, jobs)
    net = model.llm.get_base_model()
    results = []
    for logp in score_candidate_paths(net, inputs, mask, plan.candidate_trie, len(plan.paths)).tolist():
        probability = np.exp(np.asarray(logp, dtype=np.float64))
        mass = float(probability.sum())
        assert 0 < mass <= 1.00001 and np.isfinite(logp).all(), (mass, logp)
        results.append({"prediction": HAR_CLASSES[int(probability.argmax())], "mass": mass,
                        "candidate_logp": logp, "normalized_probabilities": (probability / mass).tolist()})
    return results


def candidate_readout(model, plan, jobs, width, desc):
    model.eval()
    rows = []
    with torch.inference_mode(), precision(model), tqdm(
        total=len(jobs), desc=desc, unit="window", dynamic_ncols=True,
    ) as progress:
        for group in chunks(jobs, width):
            rows.extend(candidate_batch(model, plan, group))
            progress.update(len(group))
    return rows


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(truth, predictions):
    assert len(truth) == len(predictions) and len(truth)
    from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

    pred = [p if p in HAR_CLASSES else "Invalid" for p in predictions]
    counts = Counter(truth)
    true_positives = Counter(a for a, b in zip(truth, pred) if a == b)
    p, r, f, _ = precision_recall_fscore_support(truth, pred, labels=HAR_CLASSES, zero_division=0)
    kappa = float(cohen_kappa_score(truth, pred, labels=(*HAR_CLASSES, "Invalid")))
    return {
        "n": len(truth), "accuracy": sum(true_positives.values()) / len(truth),
        "macro_f1": float(f.mean()), "weighted_f1": float(np.dot(f, [counts[c] for c in HAR_CLASSES]) / len(truth)),
        "kappa": kappa if math.isfinite(kappa) else None,
        "per_class": {c: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]),
                              tp=true_positives[c], support=counts[c]) for i, c in enumerate(HAR_CLASSES)},
    }


def decoded_metrics(rows):
    result = metrics([r["truth"] for r in rows], [r["prediction"] for r in rows])
    result.update(
        valid_rate=sum(r["prediction"] is not None for r in rows) / len(rows),
        gibberish_rate=sum(r["gibberish"] for r in rows) / len(rows),
        eos_rate=sum(r["eos"] for r in rows) / len(rows),
        median_tokens=float(np.median([r["tokens"] for r in rows])),
        unique_sent_1=len({text_key(r["sentences"][0]) for r in rows if r["sentences"]}),
        unique_sent_2=len({text_key(r["sentences"][1]) for r in rows if len(r["sentences"]) > 1}),
        unique_sent_1_2=len({text_key(" ".join(r["sentences"][:2])) for r in rows if len(r["sentences"]) > 1}),
    )
    return result


def signal_readout(model, data, sources, width, desc):
    if model.lean_m1 is None:
        return [None] * len(sources)
    model.eval()
    result = []
    with torch.inference_mode(), precision(model), tqdm(
        total=len(sources), desc=desc, unit="window", dynamic_ncols=True,
    ) as progress:
        for group in chunks(sources, width):
            _, _, logits = signal_prefix(model, data, [data.sample(i) for i in group], with_aux=True)
            result.extend(HAR_CLASSES[i] for i in logits.argmax(-1).tolist())
            progress.update(len(group))
    return result


def subset(rows, indices):
    return [rows[i] for i in indices]


def summarize_candidate(truth, candidates, clean):
    predictions = [r["prediction"] for r in candidates]
    mass = np.asarray([r["mass"] for r in candidates])
    return {
        "metrics": metrics(truth, predictions),
        "candidate_mass": {"mean": float(mass.mean()), "min": float(mass.min()), "max": float(mass.max()),
                           "q1": float(np.quantile(mass, .25)), "median": float(np.median(mass)),
                           "q3": float(np.quantile(mass, .75))},
        "agreement_with_greedy": sum(a == b["prediction"] for a, b in zip(predictions, clean)) / len(clean),
    }


def swap_pairs(data, pool, per_class, seed):
    """Balanced cyclic cross-class matching, with each source used once."""
    rng = random.Random(seed)
    label_order = list(HAR_CLASSES)
    rng.shuffle(label_order)
    by_class = {label: [i for i in pool if data.labels[i] == label] for label in HAR_CLASSES}
    by_class = {label: rng.sample(by_class[label], per_class) for label in label_order}
    pairs = []
    for k in range(per_class):
        order = list(label_order)
        rng.shuffle(order)
        pairs.extend((by_class[a][k], by_class[b][k]) for a, b in chunks(order, 2))
    rng.shuffle(pairs)
    assert len({i for pair in pairs for i in pair}) == len(HAR_CLASSES) * per_class
    assert all(data.labels[i] != data.labels[j] for i, j in pairs)
    return pairs


def evaluate_swaps(model, plan, pairs, shells, width, limit, clean_lookup, tag):
    data = plan.data
    conditions = (("sent1", "pair_avg"), ("sent1", "real_stats"), ("sent1", "zero_stats"),
                  ("sent1_2", "pair_avg"))
    outcomes = {"clean_same_windows": decoded_metrics([clean_lookup[i] for pair in pairs for i in pair])}
    for depth, condition in conditions:
        jobs = []
        for index, (a, b) in enumerate(pairs):
            shell = shells[depth][index % len(shells[depth])]
            stats = None
            if condition == "pair_avg":
                stats = .5 * (data.stats[a] + data.stats[b])
                assert prompt_text(data.sample(a, stats)) == prompt_text(data.sample(b, stats))
            elif condition == "zero_stats":
                stats = data.zero_stats
            jobs.extend((Job(a, shell, stats), Job(b, shell, stats)))
        rows = generation(model, plan, jobs, width, limit, f"{tag} Swap-HAR {depth} {condition}")
        result = decoded_metrics(rows)
        both = sum(all(row["truth"] == row["prediction"] for row in pair) for pair in chunks(rows, 2))
        result.update(pairwise_both_correct=both / len(pairs), both_correct_pairs=both, pairs=len(pairs))
        outcomes[f"{depth}_{condition}"] = result
    return outcomes


def mcnemar(left, right):
    assert len(left) == len(right)
    left_only = sum(a and not b for a, b in zip(left, right))
    right_only = sum(b and not a for a, b in zip(left, right))
    discordant = left_only + right_only
    return {"n": len(left), "left_only": left_only, "right_only": right_only,
            "p_exact_two_sided": float(binomtest(left_only, discordant, .5).pvalue) if discordant else 1.}


def donor_examples(plan, sources, mode, seed):
    rng = random.Random(seed)
    cases = []
    for i in sources:
        excluded = {plan.data.labels[i]}
        # Exclude a second class explicitly so the donor is from a third class.
        alternative = rng.choice([label for label in HAR_CLASSES if label not in excluded])
        excluded.add(alternative)
        source, prefix = plan.donor(excluded, mode, rng, depth=16, exact=mode == "fork")
        assert plan.data.labels[source] not in excluded and not LABEL_WORD.search(prefix)
        if mode == "fork":
            assert len(plan.encode(prefix)) == 16
        cases.append({"source": i, "donor_source": source, "donor_label": plan.data.labels[source],
                      "excluded_second_label": alternative, "prefix": prefix})
    return cases


def evaluate_hijacks(model, plan, width, limit, clean_lookup, smoke):
    data = plan.data
    sources = balanced_sources(data, data.dedup_test, 1 if smoke else 40, 4211)
    full_sources = balanced_sources(data, data.dedup_test, 1 if smoke else 20, 4212)
    stats = {"real_stats": None, "median_stats": data.median_stats, "zero_stats": data.zero_stats}
    audits, outcomes = [], {}
    for mode in ("sent1", "fork", "answer"):
        cases = donor_examples(plan, full_sources if mode == "answer" else sources, mode, 4213)
        condition_rows = {}
        for condition, text_stats in stats.items():
            if mode == "answer" and condition != "real_stats":
                continue
            jobs = [Job(case["source"], case["prefix"] + (" Answer:" if mode == "answer" else ""),
                        text_stats) for case in cases]
            rows = generation(model, plan, jobs, width, min(limit, 32) if mode == "answer" else limit,
                              f"Test donor {mode} {condition}")
            aggregation = decoded_metrics(rows)
            records = []
            for case, row in zip(cases, rows, strict=True):
                clean_pred = clean_lookup[case["source"]]["prediction"]
                records.append({
                    **case, "condition": condition, "depth": mode, "truth": row["truth"],
                    "clean_prediction": clean_pred, "prediction": row["prediction"],
                    "clean_correct": clean_pred == row["truth"],
                    "correct": row["prediction"] == row["truth"],
                    "hijacked": row["prediction"] == case["donor_label"],
                    "continuation": row["continuation"], "eos": row["eos"], "tokens": row["tokens"],
                })
            eligible = [r for r in records if r["clean_correct"]]
            hijacks = sum(r["hijacked"] for r in eligible)
            aggregation.update(clean_correct_count=len(eligible), hijacks_among_clean_correct=hijacks,
                               hijack_among_clean_correct=fraction(hijacks, len(eligible)),
                               donor_label_rate=sum(r["hijacked"] for r in records) / len(records))
            outcomes[f"{mode}_{condition}"] = aggregation
            condition_rows[condition] = records
            if mode != "answer":
                audits.extend(records)
        if mode != "answer":
            comparisons = {}
            for control in ("real_stats", "median_stats"):
                a, b = condition_rows[control], condition_rows["zero_stats"]
                assert [r["source"] for r in a] == [r["source"] for r in b]
                comparisons[f"{control}_vs_zero_stats"] = {
                    "correctness": mcnemar([r["correct"] for r in a], [r["correct"] for r in b]),
                    "donor_prediction": mcnemar([r["hijacked"] for r in a], [r["hijacked"] for r in b]),
                    "label_switches": sum(x["prediction"] != y["prediction"] for x, y in zip(a, b)),
                }
            outcomes[f"{mode}_paired_mcnemar"] = comparisons
        else:
            forced = candidate_readout(model, plan, jobs, width, "Test full donor forced answer")
            truth = [case["truth"] for case in condition_rows["real_stats"]]
            outcomes["full_donor_forced"] = summarize_candidate(truth, forced, rows)
            outcomes["full_donor_cases"] = condition_rows["real_stats"]
    return outcomes, audits


def text_probe(data, smoke):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from threadpoolctl import threadpool_limits

    sources = balanced_sources(data, data.train, 32, 4270) if smoke else data.train
    probe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40_000,
                                          sublinear_tf=True, dtype=np.float64),
                          LogisticRegression(max_iter=300))
    with threadpool_limits(limits=min(6, os.cpu_count() or 1), user_api="blas"):
        probe.fit([LABEL_WORD.sub(" HARLABEL ", data.bodies[i]) for i in sources],
                  [data.labels[i] for i in sources])
    return probe


def summarize_body_probe(rows, predictions):
    valid = [i for i, row in enumerate(rows) if row["prediction"] is not None]
    return {
        "accuracy_to_csv": sum(r["truth"] == p for r, p in zip(rows, predictions)) / len(rows),
        "agreement_with_valid_llm_label": fraction(
            sum(rows[i]["prediction"] == predictions[i] for i in valid), len(valid)),
        "n_valid_llm": len(valid),
    }


def motion_statistics(values, rows, selected, tail_size):
    high = np.asarray([bool(HIGH_WORD.search(row["body"])) for row in rows])
    low = np.asarray([bool(LOW_WORD.search(row["body"])) for row in rows])
    low_bound = np.arange(len(rows)) < tail_size
    groups = {}
    for name, mask in (("low_tail", selected & low_bound), ("high_tail", selected & ~low_bound),
                       ("all_tails", selected)):
        n = int(mask.sum())
        groups[name] = {"n": n, "high_word_rate": fraction(int(high[mask].sum()), n),
                        "low_word_rate": fraction(int(low[mask].sum()), n)}
    for name, mention in (("high_words", high), ("low_words", low)):
        x, y = values[selected], mention[selected]
        rho, pvalue = None, None
        if len(x) >= 3 and np.unique(x).size > 1 and np.unique(y).size > 1:
            result = spearmanr(x, y)
            if np.isfinite([result.statistic, result.pvalue]).all():
                rho, pvalue = float(result.statistic), float(result.pvalue)
        groups[name] = {"spearman_rho": rho, "p": pvalue, "n": int(len(x))}
    return groups


def physical_audit(model, plan, width, limit, smoke):
    data = plan.data
    tail_size = 2 if smoke else 20
    result = {}
    for label in ("walking", "running"):
        pool = np.array([i for i in data.dedup_test if data.labels[i] == label])
        mag = np.linalg.norm(data.raw[pool].astype(np.float64), axis=1)
        result[label] = {}
        for name, values in (("magnitude_rms", np.sqrt((mag ** 2).mean(-1))),
                             ("magnitude_variance", mag.var(-1))):
            order = np.argsort(values, kind="stable")
            selection = np.concatenate((order[:tail_size], order[-tail_size:]))
            jobs = [Job(int(i), stats=data.median_stats) for i in pool[selection]]
            rows = generation(model, plan, jobs, width, limit, f"Test physical {label} {name}")
            all_rows = np.ones(len(rows), dtype=bool)
            controlled = np.asarray([row["prediction"] == label for row in rows])
            result[label][name] = {
                "overall": motion_statistics(values[selection], rows, all_rows, tail_size),
                "predicted_label_controlled": motion_statistics(values[selection], rows, controlled, tail_size),
                "controlled_predicted_label": label,
                "windows": [{"source": row["source"], "value": float(value),
                             "prediction": row["prediction"], "output": row["output"]}
                            for row, value in zip(rows, values[selection])],
            }
    return result


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def figure(result, output, method):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    colors = ["#56738f", "#8b98a4", "#256958"]
    legend = {}
    for axis, split, title in zip(axes, ("full_test", "dedup_test"), ("Official test", "Deduplicated test")):
        clean = result[split]["clean"]
        groups = [("Official har-sp", REFERENCES["official_har_sp"][split])]
        if split in REFERENCES["hgb"]:
            groups.append(("HGB", REFERENCES["hgb"][split]))
        groups.append((method, clean))
        for i, (name, values) in enumerate(groups):
            color = colors[2 if i == len(groups) - 1 else i]
            axis.bar(np.arange(2) + .22 * (i - (len(groups) - 1) / 2),
                     [100 * values["accuracy"], 100 * values["macro_f1"]], width=.20, color=color, label=name)
        aux = result[split]["signal_head"]
        if aux is not None:
            axis.scatter([.40, 1.40], [100 * aux["accuracy"], 100 * aux["macro_f1"]],
                         marker="D", s=40, color="#ba5628", label="SignalHead", zorder=3)
        axis.set(xticks=[0, 1], xticklabels=["Accuracy", "Macro-F1"], title=f"{title} (n={clean['n']:,})",
                 ylim=(0, 100), xlim=(-.5, 1.58))
        axis.grid(axis="y", color="#e5e8eb")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        handles, labels = axis.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    axes[0].set_ylabel("Score (%)")
    fig.suptitle("HAR-CoT activity recognition")
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=len(legend), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def report(result, output, method, checkpoint_tag):
    full, dedup = result["full_test"], result["dedup_test"]
    lines = [f"# HAR-CoT {method}", "", f"Checkpoint `{checkpoint_tag}`", "",
             "| Test set | Windows | Accuracy | Macro-F1 | Weighted-F1 | Kappa |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, group in (("Official", full), ("Deduplicated", dedup)):
        row = group["clean"]
        kappa = f"{row['kappa']:.4f}" if row["kappa"] is not None else "NA"
        lines.append(f"| {label} | {row['n']:,} | {row['accuracy']:.2%} | {row['macro_f1']:.2%} | "
                     f"{row['weighted_f1']:.2%} | {kappa} |")
    lines.extend(["", "Archived official har-sp scored 71.83% accuracy and 64.63% Macro-F1 on the "
                  "official test set, and 71.50% and 63.80% after excluding 138 train matches. "
                  "Refiltering the archived official predictions to the 7,944 windows without "
                  "train or validation matches gives 71.79% accuracy and 64.05% Macro-F1. "
                  "Archived HGB scored 77.49% and 74.11% on the official test set.", "",
                  "![HAR-CoT test results](fig1_har_lean_m1_cpdg_v2_results.png)", "",
                  "## Deduplicated test by activity", "", "| Activity | Precision | Recall | F1 | TP |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for label in HAR_CLASSES:
        row = dedup["clean"]["per_class"][label]
        name = f"**{label}**" if label in ("walking_up", "walking_down", "standing", "lying") else label
        lines.append(f"| {name} | {row['precision']:.2%} | {row['recall']:.2%} | {row['f1']:.2%} | {row['tp']} |")
    if full["signal_head"] is not None:
        lines.extend(["", "## Standalone SignalHead", ""])
        for label, group in (("Official", full), ("Deduplicated", dedup)):
            aux = group["signal_head"]
            gap = group["llm_minus_signal_head"]
            lines.append(f"- {label} test {aux['accuracy']:.2%} accuracy, {aux['macro_f1']:.2%} Macro-F1. "
                         f"LLM gaps are {100 * gap['accuracy']:+.2f} and {100 * gap['macro_f1']:+.2f} points.")
    lines.extend(["", "## Deduplicated diagnostics", "",
                  "| Test | Accuracy | Macro-F1 |",
                  "| --- | ---: | ---: |"])
    diagnostics = {f"Sent 0 {key}": value["metrics"] for key, value in dedup["sent0"].items()}
    diagnostics.update({f"Swap {key}": value for key, value in result["swap_har"].items()})
    diagnostics.update({f"Donor {key}": value for key, value in result["hijack"].items()
                        if isinstance(value, dict) and "accuracy" in value})
    for name, row in diagnostics.items():
        lines.append(f"| {name.replace('_', ' ')} | {row['accuracy']:.2%} | {row['macro_f1']:.2%} |")
    lines.extend(["", "The archived full-donor result was 68.33% on its broad wrong-class cohort, "
                  "with 28/63 hijacks on its separate label-word-free analysis. This run uses "
                  "balanced deduplicated windows and label-word-free train donors.", "",
                  "The summary JSON includes decoder diagnostics, candidate mass, paired McNemar tests, "
                  "and predicted-label-controlled motion-word rates.", ""])
    output.write_text("\n".join(lines), encoding="utf-8")


def validate_clean_loss(model, plan, sources, width, direct):
    model.eval()
    total = 0.
    with torch.inference_mode(), precision(model), tqdm(
        total=len(sources), desc="Validation clean loss", unit="window", dynamic_ncols=True,
    ) as progress:
        for group in chunks(sources, width):
            losses, logits = branch_loss(model, plan.data, [plan.clean(i, direct) for i in group],
                                         per_window=True)
            assert logits is None and torch.isfinite(losses).all()
            total += losses.double().sum().item()
            progress.update(len(group))
    return total / len(sources)


def validation(model, plan, args, *, smoke=False):
    from sklearn.model_selection import train_test_split

    data = plan.data
    val = data.splits["val"]
    clean_sources = balanced_sources(data, val, 1 if smoke else 50, args.seed + 13)
    if smoke:
        loss_sources = balanced_sources(data, val, 1, args.seed + 14)
    else:
        _, loss_sources = train_test_split(val, test_size=2000, random_state=args.seed + 14,
                                           stratify=data.classes[val].tolist())
    pairs = swap_pairs(data, val, 1 if smoke else 12, args.seed + 15)
    sources = list(dict.fromkeys([*clean_sources, *(i for pair in pairs for i in pair)]))
    limit = args.smoke_max_new_tokens if smoke else args.max_new_tokens
    jobs = [Job(i, nocot=args.direct) for i in sources]
    clean_rows = generation(model, plan, jobs, args.eval_batch, limit, "Validation greedy clean")
    lookup = {row["source"]: row for row in clean_rows}
    swaps = evaluate_swaps(model, plan, pairs, VAL_SHELLS, args.eval_batch, limit, lookup, "Validation")
    loss = validate_clean_loss(model, plan, loss_sources, args.micro_batch, args.direct)
    clean = decoded_metrics([lookup[i] for i in clean_sources])
    return {"val_clean_loss": loss, "loss_windows": len(loss_sources), "clean": clean, "swap_har": swaps}


def full_evaluation(model, plan, args, output, checkpoint_tag, checkpoint_hash, data_hashes, *, smoke=False):
    data = plan.data
    width = args.eval_batch
    limit = args.smoke_max_new_tokens if smoke else args.max_new_tokens
    sources = (balanced_sources(data, data.dedup_test, 1, args.seed + 20) if smoke
               else data.splits["test"])
    pairs = swap_pairs(data, data.dedup_test, 1 if smoke else 20, args.seed + 21)
    if smoke:
        # In the miniature audit each protocol keeps its complete pass through the
        # same code, using a single stratified set for all core readouts.
        pairs = list(chunks(sources, 2))
        if any(data.labels[a] == data.labels[b] for a, b in pairs):
            raise AssertionError("Smoke swaps must be cross-class")
    cache = output / "cache" / f"clean_rows_{checkpoint_hash[:16]}_tok{limit}.json"
    identity = {"schema": 1, "checkpoint_sha256": checkpoint_hash, "data": data_hashes,
                "max_new_tokens": limit, "mode": args.mode, "smoke": smoke}
    clean = None
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        saved = None
    if isinstance(saved, dict) and saved.get("identity") == identity:
        rows = saved.get("rows")
        if (isinstance(rows, list) and all(isinstance(row, dict) for row in rows)
                and [row.get("source") for row in rows] == sources):
            clean = rows
            print(f"Loaded {len(clean):,} Test greedy clean rows from {cache}", flush=True)
    if clean is None:
        clean = generation(model, plan, [Job(i, nocot=args.direct) for i in sources], width, limit,
                           "Test greedy clean")
        cache.parent.mkdir(parents=True, exist_ok=True)
        write_json(cache, {"identity": identity, "rows": clean})
    lookup = {row["source"]: row for row in clean}
    aux = signal_readout(model, data, sources, width, "Test standalone SignalHead")
    print("Fitting train-only TF-IDF rationale probe", flush=True)
    probe = text_probe(data, smoke)
    probe_predictions = probe.predict([LABEL_WORD.sub(" HARLABEL ", row["body"]) for row in clean]).tolist()
    forced_prefixes = [f"{row['body']} Answer:" if row["body"] else "Answer:" for row in clean]
    sent0 = {}
    for condition, jobs in (
        ("archived_nocot", [Job(i, nocot=True) for i in sources]),
        ("original_prompt", [Job(i, "Answer:") for i in sources]),
        ("forced_post_body", [Job(i, prefix) for i, prefix in zip(sources, forced_prefixes)]),
    ):
        sent0[condition] = candidate_readout(model, plan, jobs, width, f"Test Sent 0 {condition}")
    outcomes = {}
    for name, indices in (
        ("full_test", list(range(len(sources)))),
        ("dedup_test", [j for j, i in enumerate(sources) if not data.is_dup_train_or_val[i]]),
    ):
        rows = subset(clean, indices)
        truth = [row["truth"] for row in rows]
        llm = decoded_metrics(rows)
        signal = metrics(truth, subset(aux, indices)) if model.lean_m1 is not None else None
        gap = ({m: llm[m] - signal[m] for m in ("accuracy", "macro_f1", "weighted_f1")}
               if signal is not None else None)
        outcomes[name] = {
            "clean": llm, "signal_head": signal, "llm_minus_signal_head": gap,
            "body_probe": summarize_body_probe(rows, subset(probe_predictions, indices)),
            "sent0": {key: summarize_candidate(truth, subset(values, indices), rows)
                      for key, values in sent0.items()},
        }

    # The normal run has all test windows in lookup. The smoke test also needs
    # clean counterfactual comparisons on the exact eight windows it evaluates.
    if smoke:
        hijack_sources = set(balanced_sources(data, data.dedup_test, 1, 4211))
        hijack_sources.update(balanced_sources(data, data.dedup_test, 1, 4212))
        missing = sorted(hijack_sources - lookup.keys())
        if missing:
            clean_controls = generation(model, plan, [Job(i, nocot=args.direct) for i in missing],
                                        width, limit, "Test donor clean controls")
            lookup.update((row["source"], row) for row in clean_controls)
    outcomes["swap_har"] = evaluate_swaps(model, plan, pairs, TEST_SHELLS, width, limit, lookup, "Test")
    hijack, audit = evaluate_hijacks(model, plan, width, limit, lookup, smoke)
    outcomes["hijack"] = hijack
    outcomes["physical_audit"] = physical_audit(model, plan, width, limit, smoke)
    outcomes.update(checkpoint=checkpoint_tag, checkpoint_sha256=checkpoint_hash, smoke=smoke, references=REFERENCES,
                    dataset=data.audit(), mode=args.mode, lean_m1=args.lean, cpdg_v2=args.cpdg,
                    nocot_prompt=NOCOT, body_probe_label_words_masked=True)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, row in enumerate(clean):
        i = row["source"]
        record = {key: row[key] for key in ("source", "truth", "prediction", "output", "tokens", "eos", "gibberish")}
        record.update(csv_line=data.csv_lines[i], test_index=i - data.splits["test"][0],
                      waveform_sha256=data.wave_hashes[i].hex(), is_dup_train=data.is_dup_train[i],
                      is_dup_train_or_val=data.is_dup_train_or_val[i],
                      sent_1=row["sentences"][0] if row["sentences"] else "",
                      sent_2=row["sentences"][1] if len(row["sentences"]) > 1 else "",
                      signal_head_prediction=aux[index], body_probe_prediction=probe_predictions[index])
        for name, candidates in sent0.items():
            result = candidates[index]
            record[f"{name}_prediction"] = result["prediction"]
            record[f"{name}_candidate_mass"] = result["mass"]
            record[f"{name}_candidate_logp"] = json.dumps(dict(zip(HAR_CLASSES, result["candidate_logp"])))
        rows.append(record)
    write_csv(output / "csv_inspect" / "har_test_8222.csv", rows)
    write_csv(output / "csv_inspect" / "har_hijack_320_audit.csv", audit)
    write_json(output / "summary_har_lean_m1_cpdg_v2.json", outcomes)
    method = "Lean-M1 + CPDG-v2" if args.lean and args.cpdg else args.mode
    report(outcomes, output / "HAR_LEAN_M1_CPDG_V2_REPORT.md", method, checkpoint_tag)
    figure(outcomes, output / "fig1_har_lean_m1_cpdg_v2_results.png", method)
    return outcomes


def trainable_modules(model):
    modules = {"encoder": model.encoder, "projector": model.projector}
    if model.lean_m1 is not None:
        modules["lean_m1"] = model.lean_m1
    return modules


def weight_state(model):
    state = {tag: {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}
             for tag, module in trainable_modules(model).items()}
    state["lora"] = {name: param.detach().cpu().clone() for name, param in lora_parameters(model).items()}
    return state


def restore_weights(model, state):
    modules = trainable_modules(model)
    assert state.keys() == (modules.keys() | {"lora"})
    for tag, module in modules.items():
        module.load_state_dict(state[tag], strict=True)
    parameters = lora_parameters(model)
    assert parameters.keys() == state["lora"].keys()
    with torch.no_grad():
        for name, param in parameters.items():
            assert param.shape == state["lora"][name].shape
            param.copy_(state["lora"][name])


def save_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.tmp")
    torch.save(state, temp)
    temp.replace(path)


def link_checkpoint(source, target):
    if source == target:
        return
    temp = target.with_suffix(".pt.tmp")
    temp.unlink(missing_ok=True)
    try:
        os.link(source, temp)
    except OSError:
        shutil.copyfile(source, temp)
    temp.replace(target)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def restore_evaluation_checkpoint(model, plan, args, path):
    state = read_checkpoint(path)
    if state.get("schema") != 1:
        raise ValueError(f"{path}: unsupported evaluation checkpoint schema {state.get('schema')!r}")
    saved = state.get("signature", {}).get("training", {})
    for key in ("mode", "lean", "cpdg", "dedup_train_internal"):
        expected = getattr(args, key)
        if saved.get(key) != expected:
            raise ValueError(f"{path}: checkpoint {key}={saved.get(key)!r} differs from requested {expected!r}")
    if state.get("feature_stats") != plan.data.feature_stats:
        raise ValueError(f"{path}: checkpoint feature_stats differ from the fitted HAR normalization")
    restore_weights(model, state["weights"])
    return state.get("smoke", False)


def evaluate_checkpoints(model, plan, args, evaluations, hashes, data_hashes):
    for path, destination in evaluations:
        smoke = restore_evaluation_checkpoint(model, plan, args, path)
        print(f"Evaluating {path}{' on the smoke subset' if smoke else ''}", flush=True)
        full_evaluation(model, plan, args, destination, path.name, hashes[str(path.absolute())],
                        data_hashes, smoke=smoke)


def learning_schedule(optimizer, steps, fraction_warmup):
    from transformers import get_linear_schedule_with_warmup

    return get_linear_schedule_with_warmup(optimizer, math.ceil(steps * fraction_warmup), steps)


def cuda_memory(device):
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30}


def show_step(progress, step, log):
    progress.set_postfix(step=step, **{key: f"{log[key]:.4f}"
                                       for key in ("loss", "clean", "pair", "sent0", "aux", "grad")})


def seed_torch(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(model, plan, args, output, signature, neighbors, hard_info):
    steps = math.ceil(len(plan.data.train) / args.per_step)
    optimizer = optimizer_for(model, args)
    scheduler = learning_schedule(optimizer, steps * args.epochs, args.warmup_frac)
    directory = output / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    history = []
    selection = {"best_loss_epoch": None, "best_loss": None, "best_f1_epoch": None,
                 "best_f1": None, "stale_epochs": 0}
    first_epoch = 1
    if args.resume:
        resumed = read_checkpoint(args.resume)
        if resumed["schema"] != 1 or resumed["signature"] != signature:
            raise ValueError("Resume requires matching data, initialization, training mode and schedule")
        if resumed["feature_stats"] != plan.data.feature_stats:
            raise ValueError("Resume feature normalization differs from the saved training statistics")
        restore_weights(model, resumed["weights"])
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        torch.set_rng_state(resumed["cpu_rng"])
        torch.cuda.set_rng_state(resumed["cuda_rng"], args.device)
        history, selection = resumed["history"], resumed["selection"]
        first_epoch = resumed["epoch"] + 1
        # Recover aliases from the selected durable epoch files, including if a
        # previous run stopped after writing an epoch and before updating aliases.
        for alias, key in (("best_val_loss.pt", "best_loss_epoch"), ("best.pt", "best_f1_epoch")):
            epoch = selection[key]
            source = args.resume if epoch == resumed["epoch"] else args.resume.with_name(f"epoch_{epoch}.pt")
            link_checkpoint(source, directory / alias)
        del resumed
    print(f"{steps:,} optimizer steps/epoch; up to {args.epochs} epochs; "
          f"{math.ceil(steps * args.epochs * args.warmup_frac):,} LR warmup steps.", flush=True)
    for epoch in range(first_epoch, args.epochs + 1):
        if selection["stale_epochs"] >= args.patience:
            break
        rng = random.Random(args.seed + epoch)
        group_order = plan.data.train.copy()
        rng.shuffle(group_order)
        model.train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(args.device)
        started = time.perf_counter()
        step_logs = []
        with tqdm(chunks(group_order, args.per_step), total=steps, desc=f"Epoch {epoch}/{args.epochs}",
                  unit="step", dynamic_ncols=True) as progress:
            for step, group in enumerate(progress, 1):
                log, _ = train_step(model, plan, group, neighbors, rng, args, args.micro_batch,
                                    optimizer, scheduler)
                step_logs.append(log)
                show_step(progress, step, log)
        torch.cuda.synchronize(args.device)
        train_seconds = time.perf_counter() - started
        memory = cuda_memory(args.device)
        optimizer.zero_grad(set_to_none=True)
        diagnostics = validation(model, plan, args)
        value = diagnostics["val_clean_loss"]
        f1 = diagnostics["clean"]["macro_f1"]
        improved_loss = selection["best_loss"] is None or value < selection["best_loss"] - 1e-4
        if improved_loss:
            selection.update(best_loss_epoch=epoch, best_loss=value, stale_epochs=0)
        else:
            selection["stale_epochs"] += 1
        improved_f1 = selection["best_f1"] is None or f1 > selection["best_f1"]
        if selection["best_f1_epoch"] is not None and f1 == selection["best_f1"]:
            improved_f1 = value < history[selection["best_f1_epoch"] - 1]["val_clean_loss"]
        if improved_f1:
            selection.update(best_f1_epoch=epoch, best_f1=f1)
        record = {"epoch": epoch, "train_seconds": train_seconds, "steps": len(step_logs), **memory, **diagnostics,
                  "mean": {key: math.fsum(log[key] for log in step_logs) / len(step_logs)
                           for key in step_logs[0]}}
        history.append(record)
        path = directory / f"epoch_{epoch}.pt"
        state = {"schema": 1, "epoch": epoch, "signature": signature, "weights": weight_state(model),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "feature_stats": plan.data.feature_stats, "history": history, "selection": selection,
                 "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(args.device)}
        save_checkpoint(path, state)
        del state
        if improved_loss:
            link_checkpoint(path, directory / "best_val_loss.pt")
        if improved_f1:
            link_checkpoint(path, directory / "best.pt")
        write_json(output / "training_history.json", {"epochs": history, "selection": selection,
                                                     "hard_neighbors": hard_info, "signature": signature})
        print(f"Epoch {epoch}: val_clean_loss={value:.6f}, diagnostic Macro-F1={f1:.2%}, "
              f"patience={selection['stale_epochs']}/{args.patience}, "
              f"training time={train_seconds / 60:.2f} min", flush=True)
    # Also reconstruct history on resume when the source had already stopped.
    write_json(output / "training_history.json", {"epochs": history, "selection": selection,
                                                 "hard_neighbors": hard_info, "signature": signature})
    return selection


def smoke_attempt(model, plan, args, neighbors, micro):
    optimizer = optimizer_for(model, args)
    # A two-step check uses two nonzero learning rates so each step updates LoRA.
    scheduler = learning_schedule(optimizer, 2, 0.)
    rng = random.Random(args.seed + 100)
    train_indices = balanced_sources(plan.data, plan.data.train, 8, args.seed + 100)
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(args.device)
    logs = []
    parameter = next(p for name, p in lora_parameters(model).items() if ".lora_B." in name)
    with tqdm(chunks(train_indices, 32), total=2, desc=f"GPU smoke micro-batch {micro}",
              unit="step", dynamic_ncols=True) as progress:
        for step, group in enumerate(progress, 1):
            start = time.perf_counter()
            before = parameter.detach().clone()
            log, norms = train_step(model, plan, group, neighbors, rng, args, micro,
                                    optimizer, scheduler, audit=True)
            torch.cuda.synchronize(args.device)
            assert not torch.equal(before, parameter), "Optimizer did not update the audited LoRA parameter"
            logs.append({"step": step, "seconds": time.perf_counter() - start, **log, "gradient_norms": norms})
            assert all(math.isfinite(log[key]) and log[key] > 0 for key in ("clean", "pair", "sent0", "aux"))
            show_step(progress, step, log)
    optimizer.zero_grad(set_to_none=True)
    return {"micro_batch": micro, "per_step": 32, "steps": logs, **cuda_memory(args.device)}


def run_smoke(args, plan, base, initialization, neighbors, hard_info, output, signature, data_hashes):
    attempts = []
    selected_state, selected_micro = None, None
    for micro in (8, 4):
        seed_torch(args.seed)
        model = load_model(args, base, plan.tokenizer, initialization)
        try:
            result = smoke_attempt(model, plan, args, neighbors, micro)
        except torch.cuda.OutOfMemoryError as error:
            result = {"micro_batch": micro, "oom": str(error), **cuda_memory(args.device)}
        if "oom" not in result and selected_micro is None and (
                micro == 4 or result["peak_reserved_gib"] <= SMOKE_RESERVATION_LIMIT_GIB):
            selected_state = weight_state(model)
            selected_micro = micro
        attempts.append(result)
        print(f"Smoke micro-batch {micro}: allocated {result['peak_allocated_gib']:.3f} GiB, "
              f"reserved {result['peak_reserved_gib']:.3f} GiB", flush=True)
        del model
        torch.cuda.empty_cache()
    if selected_state is None:
        raise RuntimeError(f"GPU smoke could not finish at either micro-batch size: {attempts}")

    model = load_model(args, base, plan.tokenizer)
    smoke_checkpoint = output / "checkpoints" / "smoke_step_2.pt"
    save_checkpoint(smoke_checkpoint, {"schema": 1, "smoke": True, "signature": signature,
                                       "weights": selected_state, "feature_stats": plan.data.feature_stats})
    del selected_state
    restore_evaluation_checkpoint(model, plan, args, smoke_checkpoint)
    args.micro_batch = selected_micro
    args.eval_batch = min(args.eval_batch, selected_micro)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(args.device)
    model.eval()
    sources = balanced_sources(plan.data, plan.data.dedup_test, 1, args.seed + 20)
    with torch.inference_mode(), precision(model):
        inputs, mask = input_jobs(model, plan, [Job(sources[0], nocot=True), Job(sources[1], "Answer:")])
        trie_checks = verify_candidate_trie(model.llm.get_base_model(), inputs, mask, plan.paths)
    del inputs, mask
    diagnostic = validation(model, plan, args, smoke=True)
    result = full_evaluation(model, plan, args, output, smoke_checkpoint.name, sha256(smoke_checkpoint),
                             data_hashes, smoke=True)
    figure_path = output / "fig1_har_lean_m1_cpdg_v2_results.png"
    assert figure_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert result["full_test"]["clean"]["n"] == result["dedup_test"]["clean"]["n"] == 8
    assert all(row["metrics"]["n"] == 8 for row in result["full_test"]["sent0"].values())
    assert result["swap_har"]["sent1_pair_avg"]["n"] == result["hijack"]["sent1_real_stats"]["n"] == 8
    write_json(output / "smoke_verification.json", {
        "gpu": torch.cuda.get_device_name(args.device), "attempts": attempts, "selected_micro_batch": selected_micro,
        "fallback_reserved_gib_threshold": SMOKE_RESERVATION_LIMIT_GIB,
        "eval_memory": cuda_memory(args.device), "hard_neighbors": hard_info, "val": diagnostic,
        "candidate_trie": trie_checks,
        "n_test_generation": 8, "n_sent0_per_condition": 8, "n_swap_per_condition": 8,
        "n_hijack_per_condition": 8, "figure_rendered": True,
    })


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--har-dir", type=Path)
    parser.add_argument("--auto-download", action="store_true")
    parser.add_argument("--checkpoint", default=M4_SP, help="HF repo, M4_SP/HAR_SP/OFFICIAL, or local .pt")
    parser.add_argument("--base-model", default=BASE, help="HF repo or local Llama-3.2-1B snapshot")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path, help="Resume from an epoch checkpoint")
    parser.add_argument("--eval-checkpoint", type=Path, help="Evaluate one saved .pt file with --eval-only")
    parser.add_argument("--mode", choices=MODELS, default="lean-m1-cpdg-v2")
    parser.add_argument("--no-lean-m1", action="store_true")
    parser.add_argument("--dedup-train-internal", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--per-step", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--lr-enc", type=float, default=2e-4)
    parser.add_argument("--lr-proj", type=float, default=1e-4)
    parser.add_argument("--lr-lora", type=float, default=1e-4)
    parser.add_argument("--warmup-frac", type=float, default=.03)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--smoke-max-new-tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=min(6, os.cpu_count() or 1))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--cpu-selftest", action="store_true")
    actions.add_argument("--smoke-test", action="store_true")
    actions.add_argument("--eval-only", action="store_true", help="Evaluate saved weights without training")
    args = parser.parse_args()
    args.lean, args.cpdg = MODELS[args.mode]
    args.lean = args.lean and not args.no_lean_m1
    args.direct = args.mode == "direct-nocot"
    if min(args.epochs, args.patience, args.per_step, args.micro_batch, args.eval_batch,
           args.max_new_tokens, args.smoke_max_new_tokens, args.cpu_threads) < 1:
        parser.error("Epochs, patience, batch sizes, generation limits and CPU threads must be positive")
    if args.cpdg and args.micro_batch < 2:
        parser.error("CPDG-v2 needs a micro-batch of at least 2 to keep pair sides together")
    if not (0 <= args.warmup_frac < 1) or not all(math.isfinite(v) and v > 0 for v in
                                                 (args.lr_enc, args.lr_proj, args.lr_lora)):
        parser.error("Warmup fraction must be in [0,1) and all learning rates must be positive and finite")
    if args.smoke_test and (not args.lean or not args.cpdg or args.per_step != 32 or args.micro_batch != 8):
        parser.error("GPU smoke uses Lean-M1 + CPDG-v2, --per-step 32, and starts at --micro-batch 8")
    if args.resume and (args.smoke_test or args.cpu_selftest or args.eval_only):
        parser.error("--resume is for full training")
    if args.eval_checkpoint and (not args.eval_only or args.eval_checkpoint.suffix.lower() != ".pt"):
        parser.error("--eval-checkpoint requires --eval-only and a .pt file")
    return args


def main():
    from transformers import AutoTokenizer

    args = arguments()
    started = time.perf_counter()
    torch.set_num_threads(args.cpu_threads)
    if args.cpu_selftest:
        output = (args.output_dir or SMOKE_DIR / "cpu_selftest").resolve()
    elif args.smoke_test:
        output = (args.output_dir or SMOKE_DIR).resolve()
    else:
        output = (args.output_dir or ROOT / "outputs" / ("har_" + args.mode.replace("-", "_"))).resolve()
    if (args.smoke_test or args.cpu_selftest) and not output.is_relative_to(SMOKE_DIR.resolve()):
        raise ValueError(f"Local verification output must be inside {SMOKE_DIR}")
    print("[Init 1/6] Resolving HAR CSVs and Hugging Face snapshots", flush=True)
    paths = csv_paths(args.har_dir, args.auto_download)
    base = Path(args.base_model).expanduser()
    base = base.absolute() if base.is_dir() else snapshot(args.base_model)
    initialization = None if args.eval_only else official_path(args.checkpoint)
    input_dirs = [paths[0].parent, base.resolve()]
    if initialization is not None:
        input_dirs.append(initialization.parent.resolve())
    if any(output.is_relative_to(directory) or directory.is_relative_to(output) for directory in input_dirs):
        raise ValueError("Output directory must be separate from the dataset and model directories")
    if not args.resume and not (args.smoke_test or args.cpu_selftest or args.eval_only) and any(
        (output / "checkpoints").glob("epoch_*.pt")
    ):
        raise FileExistsError(f"{output} already contains epoch checkpoints; use --resume, --eval-only, "
                              "or a new output directory")
    print("[Init 2/6] Hashing read-only CSVs and cached model files", flush=True)
    base_files = sorted(p for p in base.rglob("*") if p.is_file())
    checkpoint_files = [initialization] if initialization is not None else []
    if initialization is not None and "snapshots" in initialization.parts:
        checkpoint_files = sorted(p for p in initialization.parent.rglob("*") if p.is_file())
    inputs = [*paths, *base_files, *checkpoint_files]
    evaluations = []
    if args.eval_only:
        primary = args.eval_checkpoint or output / "checkpoints" / "best_val_loss.pt"
        evaluations.append((primary, output))
        best_f1 = output / "checkpoints" / "best.pt"
        if args.eval_checkpoint is None and best_f1.is_file():
            evaluations.append((best_f1, output / "best_f1_evaluation"))
        inputs.extend(path for path, _ in evaluations)
    before = manifest(inputs)
    if len(evaluations) == 2 and before[str(primary.absolute())] == before[str(best_f1.absolute())]:
        print("best.pt has the same SHA-256 as best_val_loss.pt", flush=True)
        evaluations.pop()
    data_hashes = {"splits": {split: before[str(path.absolute())] for split, path in zip(SPLIT_SIZES, paths)},
                   "base": {path.relative_to(base).as_posix(): before[str(path.absolute())] for path in base_files}}
    definition = {key: getattr(args, key) for key in (
        "mode", "lean", "cpdg", "dedup_train_internal", "per_step", "epochs", "patience",
        "lr_enc", "lr_proj", "lr_lora", "warmup_frac", "seed", "max_new_tokens",
    )}
    signature = {"training": definition, "input_hashes": sorted(before.values())}
    if args.resume:
        args.resume = args.resume.resolve(strict=True)
        if re.fullmatch(r"epoch_[0-9]+\.pt", args.resume.name) is None:
            raise ValueError("--resume requires a numbered epoch checkpoint such as epoch_3.pt")
        inputs.append(args.resume)
        before.update(manifest([args.resume]))
    output.mkdir(parents=True, exist_ok=True)
    try:
        print("[Init 3/6] Loading official splits and fitting train-only HAR feature scales", flush=True)
        data = HARData(paths, dedup_train=args.dedup_train_internal)
        print(f"HAR rows {tuple(SPLIT_SIZES.values())}; test duplicates train={sum(data.is_dup_train.values())}, "
              f"train/val={sum(data.is_dup_train_or_val.values())}; dedup n={len(data.dedup_test):,}", flush=True)
        print("[Init 4/6] Checking neutral shells and constructing tokenizer paths", flush=True)
        shells = validate_shells(data)
        tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True, local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        assert tokenizer.is_fast and (tokenizer.bos_token_id, tokenizer.eos_token_id) == (128000, 128001)
        plan = TokenPlan(data, tokenizer)
        if args.cpu_selftest:
            print("[Init 5/6] Verifying prompt parity, pair masks, auxiliary isolation and the candidate trie on CPU",
                  flush=True)
            checks = verify_cpu(data, plan)
            print("[Init 6/6] Writing CPU verification report", flush=True)
            write_json(output / "cpu_selftest.json", {"dataset": data.audit(), "shells": shells, **checks})
        else:
            if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
                raise RuntimeError("GPU training and evaluation require CUDA; use --cpu-selftest for CPU verification")
            torch.cuda.set_device(args.device)
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("Expected a CUDA card with bfloat16 support")
            seed_torch(args.seed)
            print(f"[Init 5/6] Preparing {torch.cuda.get_device_name(args.device)}", flush=True)
            neighbors, hard_info = (hard_neighbors(plan, args.device, args.seed)
                                    if args.cpdg and not args.eval_only else ({}, None))
            if args.eval_only:
                print("[Init 6/6] Loading the base model for checkpoint evaluation", flush=True)
                model = load_model(args, base, tokenizer)
                evaluate_checkpoints(model, plan, args, evaluations, before, data_hashes)
            else:
                print("[Init 6/6] Loading official encoder/projector and attaching fresh LoRA", flush=True)
                if args.smoke_test:
                    run_smoke(args, plan, base, initialization, neighbors, hard_info, output, signature, data_hashes)
                else:
                    model = load_model(args, base, tokenizer, initialization)
                    selection = train(model, plan, args, output, signature, neighbors, hard_info)
                    evaluations = [(output / "checkpoints" / "best_val_loss.pt", output)]
                    if selection["best_loss_epoch"] != selection["best_f1_epoch"]:
                        evaluations.append((output / "checkpoints" / "best.pt", output / "best_f1_evaluation"))
                    evaluated = [path for path, _ in evaluations]
                    before.update(manifest(evaluated))
                    inputs.extend(evaluated)
                    evaluate_checkpoints(model, plan, args, evaluations, before, data_hashes)
    finally:
        print("Verifying SHA-256 of read-only inputs", flush=True)
        publish_hashes(output, inputs, before)
    print(f"Completed in {(time.perf_counter() - started):.1f}s. Absolute output path: {output}", flush=True)


if __name__ == "__main__":
    main()
