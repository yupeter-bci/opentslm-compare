"""Audit Sleep-CoT training targets using the existing M4 UV evaluation rules.

CSV indices are zero-based positions within the original split. The answer flag
tracks the literal project separator; token counts also cover recognized alternate
separators and are blank if the token spans cannot be assigned unambiguously.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

import numpy as np
from huggingface_hub import try_to_load_from_cache
from tqdm.auto import tqdm
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "src")]

from experiment.har_vs_m4.trainer import (  # noqa: E402
    configure_sleep_dataset_path,
    load_sleep_eval_parser,
)
from experiment.uv_fix.evaluate_m4_uv import (  # noqa: E402
    CANONICAL_5_CLASSES,
    EEG_BANDS_HZ,
    compute_welch_features,
    detect_physical_contradictions,
    extract_rationale_only,
)
from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import (  # noqa: E402
    SleepEDFCoTQADataset,
)

DEFAULT_TOKENIZER = "meta-llama/Llama-3.2-1B"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "method2_audit"
ANSWER_SEPARATOR = "Answer: "  # parse_sleep_cot_data.extract_answer
ALTERNATE_SEPARATOR = re.compile(
    r"\bthe correct classification (?:for this EEG data|of this EEG signal|"
    r"of this sleep stage) is:[ \t]+",
    re.IGNORECASE,
)
SOURCE_STAGES = dict(zip(("W", "N1", "N2", "N3", "REM"), CANONICAL_5_CLASSES))
SOURCE_STAGES["N4"] = SOURCE_STAGES["N3"]
STAGE_NAMES = dict(zip(CANONICAL_5_CLASSES, ("Wake", "N1", "N2", "N3", "REM")))
RULE_NAMES = (
    "C1_flatline_wave_hallucination",
    "C2_high_amp_claimed_low",
    "C3_low_amp_claimed_high",
    "C4_delta_dominant_claimed_fast",
    "C5_fast_dominant_claimed_slow_delta",
)
CSV_FIELDS = (
    "sample_idx", "gt_stage", "raw_std_uv", "raw_ptp_uv",
    *(f"rel_{band}" for band in EEG_BANDS_HZ),
    "n_contradictions", "has_hard_contradiction", "triggered_rules",
    "has_answer_sep", "cot_token_len", "ans_token_len",
)


@dataclass(frozen=True)
class TargetSplit:
    cot: tuple[int, int]
    separator: tuple[int, int]
    answer: tuple[int, int]


def load_tokenizer(source: str, allow_download: bool = False):
    path = Path(source).expanduser()
    if not path.is_dir():
        cached = try_to_load_from_cache(source, "tokenizer_config.json")
        if not isinstance(cached, str):
            if not allow_download:
                raise FileNotFoundError(
                    f"Tokenizer {source!r} is unavailable locally. "
                    "Pass --tokenizer with a local tokenizer directory."
                )
            path = source
        else:
            path = Path(cached).parent
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=not allow_download)
    if not tokenizer.is_fast or not tokenizer.eos_token:
        raise ValueError("The audit requires a fast tokenizer with a configured EOS token.")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, path.resolve() if isinstance(path, Path) else path


def split_target(text: str, canonicalize) -> tuple[str, TargetSplit | None]:
    marker_count = text.count("Answer:")
    if marker_count == 1 and ANSWER_SEPARATOR in text:
        start = text.index(ANSWER_SEPARATOR)
        end = start + len(ANSWER_SEPARATOR)
        kind = "standard"
    elif marker_count == 0:
        matches = list(ALTERNATE_SEPARATOR.finditer(text))
        if len(matches) != 1 or canonicalize(text[matches[0].end():])[0] not in STAGE_NAMES:
            return "missing or unrecognized separator", None
        start, end = matches[0].span()
        kind = "alternate"
    else:
        return "ambiguous or malformed Answer marker", None

    cot_end = len(text[:start].rstrip())
    separator_end = len(text[:end].rstrip())
    answer_start = len(text) - len(text[end:].lstrip())
    answer_end = len(text.rstrip())
    if not cot_end or answer_start >= answer_end:
        return "empty CoT or answer", None
    return kind, TargetSplit((0, cot_end), (start, separator_end), (answer_start, answer_end))


def target_token_segments(target: str, split: TargetSplit, offsets) -> list[str | None] | None:
    """Assign tokens to the audited text spans, rejecting overlap or missing characters."""
    spans = (split.cot, split.separator, split.answer)
    names = ("cot", "separator", "answer")
    segments = []
    covered = set()
    for start, end in offsets:
        touched = [
            name for name, (lo, hi) in zip(names, spans) if start < end and start < hi and end > lo
        ]
        if len(touched) > 1:
            return None
        segments.append(touched[0] if touched else None)
        if touched:
            covered.update(range(start, end))

    for start, end in spans:
        if any(i not in covered and not target[i].isspace() for i in range(start, end)):
            return None
    return segments


def target_token_lengths(tokenizer, target: str, split: TargetSplit) -> tuple[int, int] | None:
    offsets = tokenizer(target, truncation=True, return_offsets_mapping=True)["offset_mapping"]
    segments = target_token_segments(target, split, offsets)
    if segments is None:
        return None
    # Counts exclude BOS, EOS, and separator tokens. Whitespace may share a content token.
    return segments.count("cot"), segments.count("answer")


def audit_split(name: str, dataset, tokenizer, canonicalize):
    records = []
    findings = Counter()
    examples = defaultdict(list)

    def note(issue: str, index: int, gt_stage: str, text: str) -> None:
        findings[issue] += 1
        if len(examples[issue]) < 5:
            examples[issue].append((index, gt_stage, text))

    for index in tqdm(range(len(dataset)), desc=f"Auditing {name}"):
        sample = dataset[index]
        gt_stage = SOURCE_STAGES[sample["label"]]
        target = sample["answer"]
        text = target.removesuffix(tokenizer.eos_token)
        kind, split = split_target(text, canonicalize)
        lengths = None
        if split is None or kind == "alternate":
            note(kind, index, gt_stage, text[-180:])
        if split is not None:
            findings["text split"] += 1
            lengths = target_token_lengths(tokenizer, target, split)
            if lengths is None:
                note("token boundary or coverage failure", index, gt_stage, text[-180:])
            answer = text[slice(*split.answer)]
            answer_label, _ = canonicalize(answer)
            if answer_label not in STAGE_NAMES:
                note("unrecognized answer label", index, gt_stage, answer)
            elif answer_label != gt_stage:
                note("answer label disagrees with CSV", index, gt_stage, answer)

        # Match load_test_signal_table: take the unnormalized float64 data in V,
        # compute the statistics in V, then convert to uV before applying the rules.
        raw = np.asarray(sample["original_data"], dtype=np.float64)
        raw_std_uv = float(np.std(raw)) * 1e6
        raw_ptp_uv = float(np.ptp(raw)) * 1e6
        welch = compute_welch_features(raw)
        rules = detect_physical_contradictions(
            extract_rationale_only(target), raw_std_uv, raw_ptp_uv, welch
        )
        cot_len, ans_len = lengths if lengths is not None else (None, None)
        records.append({
            "sample_idx": index,
            "gt_stage": gt_stage,
            "raw_std_uv": raw_std_uv,
            "raw_ptp_uv": raw_ptp_uv,
            **{f"rel_{band}": welch[f"welch_rel_{band}"] for band in EEG_BANDS_HZ},
            "n_contradictions": len(rules),
            "has_hard_contradiction": int(bool(rules)),
            "triggered_rules": ";".join(rules),
            "has_answer_sep": int(ANSWER_SEPARATOR in text),
            "cot_token_len": cot_len,
            "ans_token_len": ans_len,
        })
    return records, findings, examples


def count_and_rate(count: int, total: int) -> str:
    return f"{count} ({count / total:.2%})" if total else f"{count} (n/a)"


def print_physics_tables(audits) -> None:
    print("\nTable 1. Hard contradictions by split and annotated stage")
    print("| Split | Stage | Total | Clean | Hard | 0 rules | 1 rule | >=2 rules |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for split, (records, _, _) in audits.items():
        by_stage = defaultdict(Counter)
        for row in records:
            count = row["n_contradictions"]
            by_stage[row["gt_stage"]][count] += 1
            by_stage["All"][count] += 1
        for stage, label in (*STAGE_NAMES.items(), ("All", "All")):
            histogram = by_stage[stage]
            total = sum(histogram.values())
            zero, one = histogram[0], histogram[1]
            print(
                f"| {split} | {label} | {total} | {count_and_rate(zero, total)} | "
                f"{count_and_rate(total - zero, total)} | {zero} | {one} | {total - zero - one} |"
            )

    print("\nTable 2. Existing physical rules, sorted by train triggers")
    frequencies = {
        split: Counter(rule for row in records for rule in row["triggered_rules"].split(";") if rule)
        for split, (records, _, _) in audits.items()
    }
    print("| Rule | Train | Val |")
    print("|---|---:|---:|")
    for rule in sorted(RULE_NAMES, key=lambda name: (-frequencies["train"][name], name)):
        columns = [count_and_rate(frequencies[s][rule], len(audits[s][0])) for s in ("train", "val")]
        print(f"| {rule} | {' | '.join(columns)} |")


def print_answer_table(audits) -> None:
    print("\nTable 3. Answer separators and full-target token boundaries")
    print("| Split | Total | Exact `Answer: ` | Alternate | Text split | Token-aligned | "
          "CoT mean / median | Answer mean / median |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for split, (records, findings, _) in audits.items():
        total = len(records)
        standard = sum(row["has_answer_sep"] for row in records)
        cot = [row["cot_token_len"] for row in records if row["cot_token_len"] is not None]
        answer = [row["ans_token_len"] for row in records if row["ans_token_len"] is not None]
        cot_stats = f"{mean(cot):.2f} / {median(cot):g}" if cot else "n/a"
        answer_stats = f"{mean(answer):.2f} / {median(answer):g}" if answer else "n/a"
        print(
            f"| {split} | {total} | {count_and_rate(standard, total)} | "
            f"{count_and_rate(findings['alternate'], total)} | "
            f"{count_and_rate(findings['text split'], total)} | {count_and_rate(len(cot), total)} | "
            f"{cot_stats} | {answer_stats} |"
        )
    print("\nExamples of format exceptions and target-label disagreements (split-local sample_idx)")
    for split, (_, findings, examples) in audits.items():
        if not examples:
            print(f"  {split}: none")
        for issue, rows in examples.items():
            print(f"  {split}: {issue} ({findings[issue]})")
            for index, stage, excerpt in rows:
                print(f"    sample_idx={index} gt_stage={STAGE_NAMES[stage]} target={excerpt!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-csv", help="Path to the existing Sleep-CoT CSV")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="Cached model ID or local tokenizer directory")
    parser.add_argument("--allow-tokenizer-download", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    csv_path = configure_sleep_dataset_path(args.sleep_csv)
    if not csv_path.is_file():
        parser.error(f"Pass --sleep-csv with an existing file. Checked {csv_path}")
    tokenizer, tokenizer_path = load_tokenizer(args.tokenizer, args.allow_tokenizer_download)
    output_dir = args.output_dir.expanduser().resolve()
    eval_parser = load_sleep_eval_parser()
    print(f"Sleep-CoT CSV: {csv_path}")
    print(f"Tokenizer: {tokenizer_path}")
    print(f"Output directory: {output_dir}")

    train = SleepEDFCoTQADataset("train", EOS_TOKEN=tokenizer.eos_token, stats_unit="uv")
    val = SleepEDFCoTQADataset("validation", EOS_TOKEN=tokenizer.eos_token)
    audits = {
        name: audit_split(name, dataset, tokenizer, eval_parser._canonicalize_label)
        for name, dataset in (("train", train), ("val", val))
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, (records, _, _) in audits.items():
        path = output_dir / f"{name}_phys_audit.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(records)
        print(f"Wrote {len(records)} rows to {path}")
    print_physics_tables(audits)
    print_answer_table(audits)


if __name__ == "__main__":
    main()
