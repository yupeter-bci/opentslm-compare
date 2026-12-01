#!/usr/bin/env python3
"""
Post-training 930-sample CSV exporter & 1-vs-1 Markdown comparison report generator
for `sleep_from_m4_uv` vs `sleep_from_m4`.

Outputs:
  1. Full 930-row test CSV for `sleep_from_m4_uv` (and `sleep_from_m4` if present) with:
       sample_id, gt, pred, correct, rationale, rationale_masked, prompt_stats_text,
       raw_std, raw_ptp, raw_std_uv, raw_ptp_uv, ptp_stratum,
       welch_rel_delta, welch_rel_theta, welch_rel_alpha, welch_rel_sigma, welch_rel_beta,
       welch_delta_theta_ratio, welch_dominant_band, has_contradiction, contradiction_reasons
  2. Comprehensive 1-vs-1 Markdown report (`m4_vs_m4_uv_report.md`) covering:
       - Overall Accuracy, Macro-F1, Weighted-F1, Cohen's kappa, Best Val Loss, Exact McNemar p-value
       - 5-class Precision / Recall / F1 & full Confusion Matrices (highlighting N3 Recall & N3->N2 errors)
       - Stratified Accuracy by raw_ptp (Normal <=500 uV / High-amp >500 uV / Flatline 0 uV)
       - Rationale deduplication (unique rationale_masked count, Top-1 & Top-5 template shares)
       - Hard physical feature contradiction rate comparison (overall & per-rule breakdown)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiment.har_vs_m4.trainer import (  # noqa: E402
    STAGE_NAME,
    configure_sleep_dataset_path,
    load_sleep_eval_parser,
)

FS_HZ = 50.0  # 1500 points per 30-second SleepEDF epoch
CANONICAL_5_CLASSES = [
    "Wake",
    "Non-REM stage 1",
    "Non-REM stage 2",
    "Non-REM stage 3",
    "REM sleep",
]

EEG_BANDS_HZ: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 24.5),
}

_STAGE_MASK_RE = re.compile(
    r"\b(?:"
    r"non[-\s]?rem(?:\s+sleep)?(?:\s+stage\s*[1-4])?"
    r"|nrem(?:\s+stage\s*[1-4])?"
    r"|stage\s*[1-4](?:\s+sleep)?"
    r"|rem\s+sleep"
    r"|rapid\s+eye\s+movement(?:\s+sleep)?"
    r"|wakefulness|awake|waking|wake"
    r"|movement(?:\s+time)?"
    r")\b",
    flags=re.IGNORECASE,
)
_NUM_MASK_RE = re.compile(
    r"(?<![a-zA-Z])[-+]?\d+(?:\.\d+)?(?:\s*(?:uv|µv|mv|v|hz|s|sec|seconds|%))?(?![a-zA-Z])",
    flags=re.IGNORECASE,
)
_EOS_CLEAN_RE = re.compile(r"<\|.*?\|>|<eos>$", flags=re.IGNORECASE)

_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|not|without|lack|lacks|lacking|absence\s+of|free\s+of|minimal|neither|nor|rather\s+than|instead\s+of|unlikely\s+to\s+have)\b",
    flags=re.IGNORECASE,
)


def extract_rationale_only(generated_text: str) -> str:
    """Extract clean CoT reasoning text prior to 'Answer:'."""
    cleaned = _EOS_CLEAN_RE.sub("", str(generated_text or "")).strip()
    if "Answer:" in cleaned:
        cleaned = cleaned.rsplit("Answer:", 1)[0].strip()
    return " ".join(cleaned.split())


def mask_rationale_template(rationale: str) -> str:
    """Normalize rationale by masking sleep stage names and numeric literals."""
    text = rationale.lower().strip()
    text = _STAGE_MASK_RE.sub("<stage>", text)
    text = _NUM_MASK_RE.sub("<num>", text)
    text = re.sub(r"\s+", " ", text).strip(" .,;:-")
    return text


def _has_affirmative_match(text: str, pattern: str, window: int = 48) -> bool:
    """Return True if `pattern` appears in `text` WITHOUT a negation cue in the preceding window."""
    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
        start = max(0, m.start() - window)
        prefix = text[start : m.start()]
        # Limit prefix to the current clause (after last sentence/clause delimiter)
        for sep in (".", ";", "!", "?", " but ", " however ", " whereas ", " although "):
            pos = prefix.lower().rfind(sep)
            if pos != -1:
                prefix = prefix[pos + len(sep) :]
        if not _NEGATION_PREFIX_RE.search(prefix):
            return True
    return False


def detect_physical_contradictions(
    rationale: str,
    raw_std_uv: float,
    raw_ptp_uv: float,
    band_ratios: Dict[str, float],
) -> List[str]:
    """
    Evaluate deterministic, negation-aware physical contradiction rules between
    the ground-truth 30-second EEG signal physics and claims in `rationale`.
    """
    reasons: List[str] = []
    if not rationale:
        return reasons

    # C1: Electrode flatline (0 uV) yet claims active physiological oscillations/waves/bursts
    if raw_ptp_uv == 0.0:
        if _has_affirmative_match(
            rationale,
            r"\b(?:oscillations|spindles|k-complexes|slow\s+waves|delta\s+waves|alpha\s+waves|"
            r"theta\s+waves|bursts|high[-\s]amplitude|rapid\s+fluctuations|erratic\s+changes)\b",
        ):
            reasons.append("C1_flatline_wave_hallucination")
        return reasons

    # C2: High-amplitude signal (raw_std > 40 uV or raw_ptp > 250 uV) claimed as low/minimal amplitude
    if raw_std_uv > 40.0 or raw_ptp_uv > 250.0:
        if _has_affirmative_match(
            rationale,
            r"\b(?:low[-\s]amplitude|low[-\s]voltage|small\s+amplitude|minimal\s+amplitude|"
            r"subtle\s+(?:and\s+gradual\s+)?fluctuations)\b",
        ):
            reasons.append("C2_high_amp_claimed_low")

    # C3: Very low-amplitude signal (raw_std < 12 uV and raw_ptp < 80 uV) claimed as high amplitude / large waves
    if raw_std_uv < 12.0 and raw_ptp_uv < 80.0:
        if _has_affirmative_match(
            rationale,
            r"\b(?:high[-\s]amplitude|large\s+(?:slow\s+)?waves|prominent\s+(?:delta|slow\s+waves)|"
            r"marked\s+amplitude\s+spikes|pronounced\s+high[-\s]amplitude)\b",
        ):
            reasons.append("C3_low_amp_claimed_high")

    # C4: Strong delta-dominant slow-wave signal (rel_delta >= 0.70, alpha+beta < 0.10) claimed as high-frequency/rapid
    rel_delta = band_ratios["welch_rel_delta"]
    rel_fast = band_ratios["welch_rel_alpha"] + band_ratios["welch_rel_beta"]
    if rel_delta >= 0.70 and rel_fast < 0.10:
        if _has_affirmative_match(
            rationale,
            r"\b(?:higher\s+frequency\s+oscillations|high[-\s]frequency\s+(?:oscillations|activity|components)|"
            r"rapid\s+(?:and\s+erratic\s+)?(?:changes|fluctuations|oscillations)|predominantly\s+beta|predominantly\s+alpha)\b",
        ):
            reasons.append("C4_delta_dominant_claimed_fast")

    # C5: Fast-activity dominant epoch (rel_delta < 0.25 and alpha+beta >= 0.40) claimed as delta/slow-wave dominant
    if rel_delta < 0.25 and rel_fast >= 0.40:
        if _has_affirmative_match(
            rationale,
            r"\b(?:dominated\s+by\s+(?:slow|delta)|predominantly\s+(?:slow|delta)|"
            r"prominent\s+(?:slow|delta)\s+waves|high[-\s]amplitude\s+slow\s+waves)\b",
        ):
            reasons.append("C5_fast_dominant_claimed_slow_delta")

    return reasons


def compute_welch_features(raw_series_v: np.ndarray) -> Dict[str, Any]:
    """Compute Welch relative band powers (0.5-24.5 Hz, fs=50 Hz) on microvolt series."""
    series_uv = np.asarray(raw_series_v, dtype=np.float64) * 1e6
    if np.ptp(series_uv) == 0.0:
        return {
            "welch_rel_delta": 0.0,
            "welch_rel_theta": 0.0,
            "welch_rel_alpha": 0.0,
            "welch_rel_sigma": 0.0,
            "welch_rel_beta": 0.0,
            "welch_delta_theta_ratio": 0.0,
            "welch_dominant_band": "flatline",
        }

    freqs, psd = sp_signal.welch(
        series_uv - np.mean(series_uv),
        fs=FS_HZ,
        nperseg=min(256, len(series_uv)),
    )
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")

    band_powers: Dict[str, float] = {}
    for band_name, (f_lo, f_hi) in EEG_BANDS_HZ.items():
        mask = (freqs >= f_lo) & (freqs < f_hi if band_name != "beta" else freqs <= f_hi)
        band_powers[band_name] = float(trapz_fn(psd[mask], freqs[mask])) if np.any(mask) else 0.0

    total_power = sum(band_powers.values())
    if total_power <= 0.0:
        return {
            "welch_rel_delta": 0.0,
            "welch_rel_theta": 0.0,
            "welch_rel_alpha": 0.0,
            "welch_rel_sigma": 0.0,
            "welch_rel_beta": 0.0,
            "welch_delta_theta_ratio": 0.0,
            "welch_dominant_band": "flatline",
        }

    rels = {f"welch_rel_{k}": band_powers[k] / total_power for k in EEG_BANDS_HZ}
    dom_band = max(EEG_BANDS_HZ.keys(), key=lambda k: band_powers[k])
    dt_ratio = band_powers["delta"] / (band_powers["theta"] + 1e-12)
    return {
        **rels,
        "welch_delta_theta_ratio": float(dt_ratio),
        "welch_dominant_band": dom_band,
    }


def classify_ptp_stratum(raw_ptp_uv: float) -> str:
    if raw_ptp_uv == 0.0:
        return "flatline_0uV"
    if raw_ptp_uv > 500.0:
        return "high_gt_500uV"
    return "normal_le_500uV"


def load_test_signal_table(sleep_csv: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load the 930 test samples' raw EEG physics & Welch ratios from `SleepEDFCoTQADataset`."""
    configure_sleep_dataset_path(sleep_csv)
    from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import (
        SleepEDFCoTQADataset,
    )

    parser_mod = load_sleep_eval_parser()
    ds_test = SleepEDFCoTQADataset(split="test", EOS_TOKEN="")
    signal_rows: List[Dict[str, Any]] = []
    for idx in range(len(ds_test)):
        sample = ds_test[idx]
        raw = np.asarray(sample["original_data"], dtype=np.float64)
        raw_std = float(np.std(raw))
        raw_ptp = float(np.ptp(raw))
        raw_std_uv = raw_std * 1e6
        raw_ptp_uv = raw_ptp * 1e6
        gt_raw = parser_mod.extract_answer(sample["answer"])
        gt_canon, _ = parser_mod._canonicalize_label(gt_raw)
        welch = compute_welch_features(raw)
        signal_rows.append(
            {
                "sample_id": idx,
                "expected_gt": gt_canon,
                "raw_std": raw_std,
                "raw_ptp": raw_ptp,
                "raw_std_uv": raw_std_uv,
                "raw_ptp_uv": raw_ptp_uv,
                "ptp_stratum": classify_ptp_stratum(raw_ptp_uv),
                **welch,
            }
        )
    return signal_rows


def read_best_val_loss(exp_dir: Path) -> Tuple[Optional[float], Optional[int]]:
    """Read minimum validation loss and its epoch from `loss_history.txt`."""
    loss_file = exp_dir / STAGE_NAME / "checkpoints" / "loss_history.txt"
    best_val: Optional[float] = None
    best_ep: Optional[int] = None
    if loss_file.is_file():
        with open(loss_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 3 and parts[0].isdigit():
                    ep = int(parts[0])
                    val = float(parts[2])
                    if best_val is None or val + 1e-4 < best_val:
                        best_val = val
                        best_ep = ep
    return best_val, best_ep


def build_experiment_records(
    exp_dir: Path,
    signal_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    pred_path = exp_dir / STAGE_NAME / "results" / "test_predictions.jsonl"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Missing test_predictions.jsonl: {pred_path}")

    parser_mod = load_sleep_eval_parser()
    raw_preds = [
        json.loads(line)
        for line in open(pred_path, "r", encoding="utf-8")
        if line.strip()
    ]
    if len(raw_preds) != len(signal_rows):
        raise RuntimeError(
            f"Sample count mismatch between {pred_path} ({len(raw_preds)}) "
            f"and SleepEDF test split ({len(signal_rows)})."
        )

    records: List[Dict[str, Any]] = []
    for idx, (pred_obj, sig) in enumerate(zip(raw_preds, signal_rows)):
        gen_text = pred_obj.get("generated", "")
        gold_text = pred_obj.get("gold", "")
        gt_canon, _ = parser_mod._canonicalize_label(parser_mod.extract_answer(gold_text))
        if gt_canon != sig["expected_gt"]:
            raise RuntimeError(
                f"Test sample ordering mismatch at sample_id={idx}: "
                f"jsonl gt='{gt_canon}' vs dataset gt='{sig['expected_gt']}'"
            )

        pred_canon, pred_supported = parser_mod._canonicalize_label(
            parser_mod.extract_answer(gen_text)
        )
        ts_texts = pred_obj.get("time_series_text") or [""]
        prompt_stats_text = ts_texts[0] if isinstance(ts_texts, list) and ts_texts else str(ts_texts)

        rationale = extract_rationale_only(gen_text)
        rationale_masked = mask_rationale_template(rationale)
        contradictions = detect_physical_contradictions(
            rationale=rationale,
            raw_std_uv=sig["raw_std_uv"],
            raw_ptp_uv=sig["raw_ptp_uv"],
            band_ratios=sig,
        )

        records.append(
            {
                "sample_id": idx,
                "gt": gt_canon,
                "pred": pred_canon,
                "pred_supported": int(bool(pred_supported)),
                "correct": int(pred_canon == gt_canon),
                "rationale": rationale,
                "rationale_masked": rationale_masked,
                "prompt_stats_text": prompt_stats_text,
                "raw_std": sig["raw_std"],
                "raw_ptp": sig["raw_ptp"],
                "raw_std_uv": round(sig["raw_std_uv"], 4),
                "raw_ptp_uv": round(sig["raw_ptp_uv"], 4),
                "ptp_stratum": sig["ptp_stratum"],
                "welch_rel_delta": round(sig["welch_rel_delta"], 6),
                "welch_rel_theta": round(sig["welch_rel_theta"], 6),
                "welch_rel_alpha": round(sig["welch_rel_alpha"], 6),
                "welch_rel_sigma": round(sig["welch_rel_sigma"], 6),
                "welch_rel_beta": round(sig["welch_rel_beta"], 6),
                "welch_delta_theta_ratio": round(sig["welch_delta_theta_ratio"], 6),
                "welch_dominant_band": sig["welch_dominant_band"],
                "has_contradiction": int(len(contradictions) > 0),
                "contradiction_reasons": ";".join(contradictions),
            }
        )
    return records


def export_records_csv(records: List[Dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "gt",
        "pred",
        "correct",
        "rationale",
        "rationale_masked",
        "prompt_stats_text",
        "raw_std",
        "raw_ptp",
        "raw_std_uv",
        "raw_ptp_uv",
        "ptp_stratum",
        "welch_rel_delta",
        "welch_rel_theta",
        "welch_rel_alpha",
        "welch_rel_sigma",
        "welch_rel_beta",
        "welch_delta_theta_ratio",
        "welch_dominant_band",
        "has_contradiction",
        "contradiction_reasons",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def summarize_single_experiment(
    exp_dir: Path, records: List[Dict[str, Any]]
) -> Dict[str, Any]:
    n = len(records)
    y_true = [r["gt"] for r in records]
    y_pred_oov = [r["pred"] if r["pred"] in CANONICAL_5_CLASSES else "<OOV>" for r in records]
    has_oov = "<OOV>" in y_pred_oov
    cm_labels = CANONICAL_5_CLASSES + (["<OOV>"] if has_oov else [])
    cm = confusion_matrix(y_true, y_pred_oov, labels=cm_labels)

    # Compute official per-class TP/FP/FN matching OpenTSLM's parse_sleep_cot_data.py
    per_class: Dict[str, Dict[str, Any]] = {}
    for idx_c, cls_name in enumerate(CANONICAL_5_CLASSES):
        tp = int(cm[idx_c, idx_c])
        fn = int(cm[idx_c, :].sum() - tp)
        fp = int(cm[:, idx_c].sum() - tp)
        support = int(cm[idx_c, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls_name] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
        }

    macro_f1 = float(np.mean([v["f1"] for v in per_class.values()]))
    weighted_f1 = float(
        f1_score(
            y_true,
            y_pred_oov,
            labels=CANONICAL_5_CLASSES,
            average="weighted",
            zero_division=0,
        )
    )
    kappa = float(cohen_kappa_score(y_true, y_pred_oov))
    correct_count = sum(r["correct"] for r in records)
    acc = correct_count / n if n > 0 else 0.0

    best_val_loss, best_epoch = read_best_val_loss(exp_dir)

    # N3 -> N2 specific tracking
    n3_idx = CANONICAL_5_CLASSES.index("Non-REM stage 3")
    n2_idx = CANONICAL_5_CLASSES.index("Non-REM stage 2")
    n3_to_n2 = int(cm[n3_idx, n2_idx])

    # Stratified accuracy by raw_ptp
    strata_stats: Dict[str, Dict[str, Any]] = {}
    for stratum in ("normal_le_500uV", "high_gt_500uV", "flatline_0uV"):
        sub = [r for r in records if r["ptp_stratum"] == stratum]
        c = sum(r["correct"] for r in sub)
        strata_stats[stratum] = {
            "total": len(sub),
            "correct": c,
            "accuracy": (c / len(sub)) if sub else 0.0,
        }

    # Template deduplication stats
    masked_counter = Counter(r["rationale_masked"] for r in records)
    raw_unique = len({r["rationale"] for r in records})
    top1_count = masked_counter.most_common(1)[0][1] if masked_counter else 0
    top5_count = sum(cnt for _, cnt in masked_counter.most_common(5))

    # Contradiction stats
    contradiction_count = sum(r["has_contradiction"] for r in records)
    rule_counter: Counter[str] = Counter()
    for r in records:
        if r["contradiction_reasons"]:
            for tag in r["contradiction_reasons"].split(";"):
                if tag:
                    rule_counter[tag] += 1

    return {
        "total": n,
        "correct": correct_count,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "kappa": kappa,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "per_class": per_class,
        "cm_labels": cm_labels,
        "cm": cm.tolist(),
        "n3_recall": per_class["Non-REM stage 3"]["recall"],
        "n3_tp": per_class["Non-REM stage 3"]["tp"],
        "n3_support": per_class["Non-REM stage 3"]["support"],
        "n3_to_n2": n3_to_n2,
        "strata": strata_stats,
        "unique_masked": len(masked_counter),
        "unique_raw_rationale": raw_unique,
        "top1_share": (top1_count / n) if n else 0.0,
        "top5_share": (top5_count / n) if n else 0.0,
        "top3_templates": masked_counter.most_common(3),
        "contradiction_count": contradiction_count,
        "contradiction_rate": (contradiction_count / n) if n else 0.0,
        "contradiction_by_rule": dict(rule_counter),
    }


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2.0 * sum(comb(n, i) * (0.5**n) for i in range(k + 1))
    return min(1.0, float(p))


def format_cm_markdown(title: str, labels: List[str], cm: List[List[int]]) -> str:
    short_map = {
        "Wake": "Wake",
        "Non-REM stage 1": "N1",
        "Non-REM stage 2": "N2",
        "Non-REM stage 3": "N3",
        "REM sleep": "REM",
        "<OOV>": "OOV",
    }
    cols = [short_map.get(l, l) for l in labels]
    lines = [
        f"#### {title}",
        "",
        "| 真实 \\ 预测 | " + " | ".join(cols) + " | 真实总数 |",
        "| :--- | " + " | ".join([":---:"] * len(cols)) + " | :---: |",
    ]
    for r_idx, row_vals in enumerate(cm):
        if labels[r_idx] == "<OOV>" and sum(row_vals) == 0:
            continue
        r_name = short_map.get(labels[r_idx], labels[r_idx])
        formatted_cells = [
            f"**{v}**" if r_idx == c_idx else str(v)
            for c_idx, v in enumerate(row_vals)
        ]
        lines.append(
            f"| **{r_name}** | " + " | ".join(formatted_cells) + f" | {sum(row_vals)} |"
        )
    return "\n".join(lines)


def build_comparison_markdown(
    base_stats: Dict[str, Any],
    uv_stats: Dict[str, Any],
    base_records: List[Dict[str, Any]],
    uv_records: List[Dict[str, Any]],
) -> str:
    both_ok = sum(a["correct"] == 1 and b["correct"] == 1 for a, b in zip(base_records, uv_records))
    uv_only = sum(a["correct"] == 0 and b["correct"] == 1 for a, b in zip(base_records, uv_records))
    base_only = sum(a["correct"] == 1 and b["correct"] == 0 for a, b in zip(base_records, uv_records))
    both_bad = sum(a["correct"] == 0 and b["correct"] == 0 for a, b in zip(base_records, uv_records))
    p_val = exact_mcnemar_pvalue(uv_only, base_only)

    def fmt_val_loss(s: Dict[str, Any]) -> str:
        if s["best_val_loss"] is None:
            return "N/A"
        return f"{s['best_val_loss']:.4f} (Ep {s['best_epoch']})"

    d_acc = (uv_stats["accuracy"] - base_stats["accuracy"]) * 100.0
    d_mf1 = uv_stats["macro_f1"] - base_stats["macro_f1"]
    d_wf1 = uv_stats["weighted_f1"] - base_stats["weighted_f1"]
    d_kap = uv_stats["kappa"] - base_stats["kappa"]
    d_n3_rec = (uv_stats["n3_recall"] - base_stats["n3_recall"]) * 100.0
    d_n3_n2 = uv_stats["n3_to_n2"] - base_stats["n3_to_n2"]

    lines = [
        "# Sleep-CoT 单变量修复对比报告：`sleep_from_m4` (`v`) vs `sleep_from_m4_uv` (`uV`)",
        "",
        "## 1. 总体指标与配对显著性检验 ($N = 930$)",
        "",
        "| 指标 | `sleep_from_m4` (原 `.4f` V) | `sleep_from_m4_uv` (`.2f` uV) | 变化 $\\Delta$ (`uv - v`) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Accuracy** | {base_stats['accuracy']*100:.2f}% ({base_stats['correct']}/930) | **{uv_stats['accuracy']*100:.2f}%** ({uv_stats['correct']}/930) | **{d_acc:+.2f}%** ({uv_stats['correct'] - base_stats['correct']:+d} 条) |",
        f"| **Macro-F1** | {base_stats['macro_f1']:.4f} | **{uv_stats['macro_f1']:.4f}** | **{d_mf1:+.4f}** |",
        f"| **Weighted-F1** | {base_stats['weighted_f1']:.4f} | **{uv_stats['weighted_f1']:.4f}** | **{d_wf1:+.4f}** |",
        f"| **Cohen's $\\kappa$** | {base_stats['kappa']:.4f} | **{uv_stats['kappa']:.4f}** | **{d_kap:+.4f}** |",
        f"| **最佳 Val Loss** | {fmt_val_loss(base_stats)} | {fmt_val_loss(uv_stats)} | {(uv_stats['best_val_loss'] - base_stats['best_val_loss']):+.4f} |"
        if (base_stats["best_val_loss"] is not None and uv_stats["best_val_loss"] is not None)
        else f"| **最佳 Val Loss** | {fmt_val_loss(base_stats)} | {fmt_val_loss(uv_stats)} | — |",
        f"| **双侧 Exact McNemar $p$ 值** | — | — | **$p = {p_val:.6f}$** (`uv` 独对 {uv_only} vs `v` 独对 {base_only}) |",
        "",
        f"- **2×2 配对统计**：同对 `{both_ok}` 条 | 仅 `sleep_from_m4_uv` 对 `{uv_only}` 条 | 仅 `sleep_from_m4` 对 `{base_only}` 条 | 同错 `{both_bad}` 条。",
        "",
        "---",
        "",
        "## 2. 五类逐类指标与混淆矩阵（重点关注 N3 慢波期）",
        "",
        f"> **重点指标高亮（N3 慢波期幅值敏感性）**：\n"
        f"> - **N3 Recall**：`{base_stats['n3_recall']*100:.2f}%` ({base_stats['n3_tp']}/{base_stats['n3_support']}) $\\rightarrow$ **`{uv_stats['n3_recall']*100:.2f}%` ({uv_stats['n3_tp']}/{uv_stats['n3_support']})**（**{d_n3_rec:+.2f}%**）\n"
        f"> - **N3 $\\rightarrow$ N2 误判样本数**：`{base_stats['n3_to_n2']}` 条 $\\rightarrow$ **`{uv_stats['n3_to_n2']}` 条**（**{d_n3_n2:+d} 条**）",
        "",
        "| 睡眠分期 (Support) | `m4` P | `m4` R | `m4` F1 | `m4_uv` P | `m4_uv` R | `m4_uv` F1 | $\\Delta$ Recall | $\\Delta$ F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cls_name in CANONICAL_5_CLASSES:
        b_c = base_stats["per_class"][cls_name]
        u_c = uv_stats["per_class"][cls_name]
        bold = "**" if cls_name == "Non-REM stage 3" else ""
        lines.append(
            f"| {bold}{cls_name}{bold} ({b_c['support']}) | "
            f"{b_c['precision']:.4f} | {b_c['recall']:.4f} | {b_c['f1']:.4f} | "
            f"{u_c['precision']:.4f} | {bold}{u_c['recall']:.4f}{bold} | {bold}{u_c['f1']:.4f}{bold} | "
            f"{(u_c['recall'] - b_c['recall'])*100:+.2f}% | {u_c['f1'] - b_c['f1']:+.4f} |"
        )

    lines.extend(
        [
            "",
            format_cm_markdown("2.1 基线 `sleep_from_m4` (`v`) 混淆矩阵", base_stats["cm_labels"], base_stats["cm"]),
            "",
            format_cm_markdown("2.2 修复组 `sleep_from_m4_uv` (`uV`) 混淆矩阵", uv_stats["cm_labels"], uv_stats["cm"]),
            "",
            "---",
            "",
            "## 3. 按原始峰峰值幅值 (`raw_ptp`) 分层准确率对比",
            "",
            "| 幅值分层 (`raw_ptp`) | 测试集条数 $n$ | `sleep_from_m4` 准确率 | `sleep_from_m4_uv` 准确率 | 变化 $\\Delta$ |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )

    stratum_labels = [
        ("normal_le_500uV", "正常生理幅值 (`0 < raw_ptp <= 500 uV`)"),
        ("high_gt_500uV", "高幅波动/伪迹 (`raw_ptp > 500 uV`)"),
        ("flatline_0uV", "电极纯平线 (`raw_ptp == 0 uV`)"),
    ]
    for key, label in stratum_labels:
        bs = base_stats["strata"][key]
        us = uv_stats["strata"][key]
        lines.append(
            f"| {label} | {bs['total']} | "
            f"{bs['accuracy']*100:.2f}% ({bs['correct']}/{bs['total']}) | "
            f"**{us['accuracy']*100:.2f}%** ({us['correct']}/{us['total']}) | "
            f"**{(us['accuracy'] - bs['accuracy'])*100:+.2f}%** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. 推理文本去重统计（模板多样性）与物理特征矛盾率",
            "",
            "### 4.1 推理模板去重统计（`rationale_masked`）",
            "",
            "| 模板多样性指标 ($N=930$) | `sleep_from_m4` (`v`) | `sleep_from_m4_uv` (`uV`) | 变化 $\\Delta$ |",
            "| :--- | :---: | :---: | :---: |",
            f"| **唯一 `rationale_masked` 数量** | {base_stats['unique_masked']} ({base_stats['unique_masked']/930*100:.2f}%) | **{uv_stats['unique_masked']}** ({uv_stats['unique_masked']/930*100:.2f}%) | **{uv_stats['unique_masked'] - base_stats['unique_masked']:+d}** |",
            f"| **唯一原始 `rationale` 数量** | {base_stats['unique_raw_rationale']} | **{uv_stats['unique_raw_rationale']}** | **{uv_stats['unique_raw_rationale'] - base_stats['unique_raw_rationale']:+d}** |",
            f"| **Top-1 高频模板占比**（越低越不坍缩） | {base_stats['top1_share']*100:.2f}% | **{uv_stats['top1_share']*100:.2f}%** | **{(uv_stats['top1_share'] - base_stats['top1_share'])*100:+.2f}%** |",
            f"| **Top-5 高频模板累计占比**（越低越多样） | {base_stats['top5_share']*100:.2f}% | **{uv_stats['top5_share']*100:.2f}%** | **{(uv_stats['top5_share'] - base_stats['top5_share'])*100:+.2f}%** |",
            "",
            "### 4.2 硬性物理特征矛盾率对比（否定词感知检测）",
            "",
            "| 物理矛盾规则 | 触发判据摘要 | `sleep_from_m4` (`v`) | `sleep_from_m4_uv` (`uV`) | 变化 $\\Delta$ |",
            "| :--- | :--- | :---: | :---: | :---: |",
            f"| **总矛盾样本数 / 矛盾率** | 任一硬性物理规则触发 | {base_stats['contradiction_count']}/930 ({base_stats['contradiction_rate']*100:.2f}%) | **{uv_stats['contradiction_count']}/930 ({uv_stats['contradiction_rate']*100:.2f}%)** | **{(uv_stats['contradiction_rate'] - base_stats['contradiction_rate'])*100:+.2f}%** |",
        ]
    )

    rule_meta = [
        ("C1_flatline_wave_hallucination", "`raw_ptp == 0 uV` 纯平线却声称存在振荡/脑电波"),
        ("C2_high_amp_claimed_low", "`raw_std > 40 uV` 或 `ptp > 250 uV` 高幅信号却声称低幅/微弱波动"),
        ("C3_low_amp_claimed_high", "`raw_std < 12 uV` 且 `ptp < 80 uV` 低幅信号却正向声称高幅/大慢波"),
        ("C4_delta_dominant_claimed_fast", "Welch `rel_delta >= 0.70` 强慢波主导却正向声称高频/快速振荡"),
        ("C5_fast_dominant_claimed_slow_delta", "`rel_delta < 0.25` 且 `alpha+beta >= 0.40` 快波主导却声称慢波主导"),
    ]
    for r_key, r_desc in rule_meta:
        bc = base_stats["contradiction_by_rule"].get(r_key, 0)
        uc = uv_stats["contradiction_by_rule"].get(r_key, 0)
        lines.append(f"| `{r_key}` | {r_desc} | {bc} | **{uc}** | {uc - bc:+d} |")

    lines.append("")
    return "\n".join(lines)


def run_post_evaluation(
    uv_exp_dir: Path,
    base_exp_dir: Optional[Path] = None,
    sleep_csv: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir = output_dir or uv_exp_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 78)
    print("🔬 Running Post-Training 930-Sample CSV Export & 1-vs-1 Comparison Analysis")
    print("=" * 78)
    signal_rows = load_test_signal_table(sleep_csv)

    uv_records = build_experiment_records(uv_exp_dir, signal_rows)
    uv_csv = out_dir / f"{uv_exp_dir.name}_test_930.csv"
    export_records_csv(uv_records, uv_csv)
    uv_stats = summarize_single_experiment(uv_exp_dir, uv_records)
    print(f"✅ Exported 930-sample CSV for '{uv_exp_dir.name}' -> {uv_csv}")

    result_bundle: Dict[str, Any] = {
        "uv_csv": str(uv_csv),
        "uv_stats": uv_stats,
    }

    if base_exp_dir is not None:
        base_pred = base_exp_dir / STAGE_NAME / "results" / "test_predictions.jsonl"
        if base_pred.is_file():
            base_records = build_experiment_records(base_exp_dir, signal_rows)
            base_csv = out_dir / f"{base_exp_dir.name}_test_930.csv"
            export_records_csv(base_records, base_csv)
            base_stats = summarize_single_experiment(base_exp_dir, base_records)
            md_report = build_comparison_markdown(
                base_stats=base_stats,
                uv_stats=uv_stats,
                base_records=base_records,
                uv_records=uv_records,
            )
            report_path = out_dir / "m4_vs_m4_uv_report.md"
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(md_report)
            summary_json_path = out_dir / "m4_vs_m4_uv_comparison.json"
            with open(summary_json_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"baseline": base_stats, "uv_fix": uv_stats},
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
            print(f"✅ Exported baseline 930-sample CSV -> {base_csv}")
            print(f"✅ Generated 1-vs-1 Markdown report -> {report_path}")
            print(
                f"📊 Headline: m4 Acc={base_stats['accuracy']*100:.2f}% / Macro-F1={base_stats['macro_f1']:.4f} "
                f"| m4_uv Acc={uv_stats['accuracy']*100:.2f}% / Macro-F1={uv_stats['macro_f1']:.4f} "
                f"| N3 Recall: {base_stats['n3_recall']*100:.2f}% -> {uv_stats['n3_recall']*100:.2f}% "
                f"| N3->N2: {base_stats['n3_to_n2']} -> {uv_stats['n3_to_n2']}"
            )
            result_bundle.update(
                {
                    "base_csv": str(base_csv),
                    "report_path": str(report_path),
                    "summary_json": str(summary_json_path),
                    "base_stats": base_stats,
                }
            )
        else:
            print(
                f"ℹ️  Baseline predictions not found at {base_pred}; "
                f"exported '{uv_csv.name}' only (run evaluate_m4_uv.py once both dirs are together)."
            )

    return result_bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export 930-sample CSV and generate 1-vs-1 Markdown report for sleep_from_m4_uv vs sleep_from_m4."
    )
    parser.add_argument(
        "--uv_dir",
        type=str,
        default=str(Path("results") / "sleep_from_m4_uv"),
        help="Experiment directory for sleep_from_m4_uv (default: results/sleep_from_m4_uv)",
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default=str(Path("results") / "sleep_from_m4"),
        help="Baseline experiment directory for sleep_from_m4 (default: results/sleep_from_m4)",
    )
    parser.add_argument(
        "--sleep_csv",
        type=str,
        default=None,
        help="Optional path to sleep_cot.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to write exported CSVs and Markdown report (default: --uv_dir)",
    )
    args = parser.parse_args()

    uv_dir = Path(args.uv_dir).expanduser()
    if not uv_dir.is_absolute():
        uv_dir = (REPO_ROOT / uv_dir).resolve()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else None
    if base_dir is not None and not base_dir.is_absolute():
        base_dir = (REPO_ROOT / base_dir).resolve()
    out_dir = Path(args.output_dir).expanduser() if args.output_dir else uv_dir
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()

    run_post_evaluation(
        uv_exp_dir=uv_dir,
        base_exp_dir=base_dir,
        sleep_csv=args.sleep_csv,
        output_dir=out_dir,
    )


if __name__ == "__main__":
    main()
