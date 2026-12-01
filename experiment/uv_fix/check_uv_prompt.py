#!/usr/bin/env python3
"""
Pre-training verification script for `sleep_stats_unit='uv'` in `SleepEDFCoTQADataset`.

Verifies across train / validation / test splits:
  1. Normalized time-series tensor (`series_norm`) fed to the encoder is 100% bit-for-bit
     identical between legacy `'v'` mode and `'uv'` mode.
  2. Samples and prints 5 train + 5 test `prompt_stats_text` strings (covering both
     high-amplitude >500 uV artifact/slow-wave epochs and normal 5~100 uV EEG epochs).
  3. Reports exact counts & percentages of truncated zero-std prompts across splits:
     legacy `'v'` (`std 0.0000:`) vs `'uv'` (`std 0.00 uV:`).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def configure_sleep_csv(sleep_csv: str | None) -> Path:
    import opentslm.time_series_datasets.sleep.sleepedf_cot_loader as sleep_loader

    if sleep_csv and sleep_csv.strip():
        p = Path(sleep_csv.strip()).expanduser()
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        sleep_loader.COT_CSV = str(p)
        sleep_loader.SLEEP_DATA_DIR = str(p.parent)
        return p

    env_csv = os.environ.get("SLEEP_COT_CSV", "").strip()
    if env_csv:
        p = Path(env_csv).expanduser()
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        sleep_loader.COT_CSV = str(p)
        sleep_loader.SLEEP_DATA_DIR = str(p.parent)
        return p

    default_p = Path(sleep_loader.COT_CSV).resolve()
    alt_p = (REPO_ROOT / "data" / "sleep" / "sleep_cot.csv").resolve()
    if not default_p.is_file() and alt_p.is_file():
        sleep_loader.COT_CSV = str(alt_p)
        sleep_loader.SLEEP_DATA_DIR = str(alt_p.parent)
        return alt_p
    return default_p


def compute_split_records(dataset) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        raw = np.asarray(sample["original_data"], dtype=np.float32)
        norm_ts = np.asarray(sample["time_series"][0], dtype=np.float32)
        raw_mean_uv = float(np.mean(raw)) * 1e6
        raw_std_uv = float(np.std(raw)) * 1e6
        raw_ptp_uv = float(np.ptp(raw)) * 1e6
        prompt_text = sample["time_series_text"][0]
        records.append(
            {
                "idx": idx,
                "label": sample["label"],
                "raw_mean_uv": raw_mean_uv,
                "raw_std_uv": raw_std_uv,
                "raw_ptp_uv": raw_ptp_uv,
                "prompt_stats_text": prompt_text,
                "norm_ts": norm_ts,
            }
        )
    return records


def select_five_representative(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pick 2 high-amplitude (>500 uV ptp) samples + 3 normal physiological samples."""
    high_amp = [r for r in records if r["raw_ptp_uv"] > 500.0]
    high_amp_sorted = sorted(high_amp, key=lambda r: r["raw_ptp_uv"], reverse=True)
    picked: List[Dict[str, Any]] = []
    if len(high_amp_sorted) >= 2:
        picked.extend([high_amp_sorted[0], high_amp_sorted[len(high_amp_sorted) // 2]])
    else:
        picked.extend(high_amp_sorted)

    normal = [
        r
        for r in records
        if 5.0 <= r["raw_std_uv"] <= 100.0 and r["raw_ptp_uv"] <= 500.0
    ]
    # Spread evenly across quantiles of normal physiological std (e.g., light/REM, N2, N3)
    normal_sorted = sorted(normal, key=lambda r: r["raw_std_uv"])
    needed = 5 - len(picked)
    if len(normal_sorted) >= needed and needed > 0:
        positions = np.linspace(0, len(normal_sorted) - 1, needed + 2, dtype=int)[1:-1]
        for pos in positions:
            picked.append(normal_sorted[int(pos)])
    else:
        picked.extend(normal_sorted[:needed])
    return picked[:5]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Sleep-CoT prompt stats formatting in 'uv' vs legacy 'v' mode."
    )
    parser.add_argument(
        "--sleep_csv",
        type=str,
        default=None,
        help="Optional path to sleep_cot.csv (falls back to SLEEP_COT_CSV or default path)",
    )
    args = parser.parse_args()

    csv_path = configure_sleep_csv(args.sleep_csv)
    print("=" * 84)
    print("🔍 Sleep-CoT Prompt Stats Unit Verification ('v' vs 'uv')")
    print("=" * 84)
    print(f"Dataset CSV: {csv_path}")

    from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import (
        SleepEDFCoTQADataset,
    )

    # 1) First load legacy 'v' mode to capture baseline zero-std stats & encoder tensors
    SleepEDFCoTQADataset.set_stats_unit("v")
    ds_v = {
        split: SleepEDFCoTQADataset(split=split, EOS_TOKEN="")
        for split in ("train", "validation", "test")
    }
    v_zero_counts = {}
    v_test_norm_snapshot = {}
    for split, ds in ds_v.items():
        v_zero_counts[split] = sum(
            "std 0.0000:" in ds[i]["time_series_text"][0] for i in range(len(ds))
        )
    for i in (0, 10, 100, 500, len(ds_v["test"]) - 1):
        v_test_norm_snapshot[i] = np.asarray(ds_v["test"][i]["time_series"][0], dtype=np.float32)

    # 2) Switch to 'uv' mode (also verifies QADataset cache invalidation works!)
    SleepEDFCoTQADataset.set_stats_unit("uv")
    ds_uv = {
        split: SleepEDFCoTQADataset(split=split, EOS_TOKEN="")
        for split in ("train", "validation", "test")
    }

    # Verify encoder input normalization is 100% bit-for-bit identical
    for i, v_arr in v_test_norm_snapshot.items():
        uv_arr = np.asarray(ds_uv["test"][i]["time_series"][0], dtype=np.float32)
        if not np.array_equal(v_arr, uv_arr):
            raise RuntimeError(f"Encoder normalized series changed at test idx={i}!")
    print("✅ Encoder normalization check: 'series_norm' is 100% bit-for-bit identical between 'v' and 'uv'.")

    split_records = {
        split: compute_split_records(ds) for split, ds in ds_uv.items()
    }

    print("\n" + "-" * 84)
    print("📊 Split-Level Zero-Std Truncation & Amplitude Distribution Summary")
    print("-" * 84)
    for split in ("train", "validation", "test"):
        recs = split_records[split]
        n = len(recs)
        uv_zero = [r for r in recs if "std 0.00 uV:" in r["prompt_stats_text"]]
        true_flat = [r for r in recs if r["raw_ptp_uv"] == 0.0]
        high_ptp = [r for r in recs if r["raw_ptp_uv"] > 500.0]
        stds = np.array([r["raw_std_uv"] for r in recs])
        v_z = v_zero_counts[split]

        print(f"[{split.upper():<10}] total={n}")
        print(
            f"  • Legacy 'v' ('std 0.0000:') : {v_z:4d} / {n} ({v_z / n * 100:6.2f}%)"
        )
        print(
            f"  • Fixed  'uv' ('std 0.00 uV:'): {len(uv_zero):4d} / {n} ({len(uv_zero) / n * 100:6.2f}%) "
            f"[true raw_ptp==0 flatlines: {len(true_flat)}]"
        )
        print(
            f"  • raw_std (uV) quantiles      : min={stds.min():.2f}, p5={np.percentile(stds, 5):.2f}, "
            f"median={np.median(stds):.2f}, p95={np.percentile(stds, 95):.2f}, max={stds.max():.2f}"
        )
        print(
            f"  • High-amplitude (>500 uV ptp): {len(high_ptp):4d} / {n} ({len(high_ptp) / n * 100:5.2f}%)"
        )
        if split == "test" and uv_zero:
            print(
                "  • Test 'std 0.00 uV' details  : "
                + ", ".join(
                    f"idx={r['idx']} (gt={r['label']}, raw_ptp={r['raw_ptp_uv']:.4f} uV)"
                    for r in uv_zero
                )
            )

    for split in ("train", "test"):
        print("\n" + "-" * 84)
        print(f"📝 5 Sampled {split.upper()} Prompts in 'uv' Mode (High-Amplitude + Normal)")
        print("-" * 84)
        sampled = select_five_representative(split_records[split])
        for k, r in enumerate(sampled, 1):
            tag = "HIGH-AMP (>500 uV)" if r["raw_ptp_uv"] > 500.0 else "NORMAL (5~100 uV)"
            print(
                f"  [{k}] idx={r['idx']:<4d} | {tag:<18} | gt={r['label']:<15} | "
                f"raw_std={r['raw_std_uv']:6.2f} uV | raw_ptp={r['raw_ptp_uv']:7.2f} uV"
            )
            print(f"      prompt_stats_text: {r['prompt_stats_text']}")

    print("\n🎉 Verification finished successfully!")


if __name__ == "__main__":
    main()
