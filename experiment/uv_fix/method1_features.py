"""Deterministic, train-normalized Sleep-CoT waveform features."""

import ast
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.model_selection import train_test_split

from experiment.uv_fix.evaluate_m4_uv import CANONICAL_5_CLASSES, FS_HZ
from opentslm.time_series_datasets.sleep.sleepedf_cot_loader import TEST_FRAC, VAL_FRAC
from scripts.audit_sleep_train_physics import SOURCE_STAGES

SPLIT_SIZES = {"train": 7434, "validation": 930, "test": 930}
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (11, 16), "beta": (16, 30)}
FEATURE_NAMES = (
    *(f"relative_{band}" for band in BANDS), *(f"log_power_{band}" for band in BANDS),
    "log_delta_beta", "log_sigma_theta", "log_alpha_theta", "spectral_entropy",
    "log_iqr", "log_p90_p10", "log_ptp", "log_hjorth_activity", "hjorth_mobility", "hjorth_complexity",
)
EPS = 1e-8
CACHE_SCHEMA = 1


def physical_features(raw_volts, fs=FS_HZ):
    """Return one 20-dimensional vector per window in a 2-D array of voltages."""
    uv = np.nan_to_num(np.asarray(raw_volts, dtype=np.float64) * 1e6, nan=0.0, posinf=0.0, neginf=0.0)
    flat = np.ptp(uv, axis=-1) == 0
    frequencies, psd = welch(uv - uv.mean(axis=-1, keepdims=True), fs=fs, nperseg=min(256, uv.shape[-1]), axis=-1)
    upper = min(30, fs / 2)
    spectral = (frequencies >= 0.5) & (frequencies <= upper)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    total = integrate(psd[:, spectral], frequencies[spectral], axis=-1)
    powers = []
    for band, (low, high) in BANDS.items():
        select = (frequencies >= low) & (frequencies < high if band != "beta" else frequencies <= min(high, upper))
        powers.append(integrate(psd[:, select], frequencies[select], axis=-1))
    powers = np.column_stack(powers)
    delta, theta, alpha, sigma, beta = powers.T
    probabilities = psd[:, spectral]
    probabilities = probabilities / (probabilities.sum(axis=-1, keepdims=True) + EPS)
    entropy = -(probabilities * np.log(probabilities + EPS)).sum(axis=-1) / np.log(max(2, spectral.sum()))
    p10, p25, p75, p90 = np.percentile(uv, [10, 25, 75, 90], axis=-1)
    derivative = np.diff(uv, axis=-1)
    activity = uv.var(axis=-1)
    derivative_var = derivative.var(axis=-1)
    mobility = np.sqrt(derivative_var / (activity + EPS))
    derivative_mobility = np.sqrt(np.diff(derivative, axis=-1).var(axis=-1) / (derivative_var + EPS))
    features = np.column_stack((
        powers / (total[:, None] + EPS), np.log1p(powers),
        np.log((delta + EPS) / (beta + EPS)), np.log((sigma + EPS) / (theta + EPS)),
        np.log((alpha + EPS) / (theta + EPS)), np.clip(entropy, 0, 1),
        np.log1p(p75 - p25), np.log1p(p90 - p10), np.log1p(np.ptp(uv, axis=-1)),
        np.log1p(activity), mobility, derivative_mobility / (mobility + EPS),
    ))
    features[flat] = 0.0
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def waveform_digest(series):
    return hashlib.sha256(np.asarray(series, dtype="<f8").tobytes()).hexdigest()


def _build_cache(csv_path):
    source = pd.read_csv(csv_path, usecols=["label", "time_series"])
    train_val, test = train_test_split(source, test_size=TEST_FRAC, random_state=42, stratify=source.label)
    train, val = train_test_split(train_val, test_size=VAL_FRAC / (1 - TEST_FRAC),
                                  random_state=43, stratify=train_val.label)
    splits = {}
    for name, rows in zip(SPLIT_SIZES, (train, val, test), strict=True):
        waves = np.asarray([ast.literal_eval(row)[0] for row in rows.time_series], dtype=np.float64)
        if waves.shape != (SPLIT_SIZES[name], round(FS_HZ * 30)):
            raise ValueError(f"Unexpected Sleep-CoT waveform shape for {name}: {waves.shape}")
        raw = np.concatenate([physical_features(chunk) for chunk in np.array_split(waves, max(1, len(waves) // 256))])
        splits[name] = {
            "index": rows.index.to_numpy(dtype=np.int64),
            "digest": np.asarray([waveform_digest(wave) for wave in waves], dtype="U64"),
            "labels": np.asarray([CANONICAL_5_CLASSES.index(SOURCE_STAGES[label]) for label in rows.label]),
            "flat": np.ptp(waves, axis=1) == 0,
            "raw": raw,
        }
        print(f"Method 1 feature cache: extracted {len(rows)} {name} windows", flush=True)
    first, median, third = np.percentile(splits["train"]["raw"], [25, 50, 75], axis=0)
    scale = third - first
    scale[scale <= EPS] = 1.0
    metadata = {
        "feature_names": list(FEATURE_NAMES), "sampling_hz": FS_HZ, "effective_beta_upper_hz": min(30, FS_HZ / 2),
        "normalization": "train_median_iqr", "median": median.tolist(), "scale": scale.tolist(), "clip": 10.0,
    }
    for split in splits.values():
        split["features"] = np.clip((split["raw"] - median) / scale, -10, 10).astype(np.float32)
    return splits, metadata


def prepare_feature_cache(csv_path: Path, cache_dir: Path, data_hash: str | None = None):
    if data_hash is None:
        with csv_path.open("rb") as stream:
            data_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    path = cache_dir / f"sleep-cot-v{CACHE_SCHEMA}-{data_hash}.npz"
    if not path.is_file():
        splits, metadata = _build_cache(csv_path)
        metadata["csv_sha256"] = data_hash
        cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, metadata=json.dumps(metadata), **{
                    f"{split}_{key}": value for split, data in splits.items() for key, value in data.items()
                })
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(saved["metadata"].item())
        if metadata["csv_sha256"] != data_hash or metadata["feature_names"] != list(FEATURE_NAMES):
            raise ValueError(f"Feature cache metadata mismatch at {path}")
        splits = {name: {key: saved[f"{name}_{key}"] for key in ("index", "digest", "labels", "flat", "raw", "features")}
                  for name in SPLIT_SIZES}
    indices = np.concatenate([rows["index"] for rows in splits.values()])
    if not np.array_equal(np.sort(indices), np.arange(sum(SPLIT_SIZES.values()))):
        raise ValueError("Feature cache split indices are not a partition of Sleep-CoT")
    median, scale = map(np.asarray, (metadata["median"], metadata["scale"]))
    for name, size in SPLIT_SIZES.items():
        rows = splits[name]
        if any(len(value) != size for value in rows.values()) or any(
            rows[key].shape != (size, len(FEATURE_NAMES)) or not np.isfinite(rows[key]).all()
            for key in ("raw", "features")
        ):
            raise ValueError(f"Invalid {name} feature cache rows")
        if not np.array_equal(rows["features"], np.clip((rows["raw"] - median) / scale, -10, 10).astype(np.float32)):
            raise ValueError(f"Invalid {name} feature normalization")
    print(f"Method 1 feature cache verified at {path}", flush=True)
    return splits, metadata


class GroundedSleepSplit:
    """Attach cached data as separate fields and verify the original split order."""

    def __init__(self, dataset, rows):
        self.dataset, self.rows = dataset, rows
        if len(dataset) != len(rows["features"]):
            raise ValueError("Method 1 dataset and feature cache have different lengths")
        for i in range(len(dataset)):
            sample = dataset[i]
            stage = CANONICAL_5_CLASSES.index(SOURCE_STAGES[sample["label"]])
            if stage != rows["labels"][i] or waveform_digest(sample["original_data"]) != rows["digest"][i]:
                raise ValueError(f"Method 1 feature cache order mismatch at split-local index {i}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return {**self.dataset[index], "m1_features": self.rows["features"][index],
                "m1_label": int(self.rows["labels"][index])}
