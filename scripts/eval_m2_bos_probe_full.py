"""Evaluate the epoch-5 Method 2 checkpoint with the verified target-BOS prefix."""

import argparse
import json
import math
import os
import shutil
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402
from huggingface_hub import try_to_load_from_cache  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

from experiment.har_vs_m4.trainer import (  # noqa: E402
    STAGE_NAME,
    compute_and_persist_sleep_metrics,
    configure_sleep_dataset_path,
    load_sleep_eval_parser,
)
from experiment.uv_fix.evaluate_m4_uv import (  # noqa: E402
    CANONICAL_5_CLASSES,
    build_experiment_records,
    export_records_csv,
    load_test_signal_table,
)
from experiment.uv_fix.method2_evaluation import QUADRANTS, summarize  # noqa: E402
from experiment.uv_fix.method2_loss import encode_target  # noqa: E402
from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP  # noqa: E402
from opentslm.model_config import PATCH_SIZE  # noqa: E402
from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import SleepEDFCoTQADataset  # noqa: E402
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate  # noqa: E402
from scripts.audit_sleep_train_physics import (  # noqa: E402
    ANSWER_SEPARATOR,
    DEFAULT_TOKENIZER,
    RULE_NAMES,
    STAGE_NAMES,
)


EXPERIMENT = Path("outputs") / "sleep_from_m4_uv_m2_w01_l1"
DEFAULT_CHECKPOINT = EXPERIMENT / STAGE_NAME / "checkpoints" / "best_total_loss.pt"
DEFAULT_OUTPUT_DIR = EXPERIMENT / "evaluations" / "best_total_loss_bos_probe"
DEFAULT_BASELINE = Path("results") / "sleep_from_m4_uv"
PREDICTIONS = Path(STAGE_NAME) / "results" / "test_predictions.jsonl"
LLAMA_REVISION = "4e20de362430cd3b72f300e6b0f18e50e7166e08"
TARGET_BOS = 128000
MAX_NEW_TOKENS = 2000
TEST_SIZE = 930


def repo_path(path: Path) -> Path:
    return (ROOT / path.expanduser()).resolve()


def llama_snapshot(override: Path | None) -> Path:
    if override is not None:
        path = repo_path(override)
    else:
        cached = try_to_load_from_cache(DEFAULT_TOKENIZER, "config.json", revision=LLAMA_REVISION)
        if not isinstance(cached, str):
            raise FileNotFoundError(f"Llama snapshot {LLAMA_REVISION} is not cached. Pass --llm_id with its local path.")
        path = Path(cached).parent
    if not path.is_dir():
        raise FileNotFoundError(f"Local Llama model directory is missing: {path}")
    return path


def load_model(snapshot, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    epoch = checkpoint.get("epoch")
    if epoch != 5:
        raise ValueError(f"Expected the epoch-5 Method 2 checkpoint, got epoch {epoch}")
    model = OpenTSLMSP(llm_id=str(snapshot), device=device).to(device)
    model.enable_lora(lora_r=16, lora_alpha=32, lora_dropout=0.0)
    model.encoder.load_state_dict(checkpoint["encoder_state"])
    model.projector.load_state_dict(checkpoint["projector_state"])
    model.load_lora_state_from_checkpoint(checkpoint, allow_missing=False)
    model.llm.config.use_cache = True
    model.eval()
    return model, epoch


def target_bos_id(model, gold, parser):
    target, _ = encode_target(model.tokenizer, gold, False, parser._canonicalize_label)
    token_id = target.ids[0].item()
    if token_id != TARGET_BOS or token_id != model.tokenizer.bos_token_id or target.cot_mask[0] or target.ans_mask[0]:
        raise ValueError("Expected the unsupervised Method 2 target BOS (128000)")
    return token_id


def generate_with_bos(model, batch, bos, decode):
    # Same Mode B path as the standalone 20-window BOS diagnostic.
    prompt, mask = model.pad_and_apply_batch(batch)
    if prompt.shape[0] != 1 or not mask.all():
        raise ValueError("The BOS diagnostic requires a single unpadded prompt")
    ids = torch.full((1, 1), bos, dtype=torch.long, device=prompt.device)
    bos_embed = model.llm.get_input_embeddings()(ids)
    generated = model.llm.generate(
        inputs_embeds=torch.cat((prompt, bos_embed), dim=1),
        attention_mask=torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1),
        max_new_tokens=MAX_NEW_TOKENS,
        **decode,
    )
    return model.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


def read_predictions(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_test_order(dataset, baseline_rows, count):
    if len(dataset) != TEST_SIZE or len(baseline_rows) != TEST_SIZE:
        raise ValueError(f"Expected {TEST_SIZE} dataset rows and baseline predictions")
    for index in range(count):
        sample = dataset[index]
        original = baseline_rows[index]
        if sample["answer"] != original["gold"] or any(
            sample[key] != original[key] for key in ("pre_prompt", "time_series_text", "post_prompt")
        ):
            raise ValueError(f"Test gold or UV prompt differs from the baseline at test index {index}")


@torch.inference_mode()
def generate_predictions(path, model, test, count, batch_size, bos):
    config = deepcopy(model.llm.generation_config)
    config.do_sample = False
    config.temperature = None
    config.top_p = None
    decode = {"generation_config": config}
    with path.open("x", encoding="utf-8", newline="\n") as stream, tqdm(total=count, desc="Mode B", unit="window") as progress:
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            for index in range(start, stop):
                sample = test[index]
                batch = extend_time_series_to_match_patch_size_and_aggregate([sample.copy()], patch_size=PATCH_SIZE)
                record = {key: sample[key] for key in ("pre_prompt", "time_series_text", "post_prompt")}
                record["generated"] = generate_with_bos(model, batch, bos, decode)
                record["gold"] = sample["answer"]
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                progress.update()
            stream.flush()


def evaluate_predictions(exp_dir, signal_rows, raw_rows, epoch):
    records = build_experiment_records(exp_dir, signal_rows)
    official = compute_and_persist_sleep_metrics(exp_dir)
    stats = summarize(exp_dir, records, epoch)
    stats.update(accuracy=official["accuracy"], macro_f1=official["macro_f1"])
    if not math.isfinite(stats["kappa"]):
        stats["kappa"] = None

    raw_outputs = [row["generated"] for row in raw_rows]
    stats["answer_separator_hits"] = sum(ANSWER_SEPARATOR in text for text in raw_outputs)
    stats["mean_rationale_words"] = mean(len(row["rationale"].split()) for row in records)
    stats["unique_raw_outputs"] = len(set(raw_outputs))
    counts = Counter(row["pred"] if row["pred"] in CANONICAL_5_CLASSES else "<OOV>" for row in records)
    stats["prediction_counts"] = {key: counts[key] for key in (*CANONICAL_5_CLASSES, "<OOV>")}

    total_by_stage = Counter(row["gt"] for row in records)
    hard_by_stage = Counter(row["gt"] for row in records if row["has_contradiction"])
    stats["contradictions_by_true_stage"] = {
        stage: {"hard": hard_by_stage[stage], "total": total_by_stage[stage]}
        for stage in CANONICAL_5_CLASSES
    }
    return stats, records


def proportion(count, total):
    return f"{count}/{total} ({count / total:.2%})" if total else "0/0 (N/A)"


def comparison_markdown(baseline, probe):
    runs = (baseline, probe)
    lines = [
        "# Sleep-CoT Method 2 · Full BOS Probe",
        "",
        f"Windows evaluated: {probe['total']}/{TEST_SIZE}, in the original test order.",
        "Mode B uses the epoch-5 checkpoint, target BOS 128000, single-window greedy decoding and a 2,000-token cap.",
        "The UV column uses the original stored baseline generations on the same windows.",
        "",
        "## Table 1 · Overall results and generation coverage",
        "",
        "| Metric | sleep_from_m4_uv | Mode B |",
        "|---|---:|---:|",
    ]
    for label, key, fmt in (
        ("Accuracy", "accuracy", ".2%"), ("Macro-F1", "macro_f1", ".4f"),
        ("N3 Recall", "n3_recall", ".2%"), ("Hard contradiction rate", "contradiction_rate", ".2%"),
        ("Mean rationale words", "mean_rationale_words", ".2f"),
    ):
        lines.append(f"| {label} | {baseline[key]:{fmt}} | {probe[key]:{fmt}} |")
    for label, key in (("Standard `Answer: ` hits", "answer_separator_hits"), ("Unique raw outputs", "unique_raw_outputs")):
        lines.append(f"| {label} | {' | '.join(proportion(run[key], run['total']) for run in runs)} |")

    lines += ["", "## Table 2 · Per-class scores and prediction counts", "",
              "| Ground-truth stage | Support | UV P / R / F1 | UV predicted | Mode B P / R / F1 | Mode B predicted |",
              "|---|---:|---|---:|---|---:|"]
    for stage in CANONICAL_5_CLASSES:
        cells = []
        for run in runs:
            prf = " / ".join(f"{run['per_class'][stage][metric]:.4f}" for metric in ("precision", "recall", "f1"))
            cells += [prf, str(run["prediction_counts"][stage])]
        lines.append(f"| {STAGE_NAMES[stage]} | {probe['per_class'][stage]['support']} | {' | '.join(cells)} |")
    lines.append(f"| Outside five classes | 0 | — | {baseline['prediction_counts']['<OOV>']} | — | {probe['prediction_counts']['<OOV>']} |")

    lines += ["", "## Table 3 · Physical rules and reasoning/classification quadrants", "",
              "R+ denotes zero rule hits, including outputs with sparse reasoning. C+ denotes a correct parsed stage.", "",
              "| Rule or quadrant | sleep_from_m4_uv | Mode B |", "|---|---:|---:|"]
    for names, key in ((RULE_NAMES, "contradiction_by_rule"), (QUADRANTS, "quadrants")):
        for name in names:
            lines.append(f"| {name} | {' | '.join(proportion(run[key].get(name, 0), run['total']) for run in runs)} |")

    lines += ["", "## Table 4 · Hard contradiction rate by true stage", "",
              "| Ground-truth stage | sleep_from_m4_uv | Mode B |", "|---|---:|---:|"]
    for stage in CANONICAL_5_CLASSES:
        counts = [run["contradictions_by_true_stage"][stage] for run in runs]
        lines.append(f"| {STAGE_NAMES[stage]} | {' | '.join(proportion(row['hard'], row['total']) for row in counts)} |")
    return "\n".join(lines) + "\n"


def save_results(out_dir, baseline_rows, signal_rows, epoch):
    raw_path = out_dir / "test_predictions.jsonl"
    raw_rows = read_predictions(raw_path)
    # The official helpers expect an experiment/stage/results layout. Stage it inside the new output directory.
    with TemporaryDirectory(prefix=".score-", dir=out_dir) as directory:
        staging = Path(directory)
        probe_dir, baseline_dir = staging / "probe", staging / "baseline"
        for path in (probe_dir / PREDICTIONS, baseline_dir / PREDICTIONS):
            path.parent.mkdir(parents=True)
        shutil.copyfile(raw_path, probe_dir / PREDICTIONS)
        with (baseline_dir / PREDICTIONS).open("x", encoding="utf-8", newline="\n") as stream:
            for row in baseline_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

        baseline, _ = evaluate_predictions(baseline_dir, signal_rows, baseline_rows, None)
        probe, records = evaluate_predictions(probe_dir, signal_rows, raw_rows, epoch)

    export_records_csv(records, out_dir / "test_physics.csv")
    probe.update(target_bos=TARGET_BOS, decoding="greedy", max_new_tokens=MAX_NEW_TOKENS, baseline=baseline)
    with (out_dir / "test_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(probe, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    report = comparison_markdown(baseline, probe)
    with (out_dir / "bos_probe_comparison.md").open("x", encoding="utf-8") as stream:
        stream.write(report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="A new directory; existing directories are refused")
    parser.add_argument("--batch_size", type=int, default=1, help="Number of rows per output flush; each window is decoded singly for Mode B parity")
    parser.add_argument("--max_samples", type=int, default=TEST_SIZE, help="Score the first N windows in original test order")
    parser.add_argument("--baseline_dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--sleep_csv", help="Path to the existing Sleep-CoT CSV")
    parser.add_argument("--llm_id", type=Path, help="Local directory with the same Llama snapshot")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.max_samples <= TEST_SIZE:
        parser.error(f"Expected --batch_size >= 1 and --max_samples from 1 to {TEST_SIZE}")

    out_dir = repo_path(args.output_dir)
    baseline_dir = repo_path(args.baseline_dir)
    protected = (baseline_dir, repo_path(DEFAULT_BASELINE), repo_path(EXPERIMENT / "evaluations" / "best_total_loss"))
    if out_dir.exists() or any(out_dir == path or path in out_dir.parents for path in protected):
        parser.error(f"Use a fresh output directory outside existing evaluations: {out_dir}")
    ckpt = repo_path(args.ckpt)
    csv_path = configure_sleep_dataset_path(args.sleep_csv)
    for path in (ckpt, csv_path, baseline_dir / PREDICTIONS):
        if not path.is_file():
            parser.error(f"Required input file is missing: {path}")

    baseline_rows = read_predictions(baseline_dir / PREDICTIONS)
    snapshot = llama_snapshot(args.llm_id)
    model, epoch = load_model(snapshot, ckpt, args.device)
    SleepEDFCoTQADataset.set_stats_unit("uv")
    test = SleepEDFCoTQADataset("test", EOS_TOKEN=model.get_eos_token())
    verify_test_order(test, baseline_rows, args.max_samples)
    signal_rows = load_test_signal_table(str(csv_path))[:args.max_samples]
    bos = target_bos_id(model, test[0]["answer"], load_sleep_eval_parser())

    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"Checkpoint epoch {epoch} · BOS {bos} · {args.max_samples} windows · outputs: {out_dir}", flush=True)
    generate_predictions(out_dir / "test_predictions.jsonl", model, test, args.max_samples, args.batch_size, bos)
    save_results(out_dir, baseline_rows[:args.max_samples], signal_rows, epoch)


if __name__ == "__main__":
    main()
