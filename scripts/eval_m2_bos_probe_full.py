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
from time import perf_counter

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402
from huggingface_hub import try_to_load_from_cache  # noqa: E402
from torch.nn.utils.rnn import pad_sequence  # noqa: E402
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
DEFAULT_BATCH_SIZE = 16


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
    model = OpenTSLMSP(llm_id=str(snapshot), device=str(device)).to(device)
    # OpenTSLMSP loads its decoder in bf16. Keep the EEG front end at its original precision.
    if not torch.cuda.is_bf16_supported():
        model.llm.to(dtype=torch.float16)
    model.enable_lora(lora_r=16, lora_alpha=32, lora_dropout=0.0)
    model.encoder.load_state_dict(checkpoint["encoder_state"])
    model.projector.load_state_dict(checkpoint["projector_state"])
    model.load_lora_state_from_checkpoint(checkpoint, allow_missing=False)
    decoder = model.llm.get_base_model()
    decoder.gradient_checkpointing_disable()
    decoder.config.use_cache = True
    model.llm.config.use_cache = True
    model.eval()
    return model, epoch


def target_bos_id(model, gold, parser):
    target, _ = encode_target(model.tokenizer, gold, False, parser._canonicalize_label)
    token_id = target.ids[0].item()
    if token_id != TARGET_BOS or token_id != model.tokenizer.bos_token_id or target.cot_mask[0] or target.ans_mask[0]:
        raise ValueError("Expected the unsupervised Method 2 target BOS (128000)")
    return token_id


def left_pad_prompt(prompt, mask, check_padding=False):
    batch_size, width, hidden = prompt.shape
    if batch_size > 1 or check_padding:
        # OpenTSLM returns right-padded prefixes. Move the valid tokens to the right
        # so the last attended position is at the same index for every window.
        padded_width = width + int(check_padding)
        offsets = padded_width - mask.sum(dim=1, keepdim=True, dtype=torch.long)
        positions = torch.arange(padded_width, device=prompt.device)[None, :] - offsets
        attended = positions.ge(0)
        source = positions.clamp_min(0).unsqueeze(-1).expand(-1, -1, hidden)
        prompt = prompt.gather(1, source).masked_fill(~attended.unsqueeze(-1), 0)
        mask = attended.to(dtype=mask.dtype)
    return prompt, mask


def greedy_config(model):
    config = deepcopy(model.llm.generation_config)
    config.num_beams = 1
    config.temperature = None
    config.top_p = None
    return config


def generation_options(model, config):
    eos = model.tokenizer.eos_token_id
    return dict(generation_config=config, do_sample=False, use_cache=True, pad_token_id=eos, eos_token_id=eos)


class LeftPaddedNativeGeneration:
    """Batch the decoder while preserving the single-window EEG prompt embeddings."""

    generate = OpenTSLMSP.generate

    def __init__(self, model, check_padding):
        self.model = model
        self.llm = model.llm
        self.tokenizer = model.tokenizer
        self.check_padding = check_padding

    def pad_and_apply_batch(self, batch):
        # Encode/project each EEG window as in the single-window reference. Changing
        # those kernel shapes can change the bf16 embeddings before decoding begins.
        prompts, masks = zip(*(self.model.pad_and_apply_batch([sample]) for sample in batch))
        prompt = pad_sequence([row.squeeze(0) for row in prompts], batch_first=True)
        mask = pad_sequence([row.squeeze(0) for row in masks], batch_first=True)
        # Let Transformers recompute mask-relative position IDs at each cached step.
        return left_pad_prompt(prompt, mask, self.check_padding)


def generate_with_bos(model, batch, bos, config, *, check_padding=False):
    prompt, mask = left_pad_prompt(*model.pad_and_apply_batch(batch), check_padding=check_padding)
    # Transformers derives position IDs from the attention-mask cumulative sum
    # on each decoding step, so left padding does not shift a window's real tokens.
    ids = torch.full((1, 1), bos, dtype=torch.long, device=prompt.device)
    bos_embed = model.llm.get_input_embeddings()(ids).expand(prompt.shape[0], -1, -1)
    generated = model.llm.generate(
        inputs_embeds=torch.cat((prompt, bos_embed), dim=1),
        attention_mask=torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1),
        max_new_tokens=MAX_NEW_TOKENS,
        **generation_options(model, config),
    )
    return model.tokenizer.batch_decode(generated, skip_special_tokens=True)


def decode_windows(model, test, start, stop, bos, config, *, check_padding=False):
    batch = extend_time_series_to_match_patch_size_and_aggregate(
        [test[index].copy() for index in range(start, stop)], patch_size=PATCH_SIZE
    )
    try:
        if bos is None:
            native = model if len(batch) == 1 and not check_padding else LeftPaddedNativeGeneration(model, check_padding)
            return native.generate(batch, max_new_tokens=MAX_NEW_TOKENS, **generation_options(model, config))
        return generate_with_bos(model, batch, bos, config, check_padding=check_padding)
    except torch.cuda.OutOfMemoryError as error:
        size = stop - start
        flag = "--eval_batch_size" if bos is None else "--batch_size"
        advice = f"Retry with {flag} {max(1, size // 2)}" if size > 1 else "Free GPU memory before retrying"
        raise RuntimeError(f"CUDA OOM at window {start + 1} (batch_size={size}). {advice}. "
                           "Partial raw predictions may be present in the run directory.") from error


def first_two_match(reference, generated, backend):
    matches = True
    for index, (single, batched) in enumerate(zip(reference, generated[:2], strict=True)):
        if single == batched:
            continue
        matches = False
        char = next((i for i, (a, b) in enumerate(zip(single, batched)) if a != b), min(len(single), len(batched)))
        start = max(0, char - 32)
        print(f"{backend} batch check differs at test index {index}, character {char}", flush=True)
        print(f"  single: {single[start:char + 96]!r}\n  batch:  {batched[start:char + 96]!r}", flush=True)
    return matches


def check_batching(model, test, count, batch_size, bos, config, skip=False, *, allow_sdpa=True):
    size = min(count, batch_size)
    if size == 1:
        return size, [], "single-window"
    if skip:
        print("Batch parity check skipped by request; using eager attention.", flush=True)
        return size, [], "skipped"

    print(f"Checking the first two complete generations against a batch of {size}.", flush=True)
    # For native decoding, check and reuse the real production batch. The BOS
    # probe still adds an extra masked column to explicitly exercise its padding.
    check_padding = bos is not None
    started = perf_counter()
    reference = [decode_windows(model, test, i, i + 1, bos, config)[0] for i in range(2)]
    decoder = model.llm.get_base_model()
    set_attention = getattr(decoder, "set_attn_implementation", None)
    if allow_sdpa and set_attention is not None:
        try:
            set_attention("sdpa")
        except (ValueError, RuntimeError) as error:
            print(f"SDPA setup unavailable, using eager attention: {error}", flush=True)
            set_attention("eager")
        if decoder.config._attn_implementation == "sdpa":
            generated = decode_windows(model, test, 0, size, bos, config, check_padding=check_padding)
            if first_two_match(reference, generated, "SDPA"):
                print(f"SDPA batch check passed in {perf_counter() - started:.1f}s; reusing first batch.", flush=True)
                return size, generated, "passed-sdpa"
            print("Retrying the batch check with eager attention.", flush=True)
            set_attention("eager")

    generated = decode_windows(model, test, 0, size, bos, config, check_padding=check_padding)
    if first_two_match(reference, generated, "eager"):
        print(f"Eager batch check passed in {perf_counter() - started:.1f}s; reusing first batch.", flush=True)
        return size, generated, "passed-eager"
    print("Batch parity check failed. Falling back to batch_size=1 for the run.", flush=True)
    return 1, reference, "fallback-single"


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


def generate_predictions(path, model, test, count, batch_size, bos, config, first_outputs):
    label = "Native generation" if bos is None else "Mode B"
    with path.open("x", encoding="utf-8", newline="\n") as stream, tqdm(total=count, desc=label, unit="window") as progress:
        start = 0
        while start < count:
            if start == 0 and first_outputs:
                outputs = first_outputs
                stop = len(outputs)
            else:
                stop = min(start + batch_size, count)
                outputs = decode_windows(model, test, start, stop, bos, config)
            for index, generated in zip(range(start, stop), outputs, strict=True):
                sample = test[index]
                record = {key: sample[key] for key in ("pre_prompt", "time_series_text", "post_prompt")}
                record["generated"] = generated
                record["gold"] = sample["answer"]
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            progress.update(stop - start)
            start = stop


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
    stats["mean_generated_words"] = mean(len(text.split()) for text in raw_outputs)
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
    runtime = probe["runtime"]
    lines = [
        "# Sleep-CoT Method 2 · Full BOS Probe",
        "",
        f"Windows evaluated: {probe['total']}/{TEST_SIZE}, in the original test order.",
        "Mode B uses the epoch-5 checkpoint, target BOS 128000, greedy decoding and a 2,000-token cap.",
        f"Effective batch size: {runtime['batch_size']}, attention: {runtime['attention']}, "
        f"batch check: {runtime['batch_check']}, generation time: {runtime['generation_seconds']:.1f}s.",
        "The UV column uses the original stored baseline generations on the same windows.",
        "",
    ]
    return "\n".join(lines + comparison_tables({"sleep_from_m4_uv": baseline, "Mode B": probe})) + "\n"


def comparison_tables(comparisons, *, include_v2_metrics=False):
    runs = list(comparisons.values())
    columns = " | ".join(comparisons)
    separator = "|---|" + "---:|" * len(runs)
    lines = [
        "## Table 1 · Overall results and generation coverage",
        "",
        f"| Metric | {columns} |",
        separator,
    ]
    for label, key, fmt in (
        ("Accuracy", "accuracy", ".2%"), ("Macro-F1", "macro_f1", ".4f"),
        ("N3 Recall", "n3_recall", ".2%"), ("Hard contradiction rate", "contradiction_rate", ".2%"),
        ("Mean rationale words", "mean_rationale_words", ".2f"),
    ):
        lines.append(f"| {label} | {' | '.join(format(run[key], fmt) for run in runs)} |")
    if include_v2_metrics:
        for label, metric, fmt in (("REM Recall", "recall", ".2%"), ("REM F1", "f1", ".4f")):
            lines.append(f"| {label} | {' | '.join(format(run['per_class']['REM sleep'][metric], fmt) for run in runs)} |")
        words = " | ".join(f"{run['mean_generated_words']:.2f}" for run in runs)
        lines.append(f"| Mean generated words | {words} |")
    for label, key in (("Standard `Answer: ` hits", "answer_separator_hits"), ("Unique raw outputs", "unique_raw_outputs")):
        lines.append(f"| {label} | {' | '.join(proportion(run[key], run['total']) for run in runs)} |")

    stage_columns = " | ".join(f"{name} P / R / F1 | {name} predicted" for name in comparisons)
    lines += ["", "## Table 2 · Per-class scores and prediction counts", "",
              f"| Ground-truth stage | Support | {stage_columns} |", "|---|---:|" + "---|---:|" * len(runs)]
    for stage in CANONICAL_5_CLASSES:
        cells = []
        for run in runs:
            prf = " / ".join(f"{run['per_class'][stage][metric]:.4f}" for metric in ("precision", "recall", "f1"))
            cells += [prf, str(run["prediction_counts"][stage])]
        lines.append(f"| {STAGE_NAMES[stage]} | {runs[0]['per_class'][stage]['support']} | {' | '.join(cells)} |")
    outside = " | ".join(f"— | {run['prediction_counts']['<OOV>']}" for run in runs)
    lines.append(f"| Outside five classes | 0 | {outside} |")

    lines += ["", "## Table 3 · Physical rules and reasoning/classification quadrants", "",
              "R+ denotes zero rule hits, including outputs with sparse reasoning. C+ denotes a correct parsed stage.", "",
              f"| Rule or quadrant | {columns} |", separator]
    for names, key in ((RULE_NAMES, "contradiction_by_rule"), (QUADRANTS, "quadrants")):
        for name in names:
            lines.append(f"| {name} | {' | '.join(proportion(run[key].get(name, 0), run['total']) for run in runs)} |")

    lines += ["", "## Table 4 · Hard contradiction rate by true stage", "",
              f"| Ground-truth stage | {columns} |", separator]
    for stage in CANONICAL_5_CLASSES:
        counts = [run["contradictions_by_true_stage"][stage] for run in runs]
        lines.append(f"| {STAGE_NAMES[stage]} | {' | '.join(proportion(row['hard'], row['total']) for row in counts)} |")
    return lines


def save_results(out_dir, baseline_rows, signal_rows, epoch, runtime):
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
    probe.update(target_bos=TARGET_BOS, decoding="greedy", max_new_tokens=MAX_NEW_TOKENS,
                 runtime=runtime, baseline=baseline)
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
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Number of windows per CUDA generation call (default: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--max_samples", type=int, default=TEST_SIZE, help="Score the first N windows in original test order")
    parser.add_argument("--baseline_dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--sleep_csv", help="Path to the existing Sleep-CoT CSV")
    parser.add_argument("--llm_id", type=Path, help="Local directory with the same Llama snapshot")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip_batch_check", action="store_true",
                        help="Skip full-text parity check and use eager attention")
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
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("CUDA is required; use a CUDA-enabled PyTorch environment and --device cuda:0")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.index >= torch.cuda.device_count():
        parser.error(f"CUDA device is not visible: {device}")
    torch.cuda.set_device(device)
    model, epoch = load_model(snapshot, ckpt, device)
    decoder = model.llm.get_base_model()
    dtype = str(model.llm.get_input_embeddings().weight.dtype)
    print(f"device={device} ({torch.cuda.get_device_name(device)}) dtype={dtype} "
          f"use_cache={model.llm.config.use_cache} gradient_checkpointing={decoder.is_gradient_checkpointing} "
          f"batch_size={args.batch_size}", flush=True)
    SleepEDFCoTQADataset.set_stats_unit("uv")
    test = SleepEDFCoTQADataset("test", EOS_TOKEN=model.get_eos_token())
    verify_test_order(test, baseline_rows, args.max_samples)
    signal_rows = load_test_signal_table(str(csv_path))[:args.max_samples]
    bos = target_bos_id(model, test[0]["answer"], load_sleep_eval_parser())

    config = greedy_config(model)
    started = perf_counter()
    with torch.inference_mode():
        batch_size, first_outputs, check_status = check_batching(
            model, test, args.max_samples, args.batch_size, bos, config, args.skip_batch_check
        )
        attention = decoder.config._attn_implementation
        out_dir.mkdir(parents=True, exist_ok=False)
        print(f"Checkpoint epoch {epoch} · BOS {bos} · {args.max_samples} windows · "
              f"batch_size={batch_size} attention={attention} · outputs: {out_dir}", flush=True)
        generate_predictions(out_dir / "test_predictions.jsonl", model, test, args.max_samples,
                             batch_size, bos, config, first_outputs)
    runtime = {
        "device": str(device), "dtype": dtype, "use_cache": True,
        "gradient_checkpointing": decoder.is_gradient_checkpointing,
        "batch_size": batch_size, "attention": attention, "batch_check": check_status,
        "generation_seconds": perf_counter() - started,
    }
    save_results(out_dir, baseline_rows[:args.max_samples], signal_rows, epoch, runtime)


if __name__ == "__main__":
    main()
