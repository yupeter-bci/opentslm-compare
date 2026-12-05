"""Evaluate Method 2 v2 with native generation and the original Sleep-CoT scorer."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from experiment.har_vs_m4.trainer import STAGE_NAME
from experiment.uv_fix.evaluate_m4_uv import export_records_csv, load_test_signal_table
from experiment.uv_fix.method2_trainer import V2_SELECTIONS, write_json
from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import SleepEDFCoTQADataset
from scripts.eval_m2_bos_probe_full import (
    PREDICTIONS,
    TEST_SIZE,
    check_batching,
    comparison_tables,
    evaluate_predictions,
    generate_predictions,
    greedy_config,
    read_predictions,
    verify_test_order,
)


def score_baseline(path, work_dir, signal_rows, raw):
    # The official scorer writes auxiliary files. Run it against a scratch copy.
    with TemporaryDirectory(prefix=".uv-score-", dir=work_dir) as scratch:
        staged = Path(scratch)
        (staged / PREDICTIONS).parent.mkdir(parents=True)
        shutil.copyfile(path, staged / PREDICTIONS)
        summary, _ = evaluate_predictions(staged, signal_rows, raw, None)
    return summary


def evaluate_checkpoint(trainer, model, test, signals, out_dir, name, criterion, best, eval_batch_size):
    expected_epoch = best["epoch"]
    if out_dir.exists():
        summary_path = out_dir / "test_summary.json"
        if not all((out_dir / path).is_file() for path in (PREDICTIONS, "test_physics.csv", "test_summary.json")):
            raise FileExistsError(f"Incomplete evaluation already exists at {out_dir}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (summary.get("checkpoint_epoch"), summary.get("checkpoint_criterion"), summary.get("total")) != (
            expected_epoch, criterion, TEST_SIZE
        ):
            raise ValueError(f"Existing evaluation does not match the v2 checkpoint selection: {out_dir}")
        print(f"Reusing completed evaluation at {out_dir}", flush=True)
        return summary

    epoch, _ = trainer._load_checkpoint(STAGE_NAME, None, None, eval_only=True, checkpoint_name=f"{name}.pt")
    if epoch != expected_epoch:
        raise ValueError(f"{name}.pt has epoch {epoch}, expected {expected_epoch}")
    print(f"Evaluating {name}.pt, epoch {epoch}, with native generation", flush=True)
    config = greedy_config(model)
    started = perf_counter()
    with TemporaryDirectory(prefix=f".{name}-", dir=out_dir.parent) as scratch:
        staged = Path(scratch) / "completed"
        (staged / PREDICTIONS).parent.mkdir(parents=True)
        with torch.inference_mode():
            batch, first_outputs, check_status = check_batching(
                model, test, TEST_SIZE, eval_batch_size, None, config, allow_sdpa=False
            )
            generate_predictions(staged / PREDICTIONS, model, test, TEST_SIZE, batch, None, config, first_outputs)
        elapsed = perf_counter() - started
        summary, records = evaluate_predictions(staged, signals, read_predictions(staged / PREDICTIONS), epoch)
        summary.update(checkpoint_criterion=criterion, checkpoint_val_loss=best["value"], target_bos=None,
                       decoding="greedy", runtime={"batch_size": batch, "attention": "eager",
                                                  "batch_check": check_status, "generation_seconds": elapsed})
        export_records_csv(records, staged / "test_physics.csv")
        write_json(staged / "test_summary.json", summary)
        if out_dir.exists():
            raise FileExistsError(f"Evaluation destination already exists: {out_dir}")
        staged.rename(out_dir)
    return summary


def evaluate_v2_checkpoints(trainer, exp_dir, baseline_dir, csv_path, best, eval_batch_size):
    report_path = exp_dir / "method2_v2_comparison.md"
    if report_path.is_file():
        print(report_path.read_text(encoding="utf-8"), flush=True)
        print(f"Existing v2 comparison: {report_path}", flush=True)
        return

    baseline_path = baseline_dir / PREDICTIONS
    if not baseline_path.is_file():
        raise FileNotFoundError(f"The original UV predictions are required for the four comparison tables: {baseline_path}")
    baseline_rows = read_predictions(baseline_path)
    trainer._enable_lora_if_needed(STAGE_NAME)
    model = trainer._get_model()
    if not model.lora_enabled:
        raise RuntimeError("Stage 4 LoRA must be enabled before loading a v2 checkpoint")
    decoder = model.llm.get_base_model()
    decoder.gradient_checkpointing_disable()
    model.llm.config.use_cache = True
    model.eval()
    if decoder.config._attn_implementation != "eager":
        raise ValueError("Method 2 v2 evaluation requires eager attention")
    test = SleepEDFCoTQADataset("test", EOS_TOKEN=model.get_eos_token())
    verify_test_order(test, baseline_rows, TEST_SIZE)
    signal_rows = load_test_signal_table(str(csv_path))
    print(f"V2 native evaluation: device={model.device}, dtype={model.llm.get_input_embeddings().weight.dtype}, "
          f"use_cache={model.llm.config.use_cache}, gradient_checkpointing={decoder.is_gradient_checkpointing}, "
          f"batch_size={eval_batch_size}, attention=eager", flush=True)

    baseline = score_baseline(baseline_path, exp_dir, signal_rows, baseline_rows)
    evaluations = {}
    notes = []
    evaluation_root = exp_dir / "evaluations"
    evaluation_root.mkdir(exist_ok=True)
    for criterion, name in V2_SELECTIONS.items():
        epoch = best[criterion]["epoch"]
        if criterion == "total_loss" and epoch == best["clean_total_loss"]["epoch"]:
            notes.append(f"Both validation criteria selected epoch {epoch}. The clean-total checkpoint was scored once.")
            continue
        stats = evaluate_checkpoint(trainer, model, test, signal_rows, evaluation_root / name,
                                    name, criterion, best[criterion], eval_batch_size)
        evaluations[name] = stats
        runtime = stats["runtime"]
        notes.append(f"{name} selected epoch {epoch}. Effective batch size {runtime['batch_size']}, "
                     f"batch check {runtime['batch_check']}, generation time {runtime['generation_seconds']:.1f}s.")

    lines = ["# Sleep-CoT Method 2 v2 vs `sleep_from_m4_uv`", "",
             "Evaluated 930 windows in the original test order. V2 uses native greedy generation with eager attention.",
             "The UV baseline column uses the original stored predictions.", *notes, ""]
    columns = {"sleep_from_m4_uv": baseline, **evaluations}
    report = "\n".join(lines + comparison_tables(columns, include_v2_metrics=True)) + "\n"
    summary_path = exp_dir / "method2_v2_comparison.json"
    if not summary_path.exists():
        write_json(summary_path, {"baseline": baseline, "evaluations": evaluations, "checkpoint_selection": best})
    with report_path.open("x", encoding="utf-8") as stream:
        stream.write(report)
    print(report, flush=True)
    print(f"Comparison saved to {report_path}", flush=True)
