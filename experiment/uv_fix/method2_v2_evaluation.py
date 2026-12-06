"""Evaluate Method 2 v2 with native generation and the original Sleep-CoT scorer."""

import csv
import gc
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter, sleep

import torch

from experiment.har_vs_m4.trainer import STAGE_NAME
from experiment.uv_fix.evaluate_m4_uv import export_records_csv, load_test_signal_table
from experiment.uv_fix.method2_trainer import V2_SELECTIONS, write_json
from experiment.uv_fix.run_m4_uv import METHOD2_V2_EXP_NAME, METHOD2_V21_EXP_NAME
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


REQUIRED_OUTPUTS = (PREDICTIONS, Path("test_physics.csv"), Path("test_summary.json"))


def _has_scored_outputs(directory):
    return all((directory / path).is_file() and (directory / path).stat().st_size for path in REQUIRED_OUTPUTS)


def _retry_permission(operation):
    for attempt in range(5):
        try:
            return operation()
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.5)


def _finalize_staged_dir(staged, out_dir):
    root = out_dir.parent.resolve()
    destination = out_dir.resolve()
    source = staged.resolve()
    if (root.name != "evaluations" or out_dir.name not in V2_SELECTIONS.values()
            or destination != root / out_dir.name or source.parent.parent != root
            or not source.parent.name.startswith(f".{out_dir.name}-") or source.name != "completed"):
        raise ValueError(f"Unsafe v2 evaluation move: {staged} -> {out_dir}")
    if not _has_scored_outputs(source):
        raise ValueError(f"Staged evaluation is missing scored outputs: {source}")

    # Scoring calls have returned and closed their files. Release any remaining Python handles.
    gc.collect()
    if destination.exists():
        if not destination.is_dir():
            raise FileExistsError(destination)
        _retry_permission(lambda: shutil.rmtree(destination))
    try:
        _retry_permission(lambda: os.replace(source, destination))
    except PermissionError:
        if os.name != "nt":
            raise
        print(f"WARNING: Windows locked the staged directory. Copying to {destination}.", flush=True)
        shutil.copytree(source, destination, dirs_exist_ok=True)
        if not _has_scored_outputs(destination) or any(
            (destination / path).stat().st_size != (source / path).stat().st_size for path in REQUIRED_OUTPUTS
        ):
            raise OSError(f"Evaluation copy verification failed; staged results kept at {source}")
        try:
            shutil.rmtree(source)
        except OSError as error:
            print(f"WARNING: Evaluation saved, but could not clean up {source}: {error}", flush=True)


def score_baseline(path, work_dir, signal_rows, raw):
    # The official scorer writes auxiliary files. Run it against a scratch copy.
    with TemporaryDirectory(prefix=".uv-score-", dir=work_dir, ignore_cleanup_errors=True) as scratch:
        staged = Path(scratch)
        (staged / PREDICTIONS).parent.mkdir(parents=True)
        shutil.copyfile(path, staged / PREDICTIONS)
        summary, _ = evaluate_predictions(staged, signal_rows, raw, None)
    return summary


def _read_summary(path):
    if path.is_file():
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(summary, dict):
                return summary
        except (OSError, ValueError) as error:
            print(f"WARNING: Could not read evaluation summary at {path}: {error}", flush=True)
    return {}


def _find_complete_predictions(out_dir, test, criterion, epoch, backup=None):
    candidates = [out_dir / PREDICTIONS]
    candidates.extend(sorted(out_dir.parent.glob(f".{out_dir.name}-*/completed/{PREDICTIONS.as_posix()}")))
    if backup is not None:
        candidates.append(backup)
    for path in candidates:
        if not path.is_file():
            continue
        try:
            raw = read_predictions(path)
            if any(not isinstance(row.get("generated"), str) for row in raw):
                raise ValueError("A prediction row is missing its generated text")
            verify_test_order(test, raw, TEST_SIZE)
            summary = {}
            if path.parent.name == "results" and path.parent.parent.name == STAGE_NAME:
                summary = _read_summary(path.parents[2] / "test_summary.json")
            if (summary.get("checkpoint_epoch", epoch), summary.get("checkpoint_criterion", criterion)) != (epoch, criterion):
                raise ValueError("Prediction metadata belongs to another checkpoint")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            print(f"WARNING: Skipping unusable predictions at {path}: {error}", flush=True)
            continue
        return path, raw, summary
    return None


def _prepare_decoder(model):
    if not model.lora_enabled:
        raise RuntimeError("Stage 4 LoRA must be enabled before loading a v2 checkpoint")
    decoder = model.llm.get_base_model()
    decoder.gradient_checkpointing_disable()
    decoder.config.use_cache = True
    model.llm.config.use_cache = True
    model.eval()
    if decoder.config._attn_implementation != "eager":
        raise ValueError("Method 2 v2 evaluation requires eager attention")
    return decoder


def _generate_checkpoint(model, test, predictions, eval_batch_size):
    decoder = _prepare_decoder(model)
    dtype = str(model.llm.get_input_embeddings().weight.dtype)
    print(f"V2 native evaluation: device={model.device}, dtype={dtype}, "
          f"use_cache={model.llm.config.use_cache}, gradient_checkpointing={decoder.is_gradient_checkpointing}, "
          f"batch_size={eval_batch_size}, attention=eager, prompt_encoding=single-window", flush=True)
    config = greedy_config(model)
    started = perf_counter()
    with torch.inference_mode():
        batch, first_outputs, check_status = check_batching(
            model, test, TEST_SIZE, eval_batch_size, None, config, allow_sdpa=False
        )
        generate_predictions(predictions, model, test, TEST_SIZE, batch, None, config, first_outputs)
    return {"batch_size": batch, "attention": "eager", "batch_check": check_status,
            "dtype": dtype, "use_cache": model.llm.config.use_cache,
            "gradient_checkpointing": decoder.is_gradient_checkpointing,
            "prompt_encoding": "single-window", "generation_seconds": perf_counter() - started}


def evaluate_checkpoint(load_model, test, signals, out_dir, criterion, best, eval_batch_size, existing):
    epoch = best["epoch"]
    if (existing and existing[0] == out_dir / PREDICTIONS and _has_scored_outputs(out_dir)
            and existing[2].get("total") == TEST_SIZE and "contradictions_by_true_stage" in existing[2]):
        print(f"Reusing completed evaluation at {out_dir}", flush=True)
        return existing[2]

    # Keep the raw predictions discoverable if scoring or finalization fails.
    scratch = Path(mkdtemp(prefix=f".{out_dir.name}-", dir=out_dir.parent))
    staged = scratch / "completed"
    predictions = staged / PREDICTIONS
    predictions.parent.mkdir(parents=True)
    print(f"Staging {out_dir.name} at {staged}", flush=True)
    if existing:
        source, raw, previous = existing
        shutil.copyfile(source, predictions)
        runtime = {**previous.get("runtime", {}), "predictions_reused": True}
        print(f"Reusing {len(raw)} existing predictions from {source}", flush=True)
    else:
        print(f"Evaluating {out_dir.name}.pt, epoch {epoch}, with native generation", flush=True)
        model = load_model(out_dir.name, epoch)
        runtime = _generate_checkpoint(model, test, predictions, eval_batch_size)
        raw = read_predictions(predictions)

    summary, records = evaluate_predictions(staged, signals, raw, epoch)
    summary.update(checkpoint_criterion=criterion, checkpoint_val_loss=best["value"], target_bos=None,
                   decoding="greedy", runtime=runtime)
    export_records_csv(records, staged / "test_physics.csv")
    write_json(staged / "test_summary.json", summary)
    _finalize_staged_dir(staged, out_dir)
    if not staged.exists():
        try:
            scratch.rmdir()
        except OSError as error:
            print(f"WARNING: Evaluation saved, but could not remove {scratch}: {error}", flush=True)
    return summary


def _training_history(exp_dir):
    path = exp_dir / STAGE_NAME / "checkpoints" / "method2_loss_history.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{key: int(value) if key == "epoch" else float(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]


def _training_table(history, best):
    fields = ("train_total_loss", "val_total_loss", "val_clean_total_loss", "val_cot_loss", "val_clean_cot_loss", "val_ans_loss")
    weighted_answers = "val_ans_loss_unweighted" in history[0]
    if weighted_answers:
        fields += ("val_ans_loss_unweighted",)
    lines = ["", "## Training curve summary", "",
             f"Trained through epoch {history[-1]['epoch']}. "
             f"Best clean-total loss {best['clean_total_loss']['value']:.6f} at epoch {best['clean_total_loss']['epoch']}. "
             f"Best total loss {best['total_loss']['value']:.6f} at epoch {best['total_loss']['epoch']}."]
    if weighted_answers:
        lines += ["", "`val_ans_loss` uses the fixed training-set class weights."]
    lines += ["", f"| Epoch | {' | '.join(fields)} |", "|" + "---:|" * (len(fields) + 1)]
    for row in history:
        lines.append(f"| {row['epoch']} | {' | '.join(f'{row[field]:.6f}' for field in fields)} |")
    return lines


def evaluate_v2_run(exp_dir, baseline_dir, csv_path, best, eval_batch_size, eos_token, load_model,
                    *, require_existing_clean=False, clean_backup=None):
    report_path = exp_dir / "method2_v2_comparison.md"
    summary_path = exp_dir / "method2_v2_comparison.json"
    if report_path.is_file() and _read_summary(summary_path).get("training_history"):
        print(report_path.read_text(encoding="utf-8"), flush=True)
        print(f"Existing v2 comparison: {report_path}", flush=True)
        return

    test = SleepEDFCoTQADataset("test", EOS_TOKEN=eos_token, stats_unit="uv")
    evaluation_root = exp_dir / "evaluations"
    clean_name = V2_SELECTIONS["clean_total_loss"]
    existing_clean = _find_complete_predictions(
        evaluation_root / clean_name, test, "clean_total_loss", best["clean_total_loss"]["epoch"], clean_backup
    )
    if require_existing_clean and existing_clean is None:
        raise FileNotFoundError(
            f"No complete {TEST_SIZE}-row {clean_name} predictions found under {evaluation_root}. "
            "The previous version may have removed its scratch directory after the rename error. "
            "Pass --clean_predictions with a backup, or --regenerate_missing_clean to run inference only."
        )

    baseline_path = baseline_dir / PREDICTIONS
    if not baseline_path.is_file():
        raise FileNotFoundError(f"The original UV predictions are required for the four comparison tables: {baseline_path}")
    baseline_rows = read_predictions(baseline_path)
    verify_test_order(test, baseline_rows, TEST_SIZE)
    signal_rows = load_test_signal_table(str(csv_path))
    history = _training_history(exp_dir)
    if not history:
        raise ValueError("Missing rows in the v2 training loss history")

    baseline = score_baseline(baseline_path, exp_dir, signal_rows, baseline_rows)
    evaluations = {}
    notes = []
    evaluation_root.mkdir(exist_ok=True)
    for criterion, name in V2_SELECTIONS.items():
        epoch = best[criterion]["epoch"]
        if criterion == "total_loss" and epoch == best["clean_total_loss"]["epoch"]:
            notes.append(f"Both validation criteria selected epoch {epoch}. The clean-total checkpoint was scored once.")
            continue
        out_dir = evaluation_root / name
        existing = (existing_clean if criterion == "clean_total_loss"
                    else _find_complete_predictions(out_dir, test, criterion, epoch))
        stats = evaluate_checkpoint(load_model, test, signal_rows, out_dir, criterion,
                                    best[criterion], eval_batch_size, existing)
        evaluations[name] = stats
        runtime = stats.get("runtime", {})
        if "generation_seconds" in runtime:
            notes.append(f"{name} selected epoch {epoch}. Effective batch size {runtime['batch_size']}, "
                         f"batch check {runtime['batch_check']}, original generation time {runtime['generation_seconds']:.1f}s.")
        else:
            notes.append(f"{name} selected epoch {epoch}. Scored recovered predictions; generation timing is unavailable.")

    v21 = exp_dir.name == METHOD2_V21_EXP_NAME
    version = "v2.1" if v21 else "v2"
    references = {}
    if v21:
        reference_path = exp_dir.parent / METHOD2_V2_EXP_NAME / summary_path.name
        reference = _read_summary(reference_path)
        if reference:
            v2_baseline = reference.get("baseline", {})
            v2_clean = reference.get("evaluations", {}).get(clean_name, {})
            if v2_clean.get("total") == TEST_SIZE and v2_baseline.get("cm") == baseline["cm"]:
                references[f"v2 {clean_name}"] = v2_clean
                notes.append("The v2 reference uses its stored clean-total checkpoint scores.")
            else:
                print(f"WARNING: Skipping v2 reference with incompatible scores at {reference_path}", flush=True)

    lines = [f"# Sleep-CoT Method 2 {version} vs `sleep_from_m4_uv`", "",
             f"Evaluated {TEST_SIZE} windows in the original test order. {version} uses native greedy generation with eager attention.",
             "The UV baseline column uses the original stored predictions.", *notes, ""]
    current = {f"v2.1 {name}": stats for name, stats in evaluations.items()} if v21 else evaluations
    columns = {"sleep_from_m4_uv": baseline, **references, **current}
    report = "\n".join(lines + comparison_tables(columns, include_v2_metrics=True) + _training_table(history, best)) + "\n"
    report_path.write_text(report, encoding="utf-8")
    report_data = {"baseline": baseline, "evaluations": evaluations, "checkpoint_selection": best,
                   "training_history": history}
    if v21:
        report_data["references"] = references
    write_json(summary_path, report_data)
    print(report, flush=True)
    print(f"Comparison saved to {report_path}", flush=True)


def evaluate_v2_checkpoints(trainer, exp_dir, baseline_dir, csv_path, best, eval_batch_size):
    def load_model(name, expected_epoch):
        trainer._enable_lora_if_needed(STAGE_NAME)
        epoch, _ = trainer._load_checkpoint(STAGE_NAME, None, None, eval_only=True, checkpoint_name=f"{name}.pt")
        if epoch != expected_epoch:
            raise ValueError(f"{name}.pt has epoch {epoch}, expected {expected_epoch}")
        return trainer._get_model()

    evaluate_v2_run(exp_dir, baseline_dir, csv_path, best, eval_batch_size,
                    trainer._get_model().get_eos_token(), load_model)
