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
from experiment.uv_fix.evaluate_m4_uv import CANONICAL_5_CLASSES, export_records_csv, load_test_signal_table
from experiment.uv_fix.method2_trainer import V2_SELECTIONS, write_json
from experiment.uv_fix.run_m4_uv import METHOD1_EXP_NAME, METHOD1_V11_EXP_NAME, METHOD2_V2_EXP_NAME, METHOD2_V21_EXP_NAME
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


def evaluate_checkpoint(load_model, test, signals, out_dir, criterion, best, eval_batch_size, existing,
                        *, method1=False):
    epoch = best["epoch"]
    metadata = {}
    if method1 and existing:
        source, _, previous = existing
        metadata = _read_summary(source.parents[2] / "method1_generation.json")
        gates = metadata.get("gates", previous.get("method1", {}).get("gates", {}))
        previous_ratios = previous.get("runtime", {}).get("residual_norm_ratio", {})
        captured = metadata.get("runtime", {}).get("residual_norm_ratio", previous_ratios)
        if out_dir.parent.parent.name == METHOD1_V11_EXP_NAME and gates and captured.keys() != gates.keys():
            print("Recovered predictions lack the complete v1.1 residual statistics. Measuring them in a fresh staged evaluation.",
                  flush=True)
            existing = None
    if (existing and existing[0] == out_dir / PREDICTIONS and _has_scored_outputs(out_dir)
            and existing[2].get("total") == TEST_SIZE and "contradictions_by_true_stage" in existing[2]
            and (not method1 or "method1" in existing[2])):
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
        if method1:
            if "gates" not in metadata:
                raise ValueError(f"Method 1 predictions are missing their checkpoint gate metadata at {source}")
            gates = metadata["gates"]
            runtime = {**metadata.get("runtime", {}), **runtime}
            write_json(staged / "method1_generation.json", metadata)
        print(f"Reusing {len(raw)} existing predictions from {source}", flush=True)
    else:
        print(f"Evaluating {out_dir.name}.pt, epoch {epoch}, with native generation", flush=True)
        model = load_model(out_dir.name, epoch)
        if method1:
            from experiment.uv_fix.method1_generation import generate_method1_predictions

            _prepare_decoder(model)
            gates = model.method1.gates()
            write_json(staged / "method1_generation.json", {"gates": gates})
            runtime = generate_method1_predictions(model, test, predictions, eval_batch_size)
            write_json(staged / "method1_generation.json", {"gates": gates, "runtime": runtime})
        else:
            runtime = _generate_checkpoint(model, test, predictions, eval_batch_size)
        raw = read_predictions(predictions)

    summary, records = evaluate_predictions(staged, signals, raw, epoch)
    if method1:
        summary["method1"] = {"signal_head": _signal_scores(raw, records), "gates": gates}
        if "residual_norm_ratio" in runtime:
            summary["method1"]["residual_norm_ratio"] = runtime["residual_norm_ratio"]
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


def _signal_scores(raw, records):
    from sklearn.metrics import accuracy_score, f1_score

    predicted = [row["signal_prediction"] for row in raw]
    if all(stage is None for stage in predicted):
        return None
    if any(stage not in CANONICAL_5_CLASSES for stage in predicted):
        raise ValueError("Missing or invalid Method 1 signal-head predictions")
    truth = [row["gt"] for row in records]
    return {
        "accuracy": accuracy_score(truth, predicted),
        "macro_f1": f1_score(truth, predicted, labels=CANONICAL_5_CLASSES, average="macro", zero_division=0),
        "per_class_f1": dict(zip(CANONICAL_5_CLASSES, f1_score(
            truth, predicted, labels=CANONICAL_5_CLASSES, average=None, zero_division=0,
        ).tolist(), strict=True)),
        "signal_cot_agreement": sum(p == row["pred"] for p, row in zip(predicted, records, strict=True)) / len(records),
    }


def _method1_metrics(stats):
    metrics = {}
    signal = stats["signal_head"]
    if signal is None:
        metrics["Signal head"] = "Disabled"
    else:
        metrics.update({
            "Signal Accuracy": f"{signal['accuracy']:.2%}",
            "Signal Macro-F1": f"{signal['macro_f1']:.4f}",
            "Signal-CoT Agreement Rate": f"{signal['signal_cot_agreement']:.2%}",
            **{f"Signal {stage} F1": f"{value:.4f}" for stage, value in signal["per_class_f1"].items()},
        })
    if stats["gates"]:
        metrics.update({f"Layer {key} tanh(alpha)": f"{value:+.6f}" for key, value in stats["gates"].items()})
    else:
        metrics["Deep cross-attention"] = "Disabled"
    metrics.update({f"Layer {key} residual_norm_ratio": f"{value:.6e}"
                    for key, value in stats.get("residual_norm_ratio", {}).items()})
    return metrics


def _method1_table(columns):
    title = "## Table 5 · Signal head, Signal-CoT agreement and deep cross-attention"
    lines = ["", title, "", f"| Metric | {' | '.join(columns)} |", "|---|" + "---:|" * len(columns)]
    results = [_method1_metrics(stats) for stats in columns.values()]
    names = dict.fromkeys(metric for run in results for metric in run)
    lines += [f"| {metric} | {' | '.join(run.get(metric, '—') for run in results)} |" for metric in names]
    if any("residual_norm_ratio" in stats for stats in columns.values()):
        lines += ["", "Residual norm ratios average valid query tokens from prefill and cached decoding."]
    return lines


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
    has_aux = "train_eeg_aux_loss" in history[0]
    if has_aux:
        fields += ("train_eeg_aux_loss", "val_eeg_aux_loss", "val_eeg_aux_acc", "val_eeg_aux_macro_f1")
    ratio_fields = tuple(field for field in history[0] if field.startswith("val_residual_norm_ratio_"))
    fields += ratio_fields
    lines = ["", "## Training curve summary", "",
             f"Trained through epoch {history[-1]['epoch']}. "
             f"Best clean-total loss {best['clean_total_loss']['value']:.6f} at epoch {best['clean_total_loss']['epoch']}. "
             f"Best total loss {best['total_loss']['value']:.6f} at epoch {best['total_loss']['epoch']}."]
    if weighted_answers:
        lines += ["", "`val_ans_loss` uses the fixed training-set class weights."]
    if has_aux:
        lines += ["", "Train and validation total loss include weighted signal CE. Clean-total loss uses the "
                  "Method 2 v2.1 objective on clean windows for early stopping."]
    if ratio_fields:
        lines += ["", "Validation residual norm ratios average the attended prompt and target tokens."]
    lines += ["", f"| Epoch | {' | '.join(fields)} |", "|" + "---:|" * (len(fields) + 1)]
    for row in history:
        lines.append(f"| {row['epoch']} | {' | '.join(f'{row[field]:.6f}' for field in fields)} |")
    return lines


def evaluate_v2_run(exp_dir, baseline_dir, csv_path, best, eval_batch_size, eos_token, load_model,
                    *, require_existing_clean=False, clean_backup=None, method1_test_features=None):
    method1 = method1_test_features is not None
    method1_v11 = method1 and exp_dir.name == METHOD1_V11_EXP_NAME
    report_stem = "method1_comparison" if method1 else "method2_v2_comparison"
    report_path = exp_dir / f"{report_stem}.md"
    summary_path = exp_dir / f"{report_stem}.json"
    if report_path.is_file() and _read_summary(summary_path).get("training_history"):
        print(report_path.read_text(encoding="utf-8"), flush=True)
        print(f"Existing v2 comparison: {report_path}", flush=True)
        return

    test = SleepEDFCoTQADataset("test", EOS_TOKEN=eos_token, stats_unit="uv")
    if method1:
        from experiment.uv_fix.method1_features import GroundedSleepSplit

        test = GroundedSleepSplit(test, method1_test_features)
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
        if method1 and criterion == "total_loss":
            notes.append(f"The total-loss checkpoint at epoch {epoch} is retained as a training diagnostic.")
            continue
        out_dir = evaluation_root / name
        existing = (existing_clean if criterion == "clean_total_loss"
                    else _find_complete_predictions(out_dir, test, criterion, epoch))
        if method1:
            stats = evaluate_checkpoint(load_model, test, signal_rows, out_dir, criterion,
                                        best[criterion], eval_batch_size, existing, method1=True)
        else:
            stats = evaluate_checkpoint(load_model, test, signal_rows, out_dir, criterion,
                                        best[criterion], eval_batch_size, existing)
        evaluations[name] = stats
        runtime = stats.get("runtime", {})
        if "generation_seconds" in runtime:
            notes.append(f"{name} selected epoch {epoch}. Effective batch size {runtime['batch_size']}, "
                         f"batch check {runtime['batch_check']}, original generation time {runtime['generation_seconds']:.1f}s.")
            if method1 and "source_dtype" in runtime:
                notes.append(f"Decoder used {runtime['dtype']} with {runtime['attention']} attention. "
                             f"Original checkpoint decoder dtype was {runtime['source_dtype']}.")
        else:
            notes.append(f"{name} selected epoch {epoch}. Scored recovered predictions; generation timing is unavailable.")

    v21 = exp_dir.name == METHOD2_V21_EXP_NAME
    version = "v2.1" if v21 else "v2"
    references = {}
    reference_runs = []
    if v21 or method1:
        reference_version = "v2.1" if method1 else "v2"
        reference_name = METHOD2_V21_EXP_NAME if method1 else METHOD2_V2_EXP_NAME
        reference_runs.append((f"{reference_version} {clean_name}", reference_name, "method2_v2_comparison.json"))
    if method1_v11:
        reference_runs.append(("Method 1 v1.0", METHOD1_EXP_NAME, "method1_comparison.json"))
    for label, directory, filename in reference_runs:
        reference_path = exp_dir.parent / directory / filename
        reference = _read_summary(reference_path)
        if reference:
            v2_baseline = reference.get("baseline", {})
            v2_clean = reference.get("evaluations", {}).get(clean_name, {})
            if v2_clean.get("total") == TEST_SIZE and v2_baseline.get("cm") == baseline["cm"]:
                references[label] = v2_clean
                notes.append(f"The {label} reference uses its stored clean-total checkpoint scores.")
            else:
                print(f"WARNING: Skipping {label} reference with incompatible scores at {reference_path}", flush=True)

    lines = [f"# Sleep-CoT Method 2 {version} vs `sleep_from_m4_uv`", "",
             f"Evaluated {TEST_SIZE} windows in the original test order. {version} uses native greedy generation with eager attention.",
             "The UV baseline column uses the original stored predictions.", *notes, ""]
    current = {f"v2.1 {name}": stats for name, stats in evaluations.items()} if v21 else evaluations
    if method1:
        method_label = "Method 1 v1.1" if method1_v11 else "Method 1"
        lines[:3] = [f"# Sleep-CoT {method_label} on Method 2 v2.1", "",
                     f"Evaluated {TEST_SIZE} windows in the original test order with greedy generation."]
        current = {f"{method_label} + v2.1": evaluations[clean_name]}
    columns = {"sleep_from_m4_uv": baseline, **references, **current}
    lines += comparison_tables(columns, include_v2_metrics=True)
    if method1:
        method_columns = {label: stats["method1"] for label, stats in references.items() if "method1" in stats}
        method_columns[method_label] = evaluations[clean_name]["method1"]
        lines += _method1_table(method_columns)
    report = "\n".join(lines + _training_table(history, best)) + "\n"
    report_path.write_text(report, encoding="utf-8")
    report_data = {"baseline": baseline, "evaluations": evaluations, "checkpoint_selection": best,
                   "training_history": history}
    if v21 or method1:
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
                    trainer._get_model().get_eos_token(), load_model,
                    method1_test_features=trainer.m1_features["test"] if trainer.method1 is not None else None)
