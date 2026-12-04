"""Use the original UV test-generation and scoring path for Method 2 checkpoints."""

from collections import Counter
from pathlib import Path

from experiment.har_vs_m4.trainer import STAGE_NAME, compute_and_persist_sleep_metrics
from experiment.uv_fix.evaluate_m4_uv import (
    CANONICAL_5_CLASSES,
    build_experiment_records,
    export_records_csv,
    load_test_signal_table,
    summarize_single_experiment,
)
from experiment.uv_fix.method2_trainer import SELECTIONS, write_json
from opentslm.model_config import PATCH_SIZE
from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import SleepEDFCoTQADataset
from scripts.audit_sleep_train_physics import RULE_NAMES


REFERENCE_UV = {
    "accuracy": 747 / 930,
    "macro_f1": 0.6662210225275499,
    "n3_recall": 38 / 82,
    "contradiction_rate": 278 / 930,
}
QUADRANTS = ("R+C+", "R-C+", "R+C-", "R-C-")


def summarize(exp_dir, records, epoch):
    counts = Counter(
        f"R{'-' if row['has_contradiction'] else '+'}C{'+' if row['correct'] else '-'}"
        for row in records
    )
    summary = summarize_single_experiment(exp_dir, records)
    summary["checkpoint_epoch"] = epoch
    summary["quadrants"] = {key: counts[key] for key in QUADRANTS}
    return summary


def comparison_markdown(baseline, evaluations, baseline_source):
    names = list(evaluations)
    lines = [
        "# Sleep-CoT Method 2 vs `sleep_from_m4_uv`",
        "",
        baseline_source,
        "R+ means reasoning with zero triggered physical rules. C+ means the answer is correct.",
        "Generation and scoring use the original UV test protocol (930 windows).",
        "",
        f"| Metric | sleep_from_m4_uv | {' | '.join(names)} |",
        "|---|---:|" + "---:|" * len(names),
    ]
    for label, key, format_spec in (
        ("Accuracy", "accuracy", ".2%"), ("Macro-F1", "macro_f1", ".4f"),
        ("N3 Recall", "n3_recall", ".2%"), ("Hard contradiction rate", "contradiction_rate", ".2%"),
    ):
        values = [format(summary[key], format_spec) for summary in (baseline, *evaluations.values())]
        lines.append(f"| {label} | {' | '.join(values)} |")

    all_stats = dict(evaluations)
    if "per_class" in baseline:
        all_stats = {"sleep_from_m4_uv": baseline, **all_stats}
    lines += ["", "## Per-class Precision / Recall / F1", "",
              "| Model | Stage | Precision | Recall | F1 | Support |", "|---|---|---:|---:|---:|---:|"]
    for name, summary in all_stats.items():
        for stage in CANONICAL_5_CLASSES:
            stats = summary["per_class"][stage]
            lines.append(f"| {name} | {stage} | {stats['precision']:.4f} | {stats['recall']:.4f} | "
                         f"{stats['f1']:.4f} | {stats['support']} |")

    for title, items, field in (("Physical rules", RULE_NAMES, "contradiction_by_rule"),
                                ("Reasoning / classification quadrants", QUADRANTS, "quadrants")):
        lines += ["", f"## {title}", "", f"| Item | {' | '.join(all_stats)} |",
                  "|---|" + "---:|" * len(all_stats)]
        for item in items:
            cells = []
            for stats in all_stats.values():
                n = stats[field].get(item, 0)
                cells.append(f"{n} ({n / stats['total']:.2%})")
            lines.append(f"| {item} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def evaluate_checkpoints(trainer, exp_dir, baseline_dir, csv_path, best):
    trainer._enable_lora_if_needed(STAGE_NAME)
    if not trainer._get_model().lora_enabled:
        raise RuntimeError("Stage 4 LoRA must be enabled before loading Method 2 checkpoints")
    test = SleepEDFCoTQADataset("test", EOS_TOKEN=trainer._get_model().get_eos_token())
    signals = load_test_signal_table(str(csv_path))
    if len(test) != 930 or len(signals) != 930:
        raise ValueError("Expected the original 930 Sleep-CoT test samples")
    test_loader = trainer._merge_data_loaders([test], shuffle=False, batch_size=1, patch_size=PATCH_SIZE)
    baseline_file = baseline_dir / STAGE_NAME / "results" / "test_predictions.jsonl"
    baseline = REFERENCE_UV
    baseline_source = "Baseline uses the recorded UV reference metrics. Prediction files were unavailable."
    if baseline_file.is_file():
        baseline = summarize(baseline_dir, build_experiment_records(baseline_dir, signals), None)
        baseline_source = "Baseline metrics recomputed from the existing UV predictions."

    evaluations = {}
    for metric, name in SELECTIONS.items():
        expected_epoch = best[metric]["epoch"]
        checkpoint = exp_dir / STAGE_NAME / "checkpoints" / f"{name}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if metric == "total_loss" and expected_epoch == best["ans_loss"]["epoch"]:
            print(f"Both checkpoints selected epoch {expected_epoch}; using the best_ans_loss predictions.")
            break
        epoch, _ = trainer._load_checkpoint(
            STAGE_NAME, None, None, eval_only=True, checkpoint_name=f"{name}.pt"
        )
        if epoch is None or epoch != expected_epoch:
            raise ValueError(f"{name}.pt epoch {epoch} does not match the training record {expected_epoch}")
        out_dir = exp_dir / "evaluations" / name
        original_dir = trainer.results_dir
        try:
            trainer.results_dir = str(out_dir)
            trainer._evaluate_stage(STAGE_NAME, test_loader, STAGE_NAME, epoch=epoch)
        finally:
            trainer.results_dir = original_dir
        official = compute_and_persist_sleep_metrics(out_dir)
        records = build_experiment_records(out_dir, signals)
        export_records_csv(records, out_dir / "test_physics.csv")
        summary = summarize(out_dir, records, epoch)
        summary["accuracy"] = official["accuracy"]
        summary["macro_f1"] = official["macro_f1"]
        summary["checkpoint_criterion"] = metric
        summary["checkpoint_val_loss"] = best[metric]["value"]
        write_json(out_dir / "test_summary.json", summary)
        evaluations[name] = summary

    report = comparison_markdown(baseline, evaluations, baseline_source)
    report_path = Path(exp_dir) / "method2_comparison.md"
    report_path.write_text(report, encoding="utf-8")
    write_json(exp_dir / "method2_comparison.json", {
        "baseline_source": baseline_source, "baseline": baseline,
        "checkpoint_selection": best, "evaluations": evaluations,
    })
    print(report)
    print(f"Comparison saved to {report_path}")
