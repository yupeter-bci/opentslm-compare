"""Prepare audits, train v2, and score the saved checkpoints with a shared run log."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiment.har_vs_m4.trainer import configure_sleep_dataset_path  # noqa: E402
from experiment.uv_fix.run_m4_uv import (  # noqa: E402
    DEFAULT_LLM, METHOD1_V11_EXP_NAME, METHOD1_V11_PRESET, METHOD2_V2_EXP_NAME, METHOD2_V21_EXP_NAME,
    add_method1_arguments, method1_config, method1_experiment,
)
from scripts.eval_m2_bos_probe_full import DEFAULT_BASELINE, PREDICTIONS, llama_snapshot, repo_path  # noqa: E402


def run_logged(arguments, log):
    command = [sys.executable, "-X", "utf8", "-B", "-u", *map(str, arguments)]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as child:
        for line in child.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        if child.wait():
            raise SystemExit(f"{arguments[0]} exited with code {child.returncode}. See {log.name}.")


def ensure_audits(audit_dir, exp_dir, sleep_csv, snapshot, log):
    paths = [audit_dir / f"{split}_phys_audit.csv" for split in ("train", "val")]
    missing = [path for path in paths if not path.is_file() or not path.stat().st_size]
    if not missing:
        return
    audit_dir.mkdir(parents=True, exist_ok=True)
    # Keep any pre-existing valid audit table when only the other split needs regeneration.
    with TemporaryDirectory(prefix=".audit-", dir=exp_dir) as scratch:
        run_logged([Path("scripts") / "audit_sleep_train_physics.py", "--sleep-csv", sleep_csv,
                    "--tokenizer", snapshot, "--output-dir", scratch], log)
        for path in missing:
            if not path.is_file() or not path.stat().st_size:
                (Path(scratch) / path.name).replace(path)


def main(*, ans_class_weight_mode="none", use_method1=False, method1_v11=False):
    weighted_answers = ans_class_weight_mode == "inv_sqrt"
    version = "Method 1 on Method 2 v2.1" if use_method1 else ("Method 2 v2.1" if weighted_answers else "Method 2 v2")
    if method1_v11:
        version = "Method 1 v1.1 on Method 2 v2.1"
    parser = argparse.ArgumentParser(description=f"Prepare audits, train {version}, and score its checkpoints.")
    parser.add_argument("--sleep_csv", default=os.environ.get("SLEEP_COT_CSV"))
    parser.add_argument("--llm_id", default=os.environ.get("LLM_ID"),
                        help="Optional local Llama snapshot directory")
    parser.add_argument("--m4_ckpt", default=os.environ.get("M4_CKPT"))
    parser.add_argument("--baseline_dir", type=Path, default=os.environ.get("BASELINE_UV_DIR", DEFAULT_BASELINE))
    parser.add_argument("--gpu", default=os.environ.get("GPU_ID", "0"))
    parser.add_argument("--eval_batch_size", type=int, default=16)
    if use_method1:
        add_method1_arguments(parser, enabled=True)
        parser.add_argument("--eval_only", action="store_true", help="Score the already trained Method 1 checkpoint")
        if method1_v11:
            parser.set_defaults(exp_name=METHOD1_V11_EXP_NAME,
                                **{f"m1_{name}": value for name, value in METHOD1_V11_PRESET.items()})
    args = parser.parse_args()
    grounding = method1_config(args) if use_method1 else None
    if args.eval_batch_size < 1:
        parser.error("--eval_batch_size must be positive")

    sleep_csv = configure_sleep_dataset_path(args.sleep_csv)
    baseline = repo_path(args.baseline_dir)
    for path in (sleep_csv, baseline / PREDICTIONS):
        if not path.is_file():
            parser.error(f"Required input is missing: {path}")
    snapshot = llama_snapshot(Path(args.llm_id) if args.llm_id and args.llm_id != DEFAULT_LLM else None)
    outputs = ROOT / "outputs"
    exp_name = method1_experiment(grounding) if use_method1 else (
        METHOD2_V21_EXP_NAME if weighted_answers else METHOD2_V2_EXP_NAME
    )
    exp_dir = outputs / exp_name
    if exp_dir.resolve() != exp_dir:
        parser.error(f"Expected an independent {version} directory: {exp_dir}")
    audit_dir = outputs / "method2_audit"
    if weighted_answers and audit_dir.resolve() != audit_dir:
        parser.error(f"Expected a local audit directory: {audit_dir}")
    exp_dir.mkdir(parents=True, exist_ok=True)
    run_args = [Path("experiment") / "uv_fix" / "run_m4_uv.py", "--use_method2_loss", "--method2_v2",
                "--class_balance_cot_weight", "--hard_cot_weight", "0.2", "--ans_loss_weight", "0.25",
                "--loss_norm_mode", "none", "--early_stop_metric", "clean_total_loss",
                "--sleep_stats_unit", "uv", "--batch_size", "4", "--seed", "42", "--gradient_checkpointing",
                "--sleep_csv", sleep_csv, "--llm_id", snapshot, "--gpu", args.gpu,
                "--baseline_dir", baseline, "--audit_dir", audit_dir, "--eval_batch_size", args.eval_batch_size]
    if weighted_answers:
        run_args += ["--ans_class_weight_mode", ans_class_weight_mode, "--exp_name", exp_name]
    if grounding is not None:
        run_args += ["--use_method1", "--m1_num_spectral_tokens", grounding["num_spectral_tokens"],
                     "--m1_aux_loss_weight", grounding["aux_loss_weight"], "--m1_xattn_dim", grounding["xattn_dim"],
                     "--m1_xattn_layers", ",".join(map(str, grounding["xattn_layers"]))]
        for name in ("spectral_tokens", "aux_head", "deep_xattn"):
            run_args.append(f"--m1_use_{name}" if grounding[f"use_{name}"] else f"--no-m1_use_{name}")
        if "xattn_init_mode" in grounding:
            for name in ("xattn_init_mode", "xattn_init_alpha", "xattn_lr", "num_evidence_tokens", "evidence_prob_dropout"):
                if grounding[name] is not None:
                    run_args += [f"--m1_{name}", grounding[name]]
            run_args.append("--m1_use_signal_evidence_tokens" if grounding["use_signal_evidence_tokens"]
                            else "--no-m1_use_signal_evidence_tokens")
    if args.m4_ckpt:
        run_args += ["--m4_ckpt", args.m4_ckpt]
    with (exp_dir / "run.log").open("a", encoding="utf-8", newline="\n") as log:
        ensure_audits(audit_dir, exp_dir, sleep_csv, snapshot, log)
        if not (use_method1 and args.eval_only):
            run_logged([*run_args, "--skip_post_eval"], log)
        run_logged([*run_args, "--eval_only"], log)


if __name__ == "__main__":
    main()
