"""Compare unchanged Sleep-CoT generation with one extra Method 2 target BOS."""

import argparse
import os
import sys
from copy import deepcopy
from pathlib import Path
from statistics import mean

# Preserve the GPU index convention of the UV training and evaluation runner.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402
from huggingface_hub import try_to_load_from_cache  # noqa: E402

from experiment.har_vs_m4.trainer import (  # noqa: E402
    configure_sleep_dataset_path,
    load_sleep_eval_parser,
)
from experiment.uv_fix.evaluate_m4_uv import CANONICAL_5_CLASSES  # noqa: E402
from experiment.uv_fix.method2_loss import encode_target  # noqa: E402
from opentslm.model.llm.OpenTSLMSP import OpenTSLMSP  # noqa: E402
from opentslm.model_config import PATCH_SIZE  # noqa: E402
from opentslm.time_series_datasets.sleep.SleepEDFCoTQADataset import SleepEDFCoTQADataset  # noqa: E402
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate  # noqa: E402
from scripts.audit_sleep_train_physics import ANSWER_SEPARATOR, DEFAULT_TOKENIZER, STAGE_NAMES  # noqa: E402


DEFAULT_CHECKPOINT = (
    Path("outputs") / "sleep_from_m4_uv_m2_w01_l1" / "stage4_sleep_cot" / "checkpoints" / "best_total_loss.pt"
)
LLAMA_REVISION = "4e20de362430cd3b72f300e6b0f18e50e7166e08"
MAX_NEW_TOKENS = 2000  # Same cap as the Stage 4 test evaluator.


def repo_path(path: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else ROOT / path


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
    model = OpenTSLMSP(llm_id=str(snapshot), device=device).to(device)
    model.enable_lora(lora_r=16, lora_alpha=32, lora_dropout=0.0)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.encoder.load_state_dict(checkpoint["encoder_state"])
    model.projector.load_state_dict(checkpoint["projector_state"])
    model.load_lora_state_from_checkpoint(checkpoint, allow_missing=False)
    model.llm.config.use_cache = True
    model.eval()
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}, device: {device}", flush=True)
    return model


def canonical_answer(parser, text):
    return parser._canonicalize_label(parser.extract_answer(text))[0]


def stratified_examples(dataset, parser, sample_count):
    per_stage = sample_count // len(CANONICAL_5_CLASSES)
    groups = {stage: [] for stage in CANONICAL_5_CLASSES}
    for index in range(len(dataset)):
        sample = dataset[index]
        stage = canonical_answer(parser, sample["answer"])
        if stage in groups and len(groups[stage]) < per_stage:
            groups[stage].append((index, stage, sample))
    counts = {stage: len(samples) for stage, samples in groups.items()}
    if any(count != per_stage for count in counts.values()):
        raise ValueError(f"Could not draw {per_stage} examples per stage: {counts}")
    return [example for group in groups.values() for example in group]


def target_bos_id(model, gold, parser):
    target, _ = encode_target(model.tokenizer, gold, False, parser._canonicalize_label)
    token_id = target.ids[0].item()
    if token_id != model.tokenizer.bos_token_id or target.cot_mask[0] or target.ans_mask[0]:
        raise ValueError("Method 2 did not produce an unsupervised target BOS for this example")
    return token_id


def generate_with_bos(model, batch, bos, decode):
    prompt, mask = model.pad_and_apply_batch(batch)
    # Test generation is single-sample, so the last embedding belongs to the real prompt.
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


@torch.inference_mode()
def run_pairs(model, examples, parser, decoding):
    native_config = model.llm.generation_config
    print(f"Snapshot generation default: do_sample={native_config.do_sample}; A/B decoding: {decoding}")
    decode = {}
    if decoding == "greedy":
        config = deepcopy(native_config)
        config.do_sample = False
        config.temperature = None
        config.top_p = None
        decode["generation_config"] = config

    pairs = []
    for sample_idx, stage, sample in examples:
        bos = target_bos_id(model, sample["answer"], parser)
        if not pairs:
            print(f"Appending target BOS in B: {model.tokenizer.convert_ids_to_tokens(bos)} ({bos})")
        batch = extend_time_series_to_match_patch_size_and_aggregate([sample.copy()], patch_size=PATCH_SIZE)
        if decoding == "official":
            torch.manual_seed(42 + sample_idx)
        plain = model.generate(batch, max_new_tokens=MAX_NEW_TOKENS, **decode)[0]
        if decoding == "official":
            torch.manual_seed(42 + sample_idx)
        augmented = generate_with_bos(model, batch, bos, decode)
        pairs.append((sample_idx, stage, plain, augmented))
        print(f"[{len(pairs)}/{len(examples)}] test_idx={sample_idx:3} {STAGE_NAMES[stage]} "
              f"words A={len(plain.split())} B={len(augmented.split())}", flush=True)
    return pairs


def summarize(gold, texts, parser):
    preds = [canonical_answer(parser, text) for text in texts]
    # Match the supplemental rescore from the first run by fixing only these Wake variants.
    fixed = ["Wake" if pred in ('Wake"', 'Wake."') else pred for pred in preds]
    total = len(gold)

    def accuracy(labels):
        correct = sum(a == b for a, b in zip(gold, labels))
        return f"{correct}/{total} ({correct / total:.1%})"

    standard = sum(ANSWER_SEPARATOR in text for text in texts)
    return {
        "Standard `Answer: ` hit rate": f"{standard}/{total} ({standard / total:.1%})",
        "Mean generated words": f"{mean(len(text.split()) for text in texts):.2f}",
        "Unique raw outputs": str(len(set(texts))),
        "Official parsed accuracy": accuracy(preds),
        "Accuracy after quoted-Wake repair": accuracy(fixed),
    }


def print_results(pairs, parser):
    gold = [stage for _, stage, _, _ in pairs]
    a = summarize(gold, [plain for _, _, plain, _ in pairs], parser)
    b = summarize(gold, [augmented for _, _, _, augmented in pairs], parser)
    print("\n| Metric | Mode A: original prompt | Mode B: prompt + target BOS |")
    print("|---|---:|---:|")
    for metric in a:
        print(f"| {metric} | {a[metric]} | {b[metric]} |")
    print("\nOne raw generation pair per stage (first 250 characters)")
    seen = set()
    for sample_idx, stage, plain, augmented in pairs:
        if stage in seen:
            continue
        seen.add(stage)
        print(f"\ntest_idx={sample_idx} gt_stage={STAGE_NAMES[stage]}")
        print(f"  Mode A: {plain[:250]!r}\n  Mode B: {augmented[:250]!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--max_samples", type=int, choices=(5, 10, 15, 20), default=20)
    parser.add_argument("--sleep_csv", help="Existing Sleep-CoT CSV path, relative to the repo or absolute")
    parser.add_argument("--llm_id", type=Path, help="Local directory for the same Llama snapshot")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--decode", choices=("greedy", "official"), default="greedy",
                        help="Greedy for both modes, or reuse the original sampling configuration in both")
    args = parser.parse_args()

    checkpoint = repo_path(args.ckpt)
    if not checkpoint.is_file():
        parser.error(f"Checkpoint missing: {checkpoint}. Run on the machine with the trained weights.")
    csv_path = configure_sleep_dataset_path(args.sleep_csv)
    if not csv_path.is_file():
        parser.error(f"Sleep-CoT CSV missing: {csv_path}. Pass --sleep_csv with the existing data.")
    snapshot = llama_snapshot(args.llm_id)

    model = load_model(snapshot, checkpoint, args.device)
    SleepEDFCoTQADataset.set_stats_unit("uv")
    test = SleepEDFCoTQADataset("test", EOS_TOKEN=model.get_eos_token())
    if len(test) != 930:
        raise ValueError(f"Expected 930 Sleep-CoT test windows, found {len(test)}")
    official_parser = load_sleep_eval_parser()
    examples = stratified_examples(test, official_parser, args.max_samples)
    print_results(run_pairs(model, examples, official_parser, args.decode), official_parser)


if __name__ == "__main__":
    main()
