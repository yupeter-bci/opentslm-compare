"""Greedy decoding with single-window prefill and independently aligned batched caches."""

import json
from contextlib import contextmanager, nullcontext
from itertools import chain
from time import perf_counter

import torch
from torch.nn import functional as F
from tqdm.auto import tqdm
from transformers import DynamicCache

from experiment.uv_fix.evaluate_m4_uv import CANONICAL_5_CLASSES
from opentslm.model_config import PATCH_SIZE
from opentslm.time_series_datasets.util import extend_time_series_to_match_patch_size_and_aggregate
from scripts.eval_m2_bos_probe_full import MAX_NEW_TOKENS, first_two_match, generation_options, greedy_config


def _prepare_batch(test, start, stop):
    return extend_time_series_to_match_patch_size_and_aggregate(
        [test[i].copy() for i in range(start, stop)], patch_size=PATCH_SIZE,
    )


def merge_prefill_caches(caches, width):
    """Left-pad each layer's physical cache slots in the same order as its mask."""
    def stack(parts):
        return torch.cat([F.pad(row, (0, 0, width - row.shape[-2], 0)) for row in parts])

    individual = [cache.to_legacy_cache() for cache in caches]
    merged = []
    for layer in zip(*individual, strict=True):
        keys, values = zip(*layer, strict=True)
        merged.append((stack(keys), stack(values)))
    return DynamicCache.from_legacy_cache(tuple(merged))


def greedy_from_prefill(model, prompts, max_new_tokens=MAX_NEW_TOKENS):
    """Preserve each prompt's unpadded prefill and run batched cached query steps."""
    method = model.method1
    device = prompts[0].embeddings.device
    lengths = torch.cat([row.attention.sum(-1) for row in prompts]).long()
    eos = model.tokenizer.eos_token_id
    prefilled, projections, first = [], [], []
    finite = torch.ones((), dtype=torch.bool, device=device)
    for row in prompts:
        # Single-window input has no padding. Logical IDs equal its cache slots.
        positions = torch.arange(row.embeddings.shape[1], device=device)
        with method.bind(row.memory, row.memory_mask, cache_kv=True) as projected:
            result = model.llm(
                inputs_embeds=row.embeddings, attention_mask=row.attention, use_cache=True, return_dict=True,
                cache_position=positions, position_ids=positions[None, :], logits_to_keep=1,
            )
        prefilled.append(result.past_key_values)
        projections.append(projected)
        maximum, token = result.logits[:, -1].max(dim=-1)
        finite &= maximum.isfinite().all()
        first.append(token)
    token = torch.cat(first)
    tokens = [token]
    finished = token.eq(eos)
    if max_new_tokens == 1 or finished.all():
        if not finite:
            raise FloatingPointError("Nonfinite Method 1 prefill logits")
        return token[:, None]

    width = max(row.embeddings.shape[1] for row in prompts)
    cache = merge_prefill_caches(prefilled, width)
    del prefilled
    positions = torch.arange(width + max_new_tokens, device=device)
    mask = (positions[None, :] >= width - lengths[:, None]).long()
    memory = torch.cat([row.memory for row in prompts])
    memory_mask = torch.cat([row.memory_mask for row in prompts])
    projected = {key: tuple(torch.cat(tensors) for tensors in zip(*(cache[key] for cache in projections), strict=True))
                 for key in method.reanchor}
    with method.bind(memory, memory_mask, cache_kv=True, projected=projected, finished_rows=finished):
        for step in range(max_new_tokens - 1):
            slot = width + step
            result = model.llm(
                input_ids=token[:, None], attention_mask=mask[:, :slot + 1],
                past_key_values=cache, use_cache=True, return_dict=True, logits_to_keep=1,
                position_ids=lengths[:, None] + step, cache_position=positions[slot:slot + 1],
            )
            cache = result.past_key_values
            maximum, token = result.logits[:, -1].max(dim=-1)
            finite &= (maximum.isfinite() | finished).all()
            token = token.masked_fill(finished, eos)
            tokens.append(token)
            finished |= token.eq(eos)
            if finished.all():
                break
    if not finite:
        raise FloatingPointError("Nonfinite Method 1 decode logits")
    return torch.stack(tokens, dim=1)


@contextmanager
def _full_accumulation():
    """Use full-precision CUDA accumulation for parity checks and decoding."""
    matmul = torch.backends.cuda.matmul
    previous = (matmul.allow_bf16_reduced_precision_reduction,
                matmul.allow_fp16_reduced_precision_reduction, torch.get_float32_matmul_precision())
    matmul.allow_bf16_reduced_precision_reduction = False
    matmul.allow_fp16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction, matmul.allow_fp16_reduced_precision_reduction, precision = previous
        torch.set_float32_matmul_precision(precision)


@contextmanager
def _decoder_precision(llm, target):
    """Temporarily change the base storage dtype and keep the FP32 LoRA tensors intact."""
    original = llm.get_input_embeddings().weight.dtype
    decoder = llm.get_base_model()
    attention = decoder.config._attn_implementation
    changed = []
    try:
        if original != target:
            for tensor in chain(llm.parameters(), llm.buffers()):
                if tensor.dtype == original:
                    changed.append((tensor, tensor.data))
                    tensor.data = tensor.data.to(dtype=target)
        yield
    finally:
        for tensor, initial in changed:
            tensor.data = initial
        if decoder.config._attn_implementation != attention:
            decoder.set_attn_implementation(attention)


def decode_batch(model, test, start, stop, native_options, *, single=False):
    batch = _prepare_batch(test, start, stop)
    prompts = [model.method1.prepare(model, [sample]) for sample in batch]
    if single:
        prompt, = prompts
        with model.method1.bind(prompt.memory, prompt.memory_mask, cache_kv=True):
            tokens = model.llm.generate(inputs_embeds=prompt.embeddings, attention_mask=prompt.attention,
                                        max_new_tokens=MAX_NEW_TOKENS, **native_options)
    else:
        tokens = greedy_from_prefill(model, prompts, MAX_NEW_TOKENS)
    labels = [None] * len(batch)
    if model.method1.auxiliary is not None:
        labels = [CANONICAL_5_CLASSES[model.method1.signal_logits(row).argmax(-1).item()]
                  for row in prompts]
    return list(zip(model.tokenizer.batch_decode(tokens, skip_special_tokens=True), labels, strict=True))


def check_batching(model, test, count, requested, options, *, allow_reduction=True, residuals=None):
    size = min(count, requested)
    if size == 1:
        return 1, [], "single-window"
    decoder = model.llm.get_base_model()
    def probe(start, stop, *, single=False):
        with model.method1.measure_residuals() if residuals is not None else nullcontext() as measured:
            outputs = decode_batch(model, test, start, stop, options, single=single)
        return outputs, measured

    singles = [probe(i, i + 1, single=True) for i in range(2)]
    reference = [outputs[0] for outputs, _ in singles]
    texts = [text for text, _ in reference]
    for backend in ("eager", "sdpa"):
        if backend == "sdpa" and not hasattr(decoder, "set_attn_implementation"):
            continue
        try:
            if backend == "sdpa":
                decoder.set_attn_implementation(backend)
            print(f"Method 1 batch check: unpadded prefill, batch={size}, {backend}; reference=single eager", flush=True)
            candidate, measured = probe(0, size)
        except (ArithmeticError, RuntimeError, ValueError) as error:
            print(f"Method 1 {backend} batch check unavailable: {error}", flush=True)
            if model.llm.get_input_embeddings().weight.is_cuda:
                torch.cuda.empty_cache()
            continue
        if first_two_match(texts, [text for text, _ in candidate], f"{backend} batch={size}"):
            if residuals is not None:
                residuals.merge(measured)
            print(f"Method 1 batch check passed at batch={size} ({backend}).", flush=True)
            return size, candidate, f"passed-{backend}"
    if decoder.config._attn_implementation != "eager":
        decoder.set_attn_implementation("eager")
    if not allow_reduction:
        return None
    for reduced in (candidate for candidate in (8, 4, 2) if candidate < size):
        print(f"Method 1 batch check: retrying eager with batch={reduced}", flush=True)
        try:
            candidate, measured = probe(0, reduced)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        if first_two_match(texts, [text for text, _ in candidate], f"eager batch={reduced}"):
            if residuals is not None:
                residuals.merge(measured)
            print(f"Method 1 batch check passed at batch={reduced} (eager).", flush=True)
            return reduced, candidate, "passed-eager-reduced"
    print("Method 1 batch check failed at all tried sizes; using native single-window decode.", flush=True)
    if residuals is not None:
        for _, measured in singles:
            residuals.merge(measured)
    return 1, reference, "fallback-single"


def _write_predictions(model, test, path, options, effective, first):
    with path.open("x", encoding="utf-8", newline="\n") as stream, tqdm(
        total=len(test), desc="Method 1 generation", unit="window",
    ) as progress:
        index = 0
        while index < len(test):
            outputs = first if index == 0 and first else decode_batch(
                model, test, index, min(len(test), index + effective), options, single=effective == 1,
            )
            for text, label in outputs:
                sample = test[index]
                row = {key: sample[key] for key in ("pre_prompt", "time_series_text", "post_prompt")}
                row.update(gold=sample["answer"], generated=text, signal_prediction=label)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                index += 1
            stream.flush()
            progress.update(len(outputs))


def _runtime(model, effective, status, source_dtype, started):
    return {
        "batch_size": effective, "batch_check": status, "attention": model.llm.config._attn_implementation,
        "dtype": str(model.llm.get_input_embeddings().weight.dtype), "source_dtype": str(source_dtype), "use_cache": True,
        "gradient_checkpointing": False, "prompt_encoding": "single-window",
        "generation_seconds": perf_counter() - started,
    }


def _generate_at_precision(model, test, path, batch_size, options, source_dtype, started, *, allow_reduction):
    method = model.method1
    with method.measure_residuals() if method.reports_residuals else nullcontext() as residuals:
        checked = check_batching(
            model, test, len(test), batch_size, options, allow_reduction=allow_reduction, residuals=residuals,
        )
        if checked is None:
            return None
        effective, first, status = checked
        _write_predictions(model, test, path, options, effective, first)
        runtime = _runtime(model, effective, status, source_dtype, started)
        if residuals is not None:
            runtime["residual_norm_ratio"] = residuals.means()
            print(f"Method 1 test residual_norm_ratio: {runtime['residual_norm_ratio']}", flush=True)
        return runtime


@torch.inference_mode()
def generate_method1_predictions(model, test, path, batch_size):
    started = perf_counter()
    options = generation_options(model, greedy_config(model))
    weight = model.llm.get_input_embeddings().weight
    original = weight.dtype
    precisions = [original]
    if batch_size > 1 and weight.is_cuda and original == torch.bfloat16:
        # FP16 keeps the tensor-core path with finer mantissa resolution. FP32 is
        # a second parity option when low-precision decode still changes argmax.
        precisions += [torch.float16, torch.float32]
    with _full_accumulation():
        for dtype in precisions:
            try:
                with _decoder_precision(model.llm, dtype):
                    print(f"Method 1 parity probe: {dtype}, single-window prefill, exact text comparison "
                          "against eager single-window decode at the same precision.", flush=True)
                    runtime = _generate_at_precision(
                        model, test, path, batch_size, options, original, started, allow_reduction=False,
                    )
                    if runtime is not None:
                        return runtime
            except torch.cuda.OutOfMemoryError:
                if path.exists():
                    raise
                torch.cuda.empty_cache()
                print(f"Method 1 could not fit the {dtype} parity probe; continuing the checks.", flush=True)
        with _decoder_precision(model.llm, original):
            return _generate_at_precision(model, test, path, batch_size, options, original, started, allow_reduction=True)
