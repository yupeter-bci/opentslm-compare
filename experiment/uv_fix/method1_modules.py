"""Signal-only memory, auxiliary head and gated Llama re-anchoring."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiment.uv_fix.method1_features import FEATURE_NAMES
from scripts.eval_m2_bos_probe_full import left_pad_prompt


@dataclass
class EEGPrompt:
    embeddings: torch.Tensor
    attention: torch.Tensor
    memory: torch.Tensor
    memory_mask: torch.Tensor
    signal_logits: torch.Tensor | None = None


class SpectralAnchors(nn.Module):
    def __init__(self, width, tokens, hidden=128):
        super().__init__()
        self.tokens = tokens
        self.projection = nn.Sequential(
            nn.LayerNorm(len(FEATURE_NAMES)), nn.Linear(len(FEATURE_NAMES), hidden), nn.GELU(),
            nn.Linear(hidden, tokens * width),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, features):
        return self.norm(self.projection(features).reshape(features.shape[0], self.tokens, -1))


class SignalHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.score = nn.Linear(width, 1)
        self.classifier = nn.Linear(width, 5)

    def forward(self, memory, mask, *, return_pooled=False):
        memory = memory.float()
        scores = self.score(memory).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(dim=-1)
        pooled = torch.sum(memory * scores.unsqueeze(-1), dim=1)
        logits = self.classifier(pooled)
        return (pooled, logits) if return_pooled else logits


class SignalEvidenceTokens(nn.Module):
    def __init__(self, width, tokens, probability_dropout, hidden=128):
        super().__init__()
        self.tokens = tokens
        self.probability_dropout = probability_dropout
        self.signal_norm = nn.LayerNorm(width)
        self.projection = nn.Sequential(nn.Linear(width + 5, hidden), nn.GELU(), nn.Linear(hidden, tokens * width))
        self.token_norm = nn.LayerNorm(width)

    def forward(self, probabilities, pooled):
        probabilities = probabilities.detach()
        if self.training and self.probability_dropout:
            replaced = torch.rand((probabilities.shape[0], 1), device=probabilities.device) < self.probability_dropout
            probabilities = torch.where(replaced, 1 / probabilities.shape[-1], probabilities)
        features = torch.cat((probabilities, self.signal_norm(pooled.detach())), dim=-1)
        return self.token_norm(self.projection(features).reshape(features.shape[0], self.tokens, -1))


class ResidualNormRatios:
    """Accumulate a token-weighted mean for each layer without per-token CPU transfers."""

    def __init__(self, layers):
        self.layers = tuple(layers)
        self.attention_mask = None
        self.totals = {}

    def add(self, layer, hidden, residual, finished_rows):
        numer = torch.linalg.vector_norm(residual.detach().float(), dim=-1)
        denom = torch.linalg.vector_norm(hidden.detach().float(), dim=-1) + 1e-6
        ratio = numer / denom
        if self.attention_mask is None:
            valid = torch.ones_like(ratio, dtype=torch.bool)
        else:
            valid = self.attention_mask[:, -ratio.size(1):].bool()
        if finished_rows is not None:
            valid = valid & ~finished_rows[:, None]
        self._accumulate(layer, ratio.masked_fill(~valid, 0.0).sum(), valid.sum())

    def _accumulate(self, layer, total, count):
        if layer in self.totals:
            old_total, old_count = self.totals[layer]
            total, count = old_total + total, old_count + count
        self.totals[layer] = total, count

    def merge(self, run):
        for layer, (total, count) in run.totals.items():
            self._accumulate(layer, total, count)

    def means(self):
        means = dict.fromkeys(self.layers, 0.0)
        means.update({layer: float(total / count.clamp_min(1)) for layer, (total, count) in self.totals.items()})
        return means


class GatedCrossAttention(nn.Module):
    def __init__(self, width, bottleneck, heads=4, *, init_mode="gate_zero", init_alpha=0.0):
        super().__init__()
        self.heads = heads
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, bottleneck, bias=False)
        self.key = nn.Linear(width, bottleneck, bias=False)
        self.value = nn.Linear(width, bottleneck, bias=False)
        self.output = nn.Linear(bottleneck, width, bias=False)
        self.alpha = nn.Parameter(torch.tensor(init_alpha if init_mode == "wo_zero" else 0.0))
        if init_mode == "wo_zero":
            nn.init.zeros_(self.output.weight)

    def _heads(self, tensor):
        return tensor.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def project_memory(self, memory):
        normalized = self.memory_norm(memory.float())
        return (self._heads(self.key(normalized)).to(memory.dtype),
                self._heads(self.value(normalized)).to(memory.dtype))

    def forward(self, hidden, key, value, mask):
        queries = self._heads(self.query(self.query_norm(hidden.float()))).to(key.dtype)
        attended = F.scaled_dot_product_attention(queries, key, value, attn_mask=mask[:, None, None, :])
        residual = self.output(attended.transpose(1, 2).flatten(-2).float())
        return self.alpha.tanh() * residual


class Method1Grounding(nn.Module):
    def __init__(self, width, config, feature_stats):
        super().__init__()
        self.config = config
        self.feature_stats = feature_stats
        self.spectral = SpectralAnchors(width, config["num_spectral_tokens"]) if config["use_spectral_tokens"] else None
        self.auxiliary = SignalHead(width) if config["use_aux_head"] else None
        self.reanchor = nn.ModuleDict({
            str(index): GatedCrossAttention(
                width, config["xattn_dim"], init_mode=config.get("xattn_init_mode", "gate_zero"),
                init_alpha=config.get("xattn_init_alpha", 0.0),
            )
            for index in (config["xattn_layers"] if config["use_deep_xattn"] else [])
        })
        self.evidence = None
        if config.get("use_signal_evidence_tokens", False):
            if self.auxiliary is None:
                raise ValueError("Signal-Evidence Tokens require the signal head")
            self.evidence = SignalEvidenceTokens(width, config["num_evidence_tokens"], config["evidence_prob_dropout"])
        self._context = ContextVar("method1_eeg_memory", default=None)
        self._residuals = ContextVar("method1_residuals", default=None)

    @property
    def reports_residuals(self):
        return bool(self.reanchor) and "xattn_init_mode" in self.config

    def install(self, llama):
        for key in self.reanchor:
            llama.model.layers[int(key)].register_forward_hook(self._hook(key))
        if self.reports_residuals:
            # PEFT can call LlamaForCausalLM.forward directly. The inner model
            # still goes through __call__ before converting the 2-D mask.
            llama.model.register_forward_pre_hook(self._capture_attention_mask, with_kwargs=True)

    def _capture_attention_mask(self, _module, _args, kwargs):
        monitor = self._residuals.get()
        if monitor is not None:
            monitor.attention_mask = kwargs.get("attention_mask")

    @contextmanager
    def measure_residuals(self):
        monitor = ResidualNormRatios(self.reanchor)
        token = self._residuals.set(monitor)
        try:
            yield monitor
        finally:
            self._residuals.reset(token)

    def _hook(self, key):
        def ground(_, __, hidden):
            context = self._context.get()
            if context is None:
                raise RuntimeError("Method 1 EEG memory must stay bound through forward and checkpoint recomputation")
            memory, mask, cache, finished_rows = context
            block = self.reanchor[key]
            if cache is None:
                projected = block.project_memory(memory)
            else:
                if key not in cache:
                    cache[key] = block.project_memory(memory)
                projected = cache[key]
            residual = block(hidden, *projected, mask)
            monitor = self._residuals.get()
            if monitor is not None:
                monitor.add(key, hidden, residual, finished_rows)
            return hidden + residual.to(hidden.dtype)
        return ground

    @contextmanager
    def _activate(self, context):
        token = self._context.set(context)
        try:
            yield
        finally:
            self._context.reset(token)

    def checkpoint_contexts(self):
        # Capture the forward batch now. CUDA autograd recomputes layers on a worker
        # thread whose Python context does not inherit the caller's ContextVar.
        return nullcontext(), self._activate(self._context.get())

    @contextmanager
    def bind(self, memory, mask, *, cache_kv=False, projected=None, finished_rows=None):
        if cache_kv and torch.is_grad_enabled():
            raise ValueError("Method 1 EEG K/V caching requires no-grad inference")
        cache = dict(projected or {}) if cache_kv else None
        with self._activate((memory, mask, cache, finished_rows)):
            yield cache

    def prepare(self, model, batch):
        if any(len(row["time_series"]) != 1 for row in batch):
            raise ValueError("Method 1 expects exactly one EEG series per Sleep-CoT window")
        memory = signal_logits = None

        def add_signal_tokens(projected):
            nonlocal memory, signal_logits
            memory = projected
            if self.spectral is not None:
                features = torch.as_tensor(np.stack([row["m1_features"] for row in batch]),
                                           device=projected.device, dtype=torch.float32)
                memory = torch.cat((projected, self.spectral(features).to(projected.dtype)), dim=1)
            if self.evidence is not None:
                base_mask = torch.ones_like(memory[..., 0], dtype=torch.bool)
                pooled, signal_logits = self.auxiliary(memory, base_mask, return_pooled=True)
                evidence = self.evidence(signal_logits.softmax(dim=-1), pooled)
                memory = torch.cat((memory, evidence.to(projected.dtype)), dim=1)
            return memory

        embeddings, attention = model.pad_and_apply_batch(batch, signal_transform=add_signal_tokens)
        return EEGPrompt(embeddings, attention, memory, torch.ones_like(memory[..., 0], dtype=torch.bool), signal_logits)

    def signal_logits(self, prompt):
        if prompt.signal_logits is not None:
            return prompt.signal_logits
        return self.auxiliary(prompt.memory, prompt.memory_mask)

    def generate(self, model, batch, **kwargs):
        prompts = [self.prepare(model, [sample]) for sample in batch]
        embeddings = pad_sequence([row.embeddings[0] for row in prompts], batch_first=True)
        attention = pad_sequence([row.attention[0] for row in prompts], batch_first=True)
        embeddings, attention = left_pad_prompt(embeddings, attention)
        memory = torch.cat([row.memory for row in prompts])
        memory_mask = torch.cat([row.memory_mask for row in prompts])
        with self.bind(memory, memory_mask, cache_kv=True):
            generated = model.llm.generate(inputs_embeds=embeddings, attention_mask=attention, **kwargs)
        return model.tokenizer.batch_decode(generated, skip_special_tokens=True)

    def gates(self):
        return {key: float(block.alpha.detach().tanh()) for key, block in self.reanchor.items()}

    def checkpoint_payload(self):
        return {"m1_config": self.config, "feature_stats": self.feature_stats, "weights": self.state_dict()}

    def restore_checkpoint(self, payload):
        if payload["m1_config"] != self.config or payload["feature_stats"] != self.feature_stats:
            raise ValueError("Method 1 checkpoint configuration or feature statistics do not match the run")
        self.load_state_dict(payload["weights"], strict=True)
