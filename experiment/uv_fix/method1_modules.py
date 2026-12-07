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

    def forward(self, memory, mask):
        memory = memory.float()
        scores = self.score(memory).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(dim=-1)
        return self.classifier(torch.sum(memory * scores.unsqueeze(-1), dim=1))


class GatedCrossAttention(nn.Module):
    def __init__(self, width, bottleneck, heads=4):
        super().__init__()
        self.heads = heads
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, bottleneck, bias=False)
        self.key = nn.Linear(width, bottleneck, bias=False)
        self.value = nn.Linear(width, bottleneck, bias=False)
        self.output = nn.Linear(bottleneck, width, bias=False)
        self.alpha = nn.Parameter(torch.zeros(()))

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
        return hidden + (self.alpha.tanh() * residual).to(hidden.dtype)


class Method1Grounding(nn.Module):
    def __init__(self, width, config, feature_stats):
        super().__init__()
        self.config = config
        self.feature_stats = feature_stats
        self.spectral = SpectralAnchors(width, config["num_spectral_tokens"]) if config["use_spectral_tokens"] else None
        self.auxiliary = SignalHead(width) if config["use_aux_head"] else None
        self.reanchor = nn.ModuleDict({
            str(index): GatedCrossAttention(width, config["xattn_dim"])
            for index in (config["xattn_layers"] if config["use_deep_xattn"] else [])
        })
        self._context = ContextVar("method1_eeg_memory", default=None)

    def install(self, llama):
        for key in self.reanchor:
            llama.model.layers[int(key)].register_forward_hook(self._hook(key))

    def _hook(self, key):
        def ground(_, __, hidden):
            context = self._context.get()
            if context is None:
                raise RuntimeError("Method 1 EEG memory must stay bound through forward and checkpoint recomputation")
            memory, mask, cache = context
            block = self.reanchor[key]
            if cache is None:
                projected = block.project_memory(memory)
            else:
                if key not in cache:
                    cache[key] = block.project_memory(memory)
                projected = cache[key]
            return block(hidden, *projected, mask)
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
    def bind(self, memory, mask, *, cache_kv=False, projected=None):
        if cache_kv and torch.is_grad_enabled():
            raise ValueError("Method 1 EEG K/V caching requires no-grad inference")
        cache = dict(projected or {}) if cache_kv else None
        with self._activate((memory, mask, cache)):
            yield cache

    def prepare(self, model, batch):
        if any(len(row["time_series"]) != 1 for row in batch):
            raise ValueError("Method 1 expects exactly one EEG series per Sleep-CoT window")
        memory = None

        def add_anchors(projected):
            nonlocal memory
            memory = projected
            if self.spectral is not None:
                features = torch.as_tensor(np.stack([row["m1_features"] for row in batch]),
                                           device=projected.device, dtype=torch.float32)
                memory = torch.cat((projected, self.spectral(features).to(projected.dtype)), dim=1)
            return memory

        embeddings, attention = model.pad_and_apply_batch(batch, signal_transform=add_anchors)
        return EEGPrompt(embeddings, attention, memory, torch.ones_like(memory[..., 0], dtype=torch.bool))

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
