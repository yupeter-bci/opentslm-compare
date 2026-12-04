"""Check Method 2 on four real targets using a tiny CPU-only causal head."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiment.har_vs_m4.trainer import configure_sleep_dataset_path, load_sleep_eval_parser  # noqa: E402
from experiment.uv_fix.method2_loss import compute_method2_loss, encode_target, read_audit_table  # noqa: E402
from opentslm.time_series_datasets.sleep.sleepedf_cot_loader import TEST_FRAC, VAL_FRAC  # noqa: E402
from scripts.audit_sleep_train_physics import DEFAULT_OUTPUT_DIR, DEFAULT_TOKENIZER, SOURCE_STAGES, load_tokenizer  # noqa: E402


class TinyCausalHead(nn.Module):
    """Real autograd, with a small remapped vocabulary and no pretrained model."""

    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 12)
        self.head = nn.Linear(12, size)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, inputs_embeds, attention_mask, use_cache, return_dict):
        self.logits = self.head(inputs_embeds)
        self.logits.retain_grad()
        return SimpleNamespace(logits=self.logits)


class TinySP(nn.Module):
    def __init__(self, vocab_size, eos_id):
        super().__init__()
        self.llm = TinyCausalHead(vocab_size)
        # OpenTSLMSP uses EOS as padding when there is no separate pad token.
        self.tokenizer = SimpleNamespace(pad_token_id=eos_id)

    def pad_and_apply_batch(self, batch):
        ids = torch.zeros(len(batch), 3, dtype=torch.long)
        attention = torch.ones_like(ids)
        attention[0, -1] = 0
        return self.llm.embedding(ids), attention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-csv")
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    args = parser.parse_args()
    torch.manual_seed(42)

    path = configure_sleep_dataset_path(args.sleep_csv)
    if not path.is_file():
        parser.error("Pass --sleep-csv with an existing Sleep-CoT CSV file")
    rows = read_audit_table(args.audit_dir / "train_phys_audit.csv", 7434, 2072)
    read_audit_table(args.audit_dir / "val_phys_audit.csv", 930, 263)
    # Recreate the original ordered split from text metadata without parsing any waveforms.
    metadata = pd.read_csv(path, usecols=["label", "rationale"])
    train_val, _ = train_test_split(metadata, test_size=TEST_FRAC, random_state=42, stratify=metadata.label)
    train, _ = train_test_split(
        train_val, test_size=VAL_FRAC / (1.0 - TEST_FRAC), random_state=43, stratify=train_val.label
    )
    assert len(train) == len(rows)
    wake, n3 = SOURCE_STAGES["W"], SOURCE_STAGES["N3"]
    selected = [
        next(i for i, row in rows.items() if row["gt_stage"] == stage and row["has_hard_contradiction"] == hard
             and row["has_answer_sep"] == "1")
        for stage, hard in ((wake, "0"), (n3, "1"), (n3, "0"))
    ]
    selected.append(next(i for i, row in rows.items() if row["has_answer_sep"] == "0"))

    tokenizer, _ = load_tokenizer(args.tokenizer)
    canonicalize = load_sleep_eval_parser()._canonicalize_label
    targets = []
    for index in selected:
        sample, row = train.iloc[index], rows[index]
        text = sample.rationale
        if not text.endswith(tokenizer.eos_token):
            text += tokenizer.eos_token
        encoded, lengths = encode_target(tokenizer, text.strip(), row["has_hard_contradiction"] == "1", canonicalize)
        assert SOURCE_STAGES[sample.label] == row["gt_stage"]
        assert lengths == (int(row["cot_token_len"]), int(row["ans_token_len"]))
        assert encoded.ids[-1] == tokenizer.eos_token_id and encoded.ans_mask[-1]
        assert not encoded.cot_mask[-1] and not (encoded.cot_mask & encoded.ans_mask).any()
        targets.append(encoded)

    vocabulary = sorted({token for target in targets for token in target.ids.tolist()})
    dense_ids = {token: index for index, token in enumerate(vocabulary)}
    dense = [replace(t, ids=torch.tensor([dense_ids[token] for token in t.ids.tolist()])) for t in targets]
    model = TinySP(len(vocabulary), dense_ids[tokenizer.eos_token_id])
    losses = compute_method2_loss(model, [{"method2_target": t} for t in dense], 0.1, 1.0)
    valid_positions = torch.zeros_like(model.llm.logits[..., 0], dtype=torch.bool)
    for i, (index, original, target) in enumerate(zip(selected, targets, dense)):
        row = rows[index]
        cot_tokens = tokenizer.decode(original.ids[original.cot_mask])
        ans_tokens = tokenizer.decode(original.ids[original.ans_mask])
        separator = "Answer:" if row["has_answer_sep"] == "1" else "the correct classification for this EEG data is:"
        assert separator in ans_tokens and separator not in cot_tokens
        print(f"sample_idx={index} stage={row['gt_stage']} standard_sep={row['has_answer_sep']}")
        print(f"  cot_tokens={cot_tokens!r}\n  ans_tokens={ans_tokens!r}")
        print(f"  w_phys={losses.w_phys[i]:.1f} L_cot={losses.cot[i]:.6f} L_ans={losses.answer[i]:.6f}")

        # The target begins at position 3, so its labels use logits beginning at position 2.
        log_probs = model.llm.logits[i, 2:2 + len(target.ids)].log_softmax(dim=-1)
        token_losses = -log_probs[torch.arange(len(target.ids)), target.ids]
        torch.testing.assert_close(losses.cot[i], token_losses[target.cot_mask].mean())
        torch.testing.assert_close(losses.answer[i], token_losses[target.ans_mask].mean())
        weight = 0.1 if target.hard else 1.0
        torch.testing.assert_close(losses.total[i], (weight * losses.cot[i] + losses.answer[i]) / 2)
        torch.testing.assert_close(losses.w_phys[i], torch.tensor(weight))
        valid_positions[i, 2:2 + len(target.ids)] = target.cot_mask | target.ans_mask

    loss = losses.total.mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert not model.llm.logits.grad[~valid_positions].any()
    assert model.llm.logits.grad[valid_positions].abs().sum(dim=-1).gt(0).all()
    print(f"PASS: 4 targets, one CPU backward pass, loss={loss.item():.6f}, finite gradients, ignored padding/BOS")


if __name__ == "__main__":
    main()
