"""Compare P(B) at the final A with the probability of other kinds of tokens.

Groups: B itself, the B tokens of the other pairs, the A tokens, background tokens
from the context, and every token outside the context. Each group is measured on the
evaluation inputs, and again after every earlier A is replaced by a random token.
Run from the repository root: python experiments/token_group_check.py
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from typing import TYPE_CHECKING

import torch

from head_interventions import bootstrap_interval, replace_earlier_triggers
from induction_pairs import Settings, build_data
from pair_config import ROOT
from pair_data import PairBatch, PairOccurrence
from pair_model import load_model

if TYPE_CHECKING:
    from transformer_lens import HookedTransformer

GROUPS = ("other_b", "a_tokens", "background_in_context", "outside_context")


def final_logits(model: HookedTransformer, data: PairBatch, events: list[PairOccurrence],
                 start: int, stop: int) -> torch.Tensor:
    """Full-vocabulary logits at each query, from one forward pass of sequences start..stop-1."""
    captured: dict[str, torch.Tensor] = {}

    def keep(value: torch.Tensor, hook) -> None:
        captured["resid"] = value

    last = model.cfg.n_layers - 1
    model.run_with_hooks(data.tokens[start:stop], return_type=None,
                         fwd_hooks=[(f"blocks.{last}.hook_resid_post", keep)])
    rows = torch.tensor([e.sequence_index - start for e in events])
    positions = torch.tensor([e.trigger_position for e in events])
    return captured["resid"][rows, positions] @ model.W_U + model.b_U


def group_masks(data: PairBatch, event: PairOccurrence, vocab: int) -> dict[str, torch.Tensor]:
    """One vocabulary mask per token group; together with B they cover the vocabulary once."""
    pairs = data.pairs[event.sequence_index]
    context = torch.zeros(vocab, dtype=torch.bool)
    context[data.tokens[event.sequence_index, :event.trigger_position + 1]] = True
    other_b = torch.zeros(vocab, dtype=torch.bool)
    other_b[[b for _, b in pairs if b != event.target_token]] = True
    a_tokens = torch.zeros(vocab, dtype=torch.bool)
    a_tokens[[a for a, _ in pairs]] = True
    target = torch.zeros(vocab, dtype=torch.bool)
    target[event.target_token] = True
    return {
        "other_b": other_b,
        "a_tokens": a_tokens,
        "background_in_context": context & ~other_b & ~a_tokens & ~target,
        "outside_context": ~(context | other_b | a_tokens | target),
    }


def query_values(logits: torch.Tensor, data: PairBatch, event: PairOccurrence) -> dict[str, float]:
    log_probs = logits.log_softmax(-1)
    probs = log_probs.exp()
    top = int(logits.argmax())
    b = event.target_token
    values = {
        "row": event.sequence_index,
        "b_probability": float(probs[b]),
        "b_top": float(top == b),
        "b_rank": float((logits > logits[b]).sum()),  # 0 means top-1
    }
    for name, mask in group_masks(data, event, len(logits)).items():
        values[f"{name}_mean_probability"] = float(probs[mask].mean())
        values[f"{name}_top"] = float(mask[top])
        values[f"{name}_count"] = int(mask.sum())
    others = log_probs[[x for _, x in data.pairs[event.sequence_index] if x != b]]
    values["b_over_best_other_b"] = float((log_probs[b] - others.max()).exp())
    return values


@torch.no_grad()
def measure(model: HookedTransformer, data: PairBatch, chunk: int) -> list[dict[str, float]]:
    rows = []
    events = data.last_occurrences()
    for start in range(0, len(data.lengths), chunk):
        part = [e for e in events if start <= e.sequence_index < start + chunk]
        logits = final_logits(model, data, part, start, start + chunk)
        rows += [query_values(logits[i], data, event) for i, event in enumerate(part)]
    return rows


def summarize(rows: list[dict[str, float]]) -> dict:
    columns = {key: torch.tensor([r[key] for r in rows], dtype=torch.float64) for key in rows[0]}
    sequence = columns["row"].long()

    def probability(name: str) -> dict:
        values = columns[name]
        return {"mean": float(values.mean()), "median": float(values.median()),
                "mean_interval": bootstrap_interval(values, sequence)}

    ratio = columns["b_over_best_other_b"]
    return {
        "queries": len(rows),
        "probability": {
            "B": probability("b_probability"),
            **{name: probability(f"{name}_mean_probability") for name in GROUPS},
        },
        "top_prediction_count": {
            "B": int(columns["b_top"].sum()),
            **{name: int(columns[f"{name}_top"].sum()) for name in GROUPS},
        },
        "mean_tokens_in_group": {name: float(columns[f"{name}_count"].mean()) for name in GROUPS},
        "b_rank_median": float(columns["b_rank"].median()),
        "b_over_best_other_b": {
            "median_ratio": float(ratio.median()),
            "share_above_1": float((ratio > 1).double().mean()),
            "share_above_10": float((ratio > 10).double().mean()),
            "share_above_100": float((ratio > 100).double().mean()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-seed", type=int, default=20261127)
    parser.add_argument("--eval-batch", type=int, default=512)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--output", default="work/induction/eval2048-token-groups")
    args = parser.parse_args()

    settings = Settings()
    torch.set_num_threads(settings.threads)
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)

    model = load_model()
    data = build_data(model, replace(settings, batch=args.eval_batch), args.eval_seed)
    special = {model.tokenizer.bos_token_id, *model.tokenizer.all_special_ids}
    broken = replace_earlier_triggers(data, model.cfg.d_vocab, special, args.eval_seed + 1)
    results = {
        "eval_seed": args.eval_seed,
        "eval_batch": args.eval_batch,
        "vocabulary": model.cfg.d_vocab,
        "baseline": summarize(measure(model, data, args.chunk)),
        "earlier_triggers_replaced": summarize(measure(model, broken, args.chunk)),
    }
    text = json.dumps(results, indent=2)
    (output / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
