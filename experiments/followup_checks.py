"""Two follow-up checks after the ablations, on the evaluation inputs.

1. What the early heads read (self vs previous token), and which Q part meets
   which K part in L1H5's attention-score gap between matching and other sources.
2. When B is not the top prediction, which token wins instead.
Run from the repository root: python experiments/followup_checks.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from typing import TYPE_CHECKING

import torch

from induction_pairs import Settings, build_data
from pair_config import ROOT
from pair_data import PairBatch
from pair_model import load_model, read_run
from pair_trace import check_sum, early_writes, source_edges, source_means

if TYPE_CHECKING:
    from transformer_lens import ActivationCache, HookedTransformer

LATE_HEAD = 5


def attention_profile(cache: ActivationCache, data: PairBatch) -> dict[str, list[float]]:
    """Layer 0: mean attention to the position itself and to the token before it."""
    pattern = cache["pattern", 0]  # [sequence, head, query, source]
    self_mass, previous_mass = [], []
    for row, length in enumerate(data.lengths):
        positions = torch.arange(1, length)
        self_mass.append(pattern[row, :, positions, positions].mean(-1))
        previous_mass.append(pattern[row, :, positions, positions - 1].mean(-1))
    final_a = torch.stack([
        pattern[e.sequence_index, :, e.trigger_position, e.trigger_position]
        for e in data.last_occurrences()
    ])
    return {
        "self": torch.stack(self_mass).mean(0).tolist(),
        "previous": torch.stack(previous_mass).mean(0).tolist(),
        "self_at_final_A": final_a.mean(0).tolist(),
    }


def score_gap_matrix(model: HookedTransformer, cache: ActivationCache, data: PairBatch) -> dict:
    """Split both Q and K of L1H5 into their input parts.

    Each cell is that (Q part, K part) pair's contribution to the mean score gap
    between matching sources and other pairs' sources. Cells add up to the full gap.
    """
    edges = source_edges(data)
    inputs = early_writes(model, cache)
    inputs["position_embedding"] = cache["pos_embed"].expand_as(cache["embed"])
    w_q, w_k = model.W_Q[1, LATE_HEAD], model.W_K[1, LATE_HEAD]
    n = len(edges.rows)

    q_parts = {name: v[edges.rows, edges.queries] @ w_q for name, v in inputs.items()}
    q_parts["query_bias"] = model.b_Q[1, LATE_HEAD].expand(n, -1)
    k_parts = {name: v[edges.rows, edges.sources] @ w_k for name, v in inputs.items()}
    k_parts["key_bias"] = model.b_K[1, LATE_HEAD].expand(n, -1)

    q_error = check_sum(sum(q_parts.values()), cache["q", 1][edges.rows, edges.queries, LATE_HEAD])
    k_error = check_sum(sum(k_parts.values()), cache["k", 1][edges.rows, edges.sources, LATE_HEAD])

    scale = model.blocks[1].attn.attn_scale
    cells = {
        f"Q:{q_name} x K:{k_name}": source_means((q * k).sum(-1) / scale, edges.matching)["difference"]
        for q_name, q in q_parts.items() for k_name, k in k_parts.items()
    }
    scores = cache["attn_scores", 1][edges.rows, LATE_HEAD, edges.queries, edges.sources]
    total_gap = source_means(scores, edges.matching)["difference"]
    q_rows = {name: sum(v for k, v in cells.items() if k.startswith(f"Q:{name} x")) for name in q_parts}
    return {
        "total_gap": total_gap,
        "sum_of_cells": sum(cells.values()),
        "q_reconstruction_error": q_error,
        "k_reconstruction_error": k_error,
        "by_q_part": q_rows,
        "top_cells": dict(sorted(cells.items(), key=lambda item: -abs(item[1]))[:10]),
    }


def competitors(model: HookedTransformer, cache: ActivationCache, data: PairBatch) -> dict:
    """Classify the winning token whenever B is not the top prediction."""
    events = data.last_occurrences()
    rows = torch.tensor([e.sequence_index for e in events])
    positions = torch.tensor([e.trigger_position for e in events])
    logits = cache["resid_post", 1][rows, positions] @ model.W_U + model.b_U
    predicted = logits.argmax(-1)
    targets = torch.tensor([e.target_token for e in events])
    ranks = (logits > logits.gather(1, targets[:, None])).sum(-1)

    kinds: Counter[str] = Counter()
    winners: Counter[int] = Counter()
    for i, event in enumerate(events):
        token = int(predicted[i])
        if token == event.target_token:
            continue
        pair_a = [a for a, _ in data.pairs[event.sequence_index]]
        pair_b = [b for _, b in data.pairs[event.sequence_index]]
        context = set(data.tokens[event.sequence_index, :event.trigger_position + 1].tolist())
        if token in pair_b:
            kinds["another pair's B"] += 1
        elif token in pair_a:
            kinds["an A token"] += 1
        elif token in context:
            kinds["background token from the context"] += 1
        else:
            kinds["token not in the context"] += 1
        winners[token] += 1

    return {
        "queries": len(events),
        "b_not_top": int((predicted != targets).sum()),
        "winner_kinds": dict(kinds),
        "median_rank_of_b": float(ranks.float().median()),  # 0 means top-1
        "b_in_top_5": float((ranks < 5).float().mean()),
        "most_common_winners": [
            {"token": model.tokenizer.decode([token]), "id": token, "count": count}
            for token, count in winners.most_common(15)
        ],
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-seed", type=int, default=20261127)
    parser.add_argument("--eval-batch", type=int, default=128)
    parser.add_argument("--output", default="work/induction/followup-01")
    args = parser.parse_args()

    settings = Settings()
    torch.set_num_threads(settings.threads)
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)

    model = load_model()
    data = build_data(model, replace(settings, batch=args.eval_batch), args.eval_seed)
    cache = read_run(model, data)
    results = {
        "eval_seed": args.eval_seed,
        "eval_batch": args.eval_batch,
        "layer0_attention": attention_profile(cache, data),
        "late_head_score_gap": score_gap_matrix(model, cache, data),
        "competitors": competitors(model, cache, data),
    }
    text = json.dumps(results, indent=2, ensure_ascii=False)
    (output / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
