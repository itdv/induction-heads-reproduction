"""Input controls and head ablations for the traced circuit.

Heads are chosen on the chapter 7 inputs (discovery seed) and then evaluated on
new inputs from another seed, so selection and evaluation use different data.
Run from the repository root: python experiments/head_interventions.py
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import replace
import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import torch

from induction_pairs import Settings, build_data
from pair_config import MODEL, REVISION, ROOT
from pair_data import PairBatch, PairOccurrence
from pair_measurements import measure_attention, select_heads
from pair_model import load_model, read_run
from pair_trace import trace_run

if TYPE_CHECKING:
    from transformer_lens import HookedTransformer

Head = tuple[int, int]  # (layer, head)
Hook = tuple[str, Callable]


class QueryScores(TypedDict):
    queries: int
    top1_rate: float
    top1_interval: list[float]
    mean_probability: float
    mean_loss: float
    loss_interval: list[float]
    beats_other_pairs_rate: float  # B's logit is above every other pair's B
    mean_other_pair_probability: float  # mean P of one other pair's B
    late_head_matching_attention: float


# ---------- scoring ----------

def bootstrap_interval(values: torch.Tensor, rows: torch.Tensor, samples: int = 2000) -> list[float]:
    """95% interval for the mean, resampling whole sequences (queries in one sequence are dependent)."""
    sequences = int(rows.max()) + 1
    sums = torch.zeros(sequences).index_add_(0, rows, values.float())
    counts = torch.zeros(sequences).index_add_(0, rows, torch.ones_like(values, dtype=torch.float))
    per_sequence = sums / counts
    generator = torch.Generator().manual_seed(0)
    picks = torch.randint(sequences, (samples, sequences), generator=generator)
    means = per_sequence[picks].mean(1)
    return [float(means.quantile(0.025)), float(means.quantile(0.975))]


def chunk_values(
    model: HookedTransformer, data: PairBatch, events: list[PairOccurrence],
    start: int, stop: int, late_head: int, hooks: list[Hook],
) -> dict[str, torch.Tensor]:
    """Per-query values for the queries of sequences start..stop-1, from one forward pass."""
    captured: dict[str, torch.Tensor] = {}
    last = model.cfg.n_layers - 1

    def keep(name: str) -> Hook:
        def hook(value: torch.Tensor, hook) -> None:
            captured[name] = value
        return hook

    model.run_with_hooks(
        data.tokens[start:stop], return_type=None,
        fwd_hooks=[*hooks,
                   (f"blocks.{last}.hook_resid_post", keep("resid")),
                   (f"blocks.{last}.attn.hook_pattern", keep("pattern"))],
    )
    rows = torch.tensor([e.sequence_index for e in events])
    local = rows - start
    positions = torch.tensor([e.trigger_position for e in events])
    targets = torch.tensor([e.target_token for e in events])
    others = torch.tensor([
        [b for _, b in data.pairs[e.sequence_index] if b != e.target_token] for e in events
    ])

    logits = captured["resid"][local, positions] @ model.W_U + model.b_U
    log_probs = logits.log_softmax(-1)
    pattern = captured["pattern"]
    attention = torch.stack([
        pattern[e.sequence_index - start, late_head, e.trigger_position, list(e.source_positions)].sum()
        for e in events
    ]) if all(e.source_positions for e in events) else torch.zeros(len(events))
    return {
        "rows": rows,
        "correct": (logits.argmax(-1) == targets).float(),
        "target_log_prob": log_probs.gather(1, targets[:, None]).squeeze(1),
        "beats": (logits.gather(1, targets[:, None]) > logits.gather(1, others)).all(1).float(),
        "other_probability": log_probs.gather(1, others).exp().mean(1),
        "attention": attention,
    }


@torch.no_grad()
def score_run(
    model: HookedTransformer, data: PairBatch, events: list[PairOccurrence],
    late_head: int, hooks: list[Hook] = (), chunk: int | None = None,
) -> QueryScores:
    """Run the model (with optional intervention hooks) and score B at each query.

    With chunk, sequences go through the model chunk by chunk to bound memory.
    """
    size = chunk or data.tokens.shape[0]
    parts = []
    for start in range(0, data.tokens.shape[0], size):
        stop = start + size
        chunk_events = [e for e in events if start <= e.sequence_index < stop]
        if chunk_events:
            parts.append(chunk_values(model, data, chunk_events, start, stop, late_head, list(hooks)))
    v = {key: torch.cat([p[key] for p in parts]) for key in parts[0]}
    loss = -v["target_log_prob"]

    return {
        "queries": len(v["rows"]),
        "top1_rate": float(v["correct"].mean()),
        "top1_interval": bootstrap_interval(v["correct"], v["rows"]),
        "mean_probability": float(v["target_log_prob"].exp().mean()),
        "mean_loss": float(loss.mean()),
        "loss_interval": bootstrap_interval(loss, v["rows"]),
        "beats_other_pairs_rate": float(v["beats"].mean()),
        "mean_other_pair_probability": float(v["other_probability"].mean()),
        "late_head_matching_attention": float(v["attention"].mean()),
    }


# ---------- interventions ----------

def head_output_means(model: HookedTransformer, data: PairBatch) -> list[torch.Tensor]:
    """Mean of each head's z over all real positions; one [head, d_head] tensor per layer."""
    cache = read_run(model, data)
    mask = torch.zeros(data.tokens.shape, dtype=torch.bool)
    for row, length in enumerate(data.lengths):
        mask[row, :length] = True
    return [cache["z", layer][mask].mean(0) for layer in range(model.cfg.n_layers)]


def ablation_hooks(heads: list[Head], means: list[torch.Tensor] | None) -> list[Hook]:
    """Replace each head's z by its mean (mean ablation) or by zero (means=None)."""
    hooks: list[Hook] = []
    for layer in sorted({layer for layer, _ in heads}):
        layer_heads = [head for l, head in heads if l == layer]

        def hook(z: torch.Tensor, hook, layer=layer, layer_heads=layer_heads) -> torch.Tensor:
            for head in layer_heads:
                z[:, :, head] = 0.0 if means is None else means[layer][head]
            return z
        hooks.append((f"blocks.{layer}.attn.hook_z", hook))
    return hooks


def path_ablation_hooks(source: Head, late_head: int, input_name: str,
                        means: list[torch.Tensor] | None, model: HookedTransformer) -> list[Hook]:
    """Remove one early head only from the q, k or v input of the late head.

    Its write there becomes its mean write, or zero when means is None. Everything
    else still sees the early head's real output. Needs split q/k/v inputs.
    """
    layer, head = source
    captured: dict[str, torch.Tensor] = {}
    mean_write = 0.0 if means is None else means[layer][head] @ model.W_O[layer, head]

    def keep_write(z: torch.Tensor, hook) -> None:
        captured["write"] = z[:, :, head] @ model.W_O[layer, head]

    def remove_write(x: torch.Tensor, hook) -> torch.Tensor:
        x[:, :, late_head] += mean_write - captured["write"]
        return x

    return [(f"blocks.{layer}.attn.hook_z", keep_write),
            (f"blocks.{layer + 1}.hook_{input_name}_input", remove_write)]


def replace_earlier_triggers(data: PairBatch, vocab: int, excluded: set[int], seed: int) -> PairBatch:
    """Control: put a random token in place of A at every earlier occurrence.

    B and all positions stay the same, so B still repeats in the context, but the
    final A has never been followed by B before.
    """
    rng = random.Random(seed)
    tokens = data.tokens.clone()
    for event in data.occurrences:
        if event.occurrence_index == data.repeats - 1:
            continue
        pair_tokens = {token for pair in data.pairs[event.sequence_index] for token in pair}
        while (token := rng.randrange(vocab)) in excluded | pair_tokens:
            pass
        tokens[event.sequence_index, event.trigger_position] = token
    return replace(data, tokens=tokens)


# ---------- experiment ----------

def head_name(head: Head) -> str:
    return f"L{head[0]}H{head[1]}"


def choose_heads(model: HookedTransformer, data: PairBatch) -> dict[str, int]:
    """Same selection rules as chapter 7, on the discovery inputs only."""
    cache = read_run(model, data)
    attention = measure_attention([cache["pattern", l] for l in range(model.cfg.n_layers)], data)
    selected = select_heads(attention)
    trace = trace_run(model, cache, data, selected["early_head"], selected["late_head"])
    return {
        "previous_token_head": selected["early_head"],
        "value_head": trace["output"]["early_value_path"]["early_head"],
        "induction_head": selected["late_head"],
    }


def check_logits_path(model: HookedTransformer, data: PairBatch) -> float:
    """The scorer reads logits from the last residual stream; confirm it matches a normal forward."""
    tokens = data.tokens[:2]
    full = model(tokens)
    captured = {}
    model.run_with_hooks(tokens, return_type=None, fwd_hooks=[(
        f"blocks.{model.cfg.n_layers - 1}.hook_resid_post",
        lambda value, hook: captured.setdefault("resid", value),
    )])
    return float((captured["resid"] @ model.W_U + model.b_U - full).abs().max())


@torch.no_grad()
def run(model: HookedTransformer, settings: Settings, eval_seed: int, eval_batch: int,
        chunk: int | None = None, zero_only: bool = False) -> dict:
    """zero_only skips mean ablation and the full-cache evaluation attention, to save memory."""
    logit_error = check_logits_path(model, build_data(model, settings, settings.seed))
    if logit_error > 1e-3:
        raise RuntimeError(f"Logit path mismatch: {logit_error}")

    discovery = build_data(model, settings, settings.seed)
    chosen = choose_heads(model, discovery)
    late = chosen["induction_head"]
    circuit = [(0, chosen["previous_token_head"]), (0, chosen["value_head"]), (1, late)]

    evaluation = build_data(model, replace(settings, batch=eval_batch), eval_seed)
    queries = evaluation.last_occurrences()

    def score(data: PairBatch = evaluation, events=queries, hooks=()) -> QueryScores:
        return score_run(model, data, events, late, list(hooks), chunk)

    results: dict = {
        "logit_path_error": logit_error,
        "chosen_on_discovery": {k: head_name((0 if k != "induction_head" else 1, v)) for k, v in chosen.items()},
        "discovery_baseline": score_run(model, discovery, discovery.last_occurrences(), late),
        "baseline": score(),
    }
    if not zero_only:
        eval_cache = read_run(model, evaluation)
        eval_attention = measure_attention([eval_cache["pattern", l] for l in range(2)], evaluation)
        del eval_cache
        results["chosen_on_evaluation"] = {
            "previous_token_head": f"L0H{select_heads(eval_attention)['early_head']}",
            "induction_head": f"L1H{select_heads(eval_attention)['late_head']}",
        }
        results["evaluation_attention"] = eval_attention

    results["by_occurrence"] = {}
    for occurrence in range(evaluation.repeats):
        events = [e for e in evaluation.occurrences if e.occurrence_index == occurrence]
        results["by_occurrence"][occurrence + 1] = score(events=events)

    excluded = {model.tokenizer.bos_token_id, *model.tokenizer.all_special_ids}
    broken = replace_earlier_triggers(evaluation, model.cfg.d_vocab, excluded, eval_seed + 1)
    results["earlier_triggers_replaced"] = score(data=broken)

    means = None if zero_only else head_output_means(model, evaluation)
    methods = [("zero", None)] if zero_only else [("mean", means), ("zero", None)]
    all_heads = [(l, h) for l in range(model.cfg.n_layers) for h in range(model.cfg.n_heads)]
    others = [head for head in all_heads if head not in circuit]
    groups: dict[str, list[Head]] = {head_name(h): [h] for h in all_heads}
    groups.update({
        f"{head_name(a)}+{head_name(b)}": [a, b]
        for i, a in enumerate(circuit) for b in circuit[i + 1:]
    })
    groups["all three circuit heads"] = circuit
    groups["all other heads together"] = others

    for method, method_means in methods:
        results[f"{method}_ablation"] = {
            name: score(hooks=ablation_hooks(heads, method_means)) for name, heads in groups.items()
        }
    model.set_use_split_qkv_input(True)
    for method, method_means in reversed(methods):
        results[f"path_{method}_ablation"] = {
            f"{head_name(source)} -> {input_name.upper()} of L1H{late}":
                score(hooks=path_ablation_hooks(source, late, input_name, method_means, model))
            for source in circuit[:2] for input_name in ("q", "k", "v")
        }
    model.set_use_split_qkv_input(False)
    results["circuit"] = [head_name(h) for h in circuit]
    return results


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def row(name: str, s: QueryScores) -> str:
    low, high = s["top1_interval"]
    loss_low, loss_high = s["loss_interval"]
    return (f"| {name} | {percent(s['top1_rate'])} [{percent(low)}, {percent(high)}] "
            f"| {percent(s['mean_probability'])} | {s['mean_loss']:.2f} [{loss_low:.2f}, {loss_high:.2f}] "
            f"| {percent(s['beats_other_pairs_rate'])} | {100 * s['mean_other_pair_probability']:.4f}% "
            f"| {percent(s['late_head_matching_attention'])} |")


def write_summary(path: Path, results: dict, eval_seed: int) -> None:
    header = [
        "| Condition | Top-1 [95% CI] | Mean P(B) | Loss [95% CI] | B beats other pairs' B | Mean P(other B) | Late-head attention to matching sources |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    base = results["baseline"]
    lines = [
        "# Input controls and head ablations",
        "",
        f"Heads chosen on discovery inputs: {results['chosen_on_discovery']}.",
        f"Same rules on evaluation inputs: {results.get('chosen_on_evaluation', 'not run')}.",
        f"Evaluation: seed {eval_seed}, {base['queries']} final-occurrence queries.",
        "CIs resample whole sequences. 'B beats other pairs' B' has chance level 25% among four B tokens.",
        "",
        "## Controls",
        "",
        *header,
        row("Discovery inputs (chapter 7), no intervention", results["discovery_baseline"]),
        row("Evaluation, no intervention", base),
        *[row(f"Evaluation, occurrence {k}", v) for k, v in results["by_occurrence"].items()],
        row("Earlier A replaced, B kept", results["earlier_triggers_replaced"]),
    ]
    for method in [m for m in ("mean", "zero") if f"{m}_ablation" in results]:
        lines += ["", f"## {method.capitalize()} ablation (evaluation inputs)", "", *header]
        lines += [row(name, s) for name, s in results[f"{method}_ablation"].items()]
    for method in [m for m in ("zero", "mean") if f"path_{m}_ablation" in results]:
        lines += ["", f"## Path {method} ablation: one early head removed from one input of the late head",
                  "", *header]
        lines += [row(name, s) for name, s in results[f"path_{method}_ablation"].items()]
    lines += ["", f"Logit path check error: {results['logit_path_error']:.2e}."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-seed", type=int, default=20261127)
    parser.add_argument("--eval-batch", type=int, default=128)
    parser.add_argument("--output", default="work/induction/interventions-01")
    parser.add_argument("--chunk", type=int, default=None, help="sequences per forward pass")
    parser.add_argument("--zero-only", action="store_true", help="skip mean ablation")
    args = parser.parse_args()

    settings = Settings()
    torch.set_num_threads(settings.threads)
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)

    model = load_model()
    results = run(model, settings, args.eval_seed, args.eval_batch, args.chunk, args.zero_only)
    protocol = {"model": MODEL, "model_revision": REVISION, "discovery_seed": settings.seed,
                "eval_seed": args.eval_seed, "eval_batch": args.eval_batch, "training": False}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_summary(output / "summary.md", results, args.eval_seed)
    print((output / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
