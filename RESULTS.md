# Results

- [Evaluation](#evaluation-512-new-sequences): 512 new sequences, 2048 queries, seed 20261127.
  Trace, interventions and controls.
- [Selection run](#selection-run-32-sequences): 32 sequences, 128 queries, seed 20261022.
  The heads were chosen here.

## Evaluation: 512 new sequences

The heads were fixed on the selection run: L0H3 (previous token), L1H5 (induction) and
L0H2, which the value trace found. None of these sequences was used to choose them.

### Does the model predict B?

| Occurrence of the pair | B is the top prediction | Mean probability of B |
|---|---:|---:|
| 1st (nothing earlier to copy) | 0/2048 | 0.0019% |
| 2nd | 143/2048 (7.0%) | 2.31% |
| 3rd | 278/2048 (13.6%) | 5.09% |
| 4th (the evaluated queries) | 380/2048 (18.6%) | 6.86% |

When B is not first, the winner is a token outside the context in 1,662 of 1,668
queries, most often punctuation or a common word.

### Controls

**Replaced A.** With a random token in place of A at every earlier occurrence, B is
never the top prediction, its mean probability is 0.0023%, and L1H5's attention to the
earlier B positions falls from 59.7% to 0.8%.

**Other tokens in the same run.** Mean probability per token:

| Token | Mean probability | Times it is the top prediction |
|---|---:|---:|
| B, the correct continuation | 6.86% | 380 |
| B of another pair | 0.0032% | 0 |
| A tokens | 0.0037% | 0 |
| Background token from the context | 0.0025% | 6 |
| Token outside the context | 0.0019% | 1,662 |

The mean of B is raised by the successful queries: its median probability is 0.22%.
In the median query B is still about 232 times as likely as the strongest of the other
three B tokens.

### Trace

| Contribution to L1H5's raw attention score | Matching sources | Other pair sources | Difference |
|---|---:|---:|---:|
| Cached score | 13.381 | 6.278 | 7.102 |
| L0H3 through K | 7.358 | 0.394 | 6.964 |
| Within L0H3: preceding-token read | 7.331 | 0.368 | 6.963 |

Splitting the query instead, 4.45 of the 7.102 difference comes from A's token embedding
and 3.16 from L0H2's write; all other parts together give -0.51.

| Mean contribution to B's logit | |
|---|---:|
| Full model | 5.804 |
| L1H5 | 7.269 |
| Everything else together | -1.465 |
| Within L1H5: matching sources | 7.230 |
| Within matching sources: token embedding | 4.351 |
| Within matching sources: L0H2 writes | 2.831 |

### Head ablation

| Heads set to zero | B is the top prediction | Mean P(B) | Loss | L1H5 attention to matching B |
|---|---:|---:|---:|---:|
| None | 380 (18.6%) | 6.86% | 6.38 | 59.7% |
| L0H3 | 0 | 0.0022% | 13.32 | 0.2% |
| L0H2 | 1 (0.05%) | 0.0099% | 11.95 | 10.0% |
| L1H5 | 0 | 0.0055% | 13.41 | 59.7% |
| All three | 0 | 0.0017% | 12.93 | 0.2% |
| The 13 other heads together | 466 (22.8%) | 7.78% | 5.85 | 71.2% |

### Path ablation

The early head stays active. Only its write into one input of L1H5 is set to zero.

| Path removed | B is the top prediction | Mean P(B) | Loss | L1H5 attention to matching B |
|---|---:|---:|---:|---:|
| L0H3 to Q | 391 (19.1%) | 6.92% | 6.29 | 60.4% |
| L0H3 to K | 0 | 0.0058% | 13.22 | 0.2% |
| L0H3 to V | 342 (16.7%) | 6.19% | 6.61 | 59.7% |
| L0H2 to Q | 6 (0.3%) | 0.065% | 11.98 | 9.8% |
| L0H2 to K | 380 (18.6%) | 6.58% | 6.36 | 60.0% |
| L0H2 to V | 50 (2.4%) | 0.69% | 8.79 | 59.7% |

The needed paths are the ones the trace found: L0H3 through the key, and L0H2 through
the query and the value. This is one model on synthetic inputs, and zeroing a head can
also move the model away from its usual activations.

### Files

- [Trace](results/evaluation-reference/trace/summary.md), with exact inputs and settings in the same folder.
- [Interventions](results/evaluation-reference/interventions/summary.md), every single head included.
- [Occurrences](results/evaluation-reference/occurrence/results.json).
- [Query split and winning tokens](results/evaluation-reference/followup/results.json).
- [Token groups](results/evaluation-reference/token-groups/results.json).

## Selection run: 32 sequences

Run on 2026-10-23, on the same 32 sequences and seed as the earlier traced run.
The inputs, key trace, predictions and existing output contributions match the saved results.
One model forward pass supplies both head selection and the analysis. No training
or activation interventions.

### Does the model predict B?

B is the top prediction over the full vocabulary in **27/128 queries (21.09%)**.
The mean probability of B is **9.12%**. Per-query target IDs, predicted IDs and
B probabilities are saved in results.json.

This is partial success. A positive contribution to B's logit does not guarantee
that B wins against the full vocabulary.

For reference, the same check at every occurrence of each pair, on the same inputs
([results/occurrence-baseline-reference](results/occurrence-baseline-reference/results.json)):

| Occurrence of the pair | B is the top prediction | Mean probability of B |
|---|---:|---:|
| 1st (nothing earlier to copy) | 0/128 | 0.0005% |
| 2nd | 14/128 (10.9%) | 4.52% |
| 3rd | 25/128 (19.5%) | 7.71% |
| 4th (the traced queries) | 27/128 (21.1%) | 9.12% |

A uniform guess over the 50,277-token vocabulary gives each token about 0.002%.

### Attention and keys

Selected heads: L0H3 and L1H5. Matching-source attention is 60.27%.
The top attention source matches in 71/128 queries (55.47%).

| Raw attention-score contribution | Matching sources | Other pair sources | Difference |
|---|---:|---:|---:|
| Cached score | 13.4412 | 6.0746 | 7.3665 |
| L0H3 contribution through K | 7.3815 | 0.1953 | 7.1862 |
| Within L0H3: preceding-token read | 7.3579 | 0.1695 | 7.1884 |

These key statistics describe existing sources in the same input. The final row
is contained in the L0H3 row.

### Direct contributions to B

Each write is projected onto B's output direction to measure its raw-logit contribution.

| Component | Mean contribution to B's logit |
|---|---:|
| Full model B logit | 5.9779 |
| L1H5 | 7.5742 |
| Everything else together | -1.5963 |
| Within L1H5: matching sources | 7.5288 |
| Within L1H5: all other sources | 0.0454 |
| Within matching sources: token embedding | 4.5476 |
| Within matching sources: L0H2 writes | 3.0524 |

The selected head contributes 126.7% of the mean total logit; everything else
contributes -26.7%. These are signed ratios of means, not probability shares.
Ratios can exceed 100% because other components reduce the total. They are
undefined when the mean total is zero. No positive-support denominator is used.

The source and value rows are nested parts, not extra terms to add to the full head.

### Following L0H2 back to the input

L0H2 has the largest mean early-head contribution through the late value path.
Its contribution of 3.0524 splits as follows:

| Original read by L0H2 at an earlier B position | Contribution to B's logit through L1H5 |
|---|---:|
| B at that same position | 3.0422 |
| A immediately before it | 0.0068 |
| All other positions | 0.0034 |
| Early value bias | 0.0000 |

Each entry includes both heads' observed attention weights and their value/output
maps. In this run, L0H2 mainly carries information from B itself into the late
head's value path. L0H3 carries information from the preceding A into its key path.
The per-query records also show the contribution from each original input position.
The new split reconstructs the existing L0H2 contribution with a maximum error
of 0.00000143.

### Verification and files

The largest reconstruction error is 0.00000572. Eight tests passed, including
nonzero biases, prediction checks against a normal
forward pass, and unchanged cache/weights, and known reads with separate value bias.

- [Readable tables](results/value-path-reference/summary.md).
- [Predictions and contributions](results/value-path-reference/results.json).
- [Exact inputs](results/value-path-reference/inputs.json).
- [Settings and revisions](results/value-path-reference/protocol.json).

These are additive contributions in the actual run, not ablation effects. The ablations are in the evaluation above.
Older result folders record earlier metrics and are not the current output analysis.
