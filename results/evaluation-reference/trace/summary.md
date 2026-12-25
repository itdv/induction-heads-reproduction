# Information flow in the actual run

Selected heads: L0H3 and L1H5.
Queries: 2048.
Correct top-1 predictions: 380/2048.
Mean probability of B: 0.0686.
Matching-source attention: 0.5967.
Top source match rate: 0.5547.

## Key contributions to raw attention scores

Matching and other sources are earlier pair-B positions in the same inputs.
Values are means over query-source edges, before softmax.

| Key component | Matching sources | Other pair sources | Difference |
|---|---:|---:|---:|
| Total cached score | 13.3806 | 6.2784 | 7.1022 |
| token_embedding | -0.0691 | -0.1004 | 0.0313 |
| early_output_bias | -0.5246 | -0.5247 | 0.0002 |
| L0H0 | 0.0113 | 0.0163 | -0.0049 |
| L0H1 | 0.1701 | 0.1721 | -0.0020 |
| L0H2 | -0.0344 | -0.0537 | 0.0193 |
| L0H3 | 7.3583 | 0.3942 | 6.9641 |
| L0H4 | 0.0533 | 0.0344 | 0.0188 |
| L0H5 | 0.2026 | 0.0656 | 0.1370 |
| L0H6 | 0.2162 | 0.2264 | -0.0102 |
| L0H7 | 0.2459 | 0.3155 | -0.0696 |
| position_embedding | -1.3726 | -1.3893 | 0.0167 |
| key_bias | 7.1235 | 7.1219 | 0.0015 |
| Preceding-token read within selected early head | 7.3310 | 0.3683 | 6.9627 |

The preceding-token row is part of the early-head row; do not add it again.

## Output contributions

All contributions below are to B's raw logit. No other-token baseline is used.
The prediction check above uses the full vocabulary; logit contributions are not probabilities.

| Component | Mean contribution to B's logit | Percent of mean total |
|---|---:|---:|
| Full model | 5.8040 | 100% |
| Selected head | 7.2688 | 125.2% |
| Everything else | -1.4648 | -25.2% |

Percentages are signed ratios of means, not probabilities or positive-support shares.
They can be negative or exceed 100%; they are undefined when the mean total is zero.

From matching sources: 7.2298.
From all other sources: 0.0390.

| Value component within matching sources | Contribution to B's logit |
|---|---:|
| token_embedding | 4.3514 |
| early_output_bias | -0.0510 |
| L0H0 | 0.0028 |
| L0H1 | 0.0359 |
| L0H2 | 2.8312 |
| L0H3 | -0.0388 |
| L0H4 | 0.0862 |
| L0H5 | -0.0353 |
| L0H6 | 0.0510 |
| L0H7 | -0.0036 |
| value_bias | 0.0000 |

## Input reads through L0H2 and the late head

The early head is selected by its mean value-path contribution above.
Each input read is weighted by both heads' actual attention weights.

| Early read | Contribution to B's logit |
|---|---:|
| source_itself | 2.8217 |
| token_before_source | 0.0060 |
| other_tokens | 0.0036 |
| early_value_bias | 0.0000 |

source_itself means the earlier continuation position; token_before_source means its trigger.
These rows split the selected early-head value contribution; do not add them to it again.

Largest reconstruction error: 0.00000858.
No activations were changed. Contributions are not intervention effects.
