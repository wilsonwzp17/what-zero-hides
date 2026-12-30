# How the comparisons work

## Training and data

The [original training loop](../train.py) fine-tunes all of Pythia-70M-deduped in FP32. Each input has 25 tokens. The target is the next token, including its leading space. The first stage has 64 updates and the reverse stage 128, with 16 questions per update and a fresh AdamW optimizer per stage. There is no replay.

The original training dates stay fixed. I kept the first occurrence of each unordered set of four distinct two-digit readings. The 2018–19 dates were ranked by the hash of `qu-v1|2027|` followed by the date. The first 64 went to the pilot.

| Experiment | Training orders | Evaluation date ranks |
|---|---|---|
| Original pairs | 101–124 | 65–192 |
| Training histories | 201–224 | 193–320 |
| Timing of the reset | 301–324 | 321–448 |
| First-number copying | 401–424 | 449–576 |

Each panel has 128 dates. The readings rotate through four assignments per date, one observed and three synthetic. This gives 512 tables and 2,048 questions in each direction. A guess based only on the city and unordered numbers averages 25% among four choices.

Two selected orders, 110 and 116, were repeated on the history and timing panels. Both are excluded from averages over the new orders.

## Training histories

A, C and D see identical prompts and the same total target mass per number. A predicts the requested city's reading. C takes the reading at the city's alphabetical rank in the table. A and C agree on 220 of 1,024 targets. D minimizes the mean negative log probability of the four readings, using the full vocabulary in the normalizer. B skips the first stage.

A and C each needed at least 20 of 24 runs with 90% unrestricted accuracy on their own initial task, and at least 20 on the reverse task. C failed the first requirement. D's initial check is weaker. Any displayed reading counts.

![Individual training orders align the comparison of A and C with the matching gain in A and the initial task check.](../figures/orders.png)

The rows are sorted by the gain from matching over fixed correction. The first four account for 58.2% of the summed gain. The last panel counts individual questions at the end of the first stage. [SVG](../figures/orders.svg) · [PDF](../figures/orders.pdf)

As a stress test I moved every intact city–reading pair to a different position. In a separate check I changed the four city names. A's joint score went from 93.33% to 93.77% after reordering and 95.23% after renaming. These paired checks reuse the same dates.

## Fixed correction and joint matching

The fixed correction adds an offset for each reading and one for each slot. Each model's fit uses the original panel, separate from its new evaluation dates. The objective is mean four-way cross-entropy plus 0.00005 times the sum of squared offsets. Each column is correct once, so uniform target mass gives the same offset gradient as the actual labels. Unseen numbers get zero offset.

For a permutation π, sum the four scores S(i, π(i)). Every permutation uses each row and column once. Row and column shifts add the same total to every assignment. If four independent winners are strictly correct after a fixed correction, the joint assignment must already be correct.

The question was whether the gain cleared five percentage points. A gain alone cannot identify the source of the mistakes.

The retrospective shuffle reassigns the three wrong scores in each calibrated row to the three wrong labels. There are 6⁴ arrangements per table. The [scoring code](scoring.py) also tests greedy matching, taking the row with the widest top-two gap and removing its winner at each step.

![Four histories at eight visits. One-to-one matching and fixed offsets give different whole-table scores on the same inputs.](../figures/decoders.png)

For each history I refit the offsets on the older dates at every visit. The marks show means over 24 new orders. Whiskers give the middle 50% of order scores, shifted left for fixed offsets and right for matching. [SVG](../figures/decoders.svg) · [PDF](../figures/decoders.pdf)

## Changing the output layer

The final projection is untied and has no bias. The swap crosses hidden vectors after final layer normalization with output matrices from updates 32, 96 and 128. Each native combination had to reproduce its original logits.

Across the 24 new A runs, 9 of 73,728 table decisions flipped under non-native combinations. The intervention was small. In 116A, swapping the projection from 32 to 96 changed the scores by 0.00093 RMS after removing row and column means. Exchanging hidden vectors instead moved them by 1.56.

Only the final dot products were recomputed in double precision. Four decisions flipped, three shared with the original nine. No native endpoint assignment changed. [Precision check](results/precision.csv) · [Near ties](results/near_ties.csv)

## Timing and copying

The timing test was set after seeing the selected cases and early history results. The new pairs branch from identical forward weights.

| Condition | During reverse training | Number rows at measurement |
|---|---|---|
| T | Ordinary updates | Current T |
| P | Ordinary updates | Original switch |
| N | Restore 90 number rows after every update | Original switch |
| Q | Same as N | Current T |

Only the numerical output rows are exchanged. Adam moments and gradient clipping remain active. The main timing difference is N minus P, averaged equally over updates 8, 16, 32, 64, 96, 112 and 128. N minus T averaged +3.31 points and ended at −0.28. Other layers can adapt after the first step. There was no matched intervention on unrelated rows.

![Repeated restoration led in 13 of 24 pairs, tied in three and trailed in eight. The mean difference was 3.32 points and the median 0.15.](../figures/timing_orders.png)

Each point on the right is one seven-visit average. The shaded region is the preselected ±5-point range. The 95% interval for the mean extends outside that range and crosses zero. [SVG](../figures/timing_orders.svg) · [PDF](../figures/timing_orders.pdf)

The copying test was planned after the first C failure and triggered after five misses. Each date uses four field orders so that every reading appears first once. L and E have identical prompts and equal target counts per date. Both needed to learn their own tasks and the reverse task in at least 20 pairs. Only seven pairs passed the reverse check.

All estimates retain every order. Paired t intervals use 23 degrees of freedom. The two main comparisons use 97.5% intervals. The separate timing and copying comparisons use 95%. These intervals describe variation over training orders on fixed inputs.

## Related work

[Palit et al.](https://arxiv.org/abs/2610.08718) study collapse and recovery of factual recall. Here the pairing is supplied in the prompt. [Batch Calibration](https://arxiv.org/abs/2309.17249), [GroupMatch](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1314de02ac3a56579e479737773931d6-Abstract-Conference.html) and [Anudeep and Poddar, Appendix K](https://arxiv.org/html/2611.30538v1#A11) give precedents for centering, assignment and offset invariance. [Han et al.](https://arxiv.org/abs/2610.09835) motivate the timing question. Their tasks and interventions differ from these.
