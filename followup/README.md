# Can the model still match the four readings?

At the end of reverse training, 116A missed all 2,048 forward questions when it could answer with any token. Its scores still put the correct assignment first on **500 of 512 tables**. Just 32 updates earlier, the count was **53**.

![The forward matching result fell from 494 to 53 tables and returned to 500. The reverse task stayed strong.](../figures/readout.png)

On the right, each row holds the hidden vectors fixed. The three columns use output layers from different checkpoints. The outlined cells are the original models. Swapping these layers changed some individual answers but left every table's pass or fail status unchanged in 116A. [SVG](../figures/readout.svg) · [PDF](../figures/readout.pdf)

I picked 116A from the [original study](../STUDY.md) because of the dip. Would it happen on new dates? And how often would it happen in new runs?

I counted tables where the model got all four reverse questions right at every checkpoint from 32 onward. Among those tables, how often did the correct forward assignment win at 32, lose outright at 96 and win again at 128?

| Training history | Tables with consistently correct reverse answers | Forward win, loss and return |
|---|---:|---:|
| Selected run 116A, new dates | 468 | 401 |
| 24 new orders combined | 8,757 | 107 |

Just two new orders, 206A and 218A, accounted for all 107 cases. Nine never missed a single table under matching at any checkpoint. [Counts by run](results/endpoint.csv) · [Offline viewer](https://github.com/wilsonwzp17/what-zero-hides/raw/refs/heads/main/followup/explore.zip)

Across the 24 new orders, swapping the output layer changed only 9 of 73,728 table decisions. Repeating just the final multiplication in double precision gave four changes. The [swapped weights](METHODS.md#changing-the-output-layer) moved very little in the directions that affect matching.

## Did the controls learn?

In each of 24 new blocks, all four models saw the same 128 reverse batches in the same order. Only the first stage differed.

| Model | What it practiced first | Initial check passed | Reverse check passed |
|---|---|---:|---:|
| A | Find the requested city's reading | 24/24 | 23/24 |
| B | No first stage | — | 23/24 |
| C | Use the city to select a fixed slot | 4/24 | 21/24 |
| D | Give equal target weight to all four numbers | 24/24 | 22/24 |

A check required 90% unrestricted accuracy. For D, any displayed number counted at the switch. With C, Chicago always asked for the first reading, Denver the second and so on in alphabetical order. A and C had identical prompts and the same total frequency of each target number.

The [original comparison](../STUDY.md) repeated on new orders and dates. At the end, 22 of 24 A runs got every unrestricted forward question wrong. Allowing only the four readings, A averaged **81.08%** per question over the last three checkpoints against **26.88%** for B. The gap was 54.20 percentage points, close to the original 51.3. [Checkpoint counts](results/main.csv)

A and C each needed 20 successful runs at both stages. C missed the initial cutoff. That triggered a separate comparison on 24 more pairs. Both models saw the same reordered prompts. L learned the lookup. E copied the first number. Each reading appeared first exactly once per date.

![Each column is one order. C passed its first task in four orders. L and E passed their first tasks in all pairs, but both passed reverse in just seven.](../figures/acquisition.png)

For L and E the requirement was 20 pairs with both models passing at each stage. All 24 pairs passed initially. Only seven passed after reversal. The comparisons measure the effect of the whole training recipe. They cannot isolate retention. [SVG](../figures/acquisition.svg) · [PDF](../figures/acquisition.pdf)

## What did the scoring rule contribute?

At the last checkpoint I compared how often all four forward questions on a table were right. Fixed offsets for each number and slot were estimated on an earlier set of dates. Centering subtracts each reading's average score over the four queries on the current table. Joint matching chooses the highest total among the 24 ways of using each number once. A tied optimum fails.

| Whole tables correct | A | B | C | D |
|---|---:|---:|---:|---:|
| Four independent choices | 55.90% | 0.07% | 5.64% | 0.03% |
| Fixed offsets | 82.60% | 0.29% | 12.91% | 0.33% |
| Centering | 88.50% | 2.12% | 20.19% | 3.19% |
| Greedy matching | 92.41% | 8.97% | 32.81% | 11.09% |
| Best assignment | **93.33%** | 9.60% | 35.36% | 12.47% |

An offset shared by every query for one reading adds the same amount to every assignment. So if all four independent choices are strictly correct after calibration, matching must succeed too.

As a check, I kept each correct score fixed after calibration and shuffled the three wrong scores within each row. This preserves whether each individual choice was correct. Over all 1,296 rearrangements per table in A, matching still scored **92.81%**, just 0.52 points below the observed result.

![Matching gains before and after shuffling lie near equality. The observed minus shuffled difference averages 0.52 percentage points.](../figures/shuffling.png)

Each point is one order. The shuffle uses the labels, so it can test an explanation but cannot predict an unseen answer. [SVG](../figures/shuffling.svg) · [PDF](../figures/shuffling.pdf)

## What if the weights change during training?

I tried two ways of restoring the output rows for numbers 10 through 99 to their values at the task switch. P uses the ordinary model and restores the rows only when scoring. N restores them after every optimizer step.

![Two training histories give four scoring conditions. P and N use the same 90 numerical output rows when scored.](../figures/intervention.png)

The highlighted column holds only the number rows equal. The rest of the model can change. These are different dates from the first experiment, so ordinary training gives 51 tables here at update 96, versus 53 above. [SVG](../figures/intervention.svg) · [PDF](../figures/intervention.pdf)

![At update 96 in order 116, restoring every step recovered 495 tables versus 55 for a one-time reset. Across 24 new orders the curves were much closer.](../figures/timing.png)

In timing order 116 the difference at update 96 was 440 tables. By update 128, repeated restoration trailed by four. Across 24 new orders, its average advantage was **3.32 points** with a 95% interval from **−3.59 to +10.23**. The experiment leaves the average benefit unresolved. [SVG](../figures/timing.svg) · [PDF](../figures/timing.pdf)

## How much did the results vary?

![Paired differences for training history, matching, restoration timing and copying. The timing interval spans zero.](../figures/contrasts.png)

Each dot represents one order. Diamonds and lines show means and paired t intervals. The first two comparisons use 97.5% intervals to account for two planned tests. Timing and copying were separate follow-ups, each with a 95% interval. The timing comparison weights seven visits equally. The last row counts questions because a model copying the first number can legitimately repeat it. [SVG](../figures/contrasts.svg) · [PDF](../figures/contrasts.pdf)

The A versus C gap cleared the ten-point threshold. Matching gained 10.73 points over fixed offsets in A, but its interval extends below five points, the pre-set minimum. The 45.82-point lookup advantage over copying cleared ten points. Both learning checks above matter when interpreting those gaps. See [individual orders](METHODS.md#training-histories) and [timing differences](METHODS.md#timing-and-copying).

[Methods and limits](METHODS.md) · [Reproduce the study](REPRODUCING.md) · [Counts by run](results/endpoint.csv) · [Paired estimates](results/summary.json) · [All figures](../figures/README.md)
