# Did the model forget the lookup?

## Why compare two training histories?

The first experiment tested replay. Adding two old examples to each batch of 16 new ones kept original-task accuracy at 85.6%, 94.0% and 98.0% across three runs. The target was 90% in every run, so the result was mixed.

Without replay, all three runs scored zero. Yet in two of them the correct reading outranked the other three about 95% of the time. Both tasks involve reading a table. Could the second task teach that ranking by itself?

## The original 24 pairs

Each of 24 pairs used the same pretrained Pythia-70M-deduped weights and a different example order.

- **A** learned city to temperature for 64 updates, then temperature to city for 128.
- **B** saw just the 128 reverse batches, identical to A's. Neither arm used replay.

Training used 16 examples per update, full FP32 fine-tuning and a fresh AdamW optimizer per stage. The loss was next-token cross-entropy on a single answer token. [Training code](train.py)

Evaluation used 128 new dates. Each table gave four questions under four cyclic assignments of the readings, or 2,048 questions per task. Uniform guessing among four scores 25%.

## Two planned comparisons

At update 128, a run had to score **above 85%** among the four readings and **at least 90%** on the reverse task with unrestricted answers.

| Runs out of 24 | A | B |
|---|---:|---:|
| Learned the reverse task | 21 | 22 |
| Met both criteria | 13 | 0 |
| Met both and scored zero on unrestricted original questions | 12 | 0 |
| Met both at updates 96, 112 and 128 | 11 | 0 |

The two-sided 95% exact binomial intervals for meeting both criteria are 32.8–74.4% and 0–14.2%. Rare successes in B remain possible.

The second comparison averaged four-choice accuracy over those last three checkpoints. A averaged 77.4% and B averaged 26.1%. The paired gap was **51.3 points** (95% t interval 41.4–61.1). All 24 pairs counted, including runs that failed to learn a task.

![Forward accuracy fell and partially recovered when the model learned the forward lookup first. Reverse training alone stayed close to 25%.](figures/trajectory.png)

Thin lines track individual orders. In the left panel the square markers show the reverse-only mean near the 25% chance line. On the right, each line connects the two members of a pair, averaged over the three shaded visits. [SVG](figures/trajectory.svg) · [PDF](figures/trajectory.pdf)

## What changes when more answers compete?

This comparison came after the planned analysis. The same predictions give very different scores at update 128.

| Original task | Any token | 90 numbers | Four shown |
|---|---:|---:|---:|
| A average | 0.50% | 38.46% | 77.90% |
| B average | 0.00% | 0.35% | 25.81% |
| 104A | 0% | 10.94% | 93.31% |
| 113A | 0% | 87.01% | 98.93% |

Of the 12 runs that met both criteria despite zero unrestricted accuracy, only 113A still exceeded 85% with 90 choices. Among these 12 runs, 104A and 113A gave the lowest and highest 90-number accuracy. The [answer-set figure](README.md#what-won-instead) shows how much the four supplied candidates change the result.

## Limits

The intervals describe variation across example orders for one model, prompt format and training sample. The first stage also gave A extra updates and practice producing numbers. The scores can’t distinguish retention from faster relearning or transfer from general table practice.

The scores in [data](data/) cover these original pairs. An earlier test script opened the pilot validation file before its plan was locked, without scoring a model. The paired experiment used previously unscored dates selected by a rule fixed in advance.

The [later experiments](followup/README.md) added practice controls, tested what joint scoring contributes and changed the output weights during training. Those results use separate evaluation dates.

## Implementation

I directed the research, determined the experimental questions and evaluated the findings. I used AI tools for literature exploration, brainstorming, implementation, experiment execution and verification throughout the project.
