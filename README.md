# What zero accuracy hides after fine-tuning

[Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m-deduped) learned to look up a city's temperature in a table. Then it learned the reverse task, naming the city given a temperature. By the end, it got **every original question wrong in 22 of 24 runs**.

[Download the offline viewer](https://github.com/wilsonwzp17/what-zero-hides/raw/refs/heads/main/followup/explore.zip) · [Original experiment](STUDY.md) · [Follow-ups](followup/README.md) · [13 figures](figures/README.md) · [Reproduce](REPRODUCING.md)

## What won instead?

Here's the first question from run 104A.

```text
Highs: Seattle= 64, Denver= 47, Chicago= 58, Miami= 85
City: Seattle
Value:
```

The answer is `64`. The model said `Seattle`. Keep the scores fixed and change which answers are allowed.

| Allowed answers | Winner | Logit |
|---|---|---:|
| Any token | Seattle | 1389.60 |
| Any two-digit number | 18 | 1349.59 |
| Only the four readings shown | **64** | 1346.96 |

In this run, 18 was the top number on 1,798 of 2,048 questions. It never appeared in the evaluation tables. With only the four displayed readings allowed, 104A scored **93.31%**.

![Both highlighted runs scored zero without restrictions. With 90 numbers allowed, 104A scored 10.94% and 113A scored 87.01%.](figures/restrictions.png)

The two runs span the 90-number scores among the 12 zero-accuracy runs that passed [both performance checks](STUDY.md#two-planned-comparisons). The last column averages all 24 runs. [SVG](figures/restrictions.svg) · [PDF](figures/restrictions.pdf)

## Did the first task matter?

Each run had a matched control that skipped forward training. Both saw the same reverse examples in the same order. Across the last three checkpoints, four-choice accuracy averaged **77.4% with forward training and 26.1% without it**. That [51.3-point gap](STUDY.md) leaves open whether the model retained the original skill or learned it again more easily.

## What if we ask about all four cities?

On a different table, every row ranked `84` first among the four readings. Only Miami had that temperature. If each reading must be used exactly once, we can score all 24 assignments and pick the one with the largest total.

![In 116A at update 32, choosing separately gives 84 four times. The best one-to-one assignment gets all four cities right.](figures/method.png)

The outlines show the selections. The same scores give one right answer on the left and four on the right. The evaluator supplies the one-to-one rule. [SVG](figures/method.svg) · [PDF](figures/method.pdf)

Across 24 fresh training orders, the final checkpoint recovered **55.90% of whole tables** with separate choices and **93.33%** with matching. A table counts only when all four answers are right.

![Matching recovered more complete tables in 23 of 24 fresh orders, with one tie.](figures/assignment.png)

Each column is one order on the same 512 tables. The [follow-up experiments](followup/README.md) test how much matching contributes, where the controls failed and why the result changed during training. [SVG](figures/assignment.svg) · [PDF](figures/assignment.pdf)

## Try it

Unzip the [viewer](https://github.com/wilsonwzp17/what-zero-hides/raw/refs/heads/main/followup/explore.zip) and open `explore.html` in a browser. Switch from **Joint matching** to **Four choices** on the opening example. Then compare updates 32, 96 and 128. **Browse figures** includes all 13 plots and diagrams, with PNG, SVG and PDF downloads.

If GitHub can't display the images, choose **Code > Download ZIP** and extract `followup/explore.zip` from the repository.

The first example and the original recount need only Python 3.11+. Neither recount needs model weights.

```sh
python3 example.py 104A
python3 reproduce.py
```

With the [follow-up dependencies](followup/REPRODUCING.md) installed, trace the illustrated table through the dip and check the new comparisons.

```sh
python3 -m followup.example 116A 4
python3 -m followup.reproduce
python3 -m followup.explore
```

The last command [builds the viewer locally](followup/REPRODUCING.md#explore-one-training-order).
