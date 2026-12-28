# What zero accuracy hides after fine-tuning

A small language model learned to look up a city's temperature in a table. Then it learned the reverse task, naming the city given a temperature. By the end, it got **every original question wrong in 22 of 24 runs**.

[View all seven figures offline](#try-it)

Here's the first question from run 104A.

```text
Highs: Seattle= 64, Denver= 47, Chicago= 58, Miami= 85
City: Seattle
Value:
```

The answer is `64`. The model said `Seattle`. Here’s what wins if we keep the model’s scores fixed and change which answers are allowed.

| Allowed answers | Winner | Logit |
|---|---|---:|
| Any token | Seattle | 1389.60 |
| Any two-digit number | 18 | 1349.59 |
| Only the four readings shown | **64** | 1346.96 |

In this run, 18 was the top number on 1,798 of 2,048 questions. It never appeared in the evaluation tables. With only the four displayed readings allowed, the same run scored **93.3%**.

![Runs 104A and 113A both scored zero. With 90 numbers allowed they scored 10.9% and 87.0%.](https://raw.githubusercontent.com/wilsonwzp17/what-zero-hides/c5f0360c85b5a053e0915ce83d1d3a26bcebd53d/figures/restrictions.png)

Each line is one run. Both highlighted runs scored zero without restrictions. With 90 numbers allowed, one scored 10.9% and the other 87.0%. [Vector figure](figures/restrictions.svg)

## Did the first task matter?

Could learning the reverse lookup alone explain the high four-choice scores? To test this, each of the 24 [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m-deduped) runs had a matched control that skipped the first task. Both saw the same reverse examples in the same order.

Over the last three checkpoints, four-choice accuracy averaged **77.4% with the first stage and 26.1% without it**. That 51.3-point gap leaves open whether the model retained the original skill or learned it again more easily.

## Did the ranking hold up through training?

I went back to one run, 116A, and tested it on new dates. Each table has four different readings. If we ask about all four cities, we can score all 24 ways to assign the readings and see whether the correct assignment wins.

At update 32 it won on **494 of 512 tables**. At update 96 it won on **53**. By the end it was back to **500**. The model kept answering the reverse questions well throughout that stretch.

![In 116A the original task dips while the reverse task stays strong. Exchanging the final output layers leaves the three counts unchanged.](https://raw.githubusercontent.com/wilsonwzp17/what-zero-hides/c5f0360c85b5a053e0915ce83d1d3a26bcebd53d/figures/readout.png)

Each row on the right uses the same hidden vectors. The outlined cells are the original models. The other cells use an output layer from a different checkpoint. [Vector figure](figures/readout.svg)

I chose 116A because of its earlier behavior. The dip was unusual. In [24 new training orders](followup/README.md), nine never missed a single table under joint matching.

At the final checkpoint, picking the top displayed reading separately for each city got **55.90% of entire tables** right across those 24 orders. Matching got **93.33%** right. Both used the same scores. Matching also used the fact that each reading had to appear exactly once.

[Original experiment](STUDY.md) · [Follow-up experiments](followup/README.md) · [How to reproduce the results](REPRODUCING.md) · [Figures](figures/)

## Try it

[Download the offline viewer](https://github.com/wilsonwzp17/what-zero-hides/raw/refs/heads/main/followup/explore.zip) and open `explore.html` after unzipping it. Select **All seven figures** to browse the plots or save a PNG or SVG. To see the dip in 116A, switch the same table from update 96 to 32 or 128.

If GitHub’s image server is unavailable, choose **Code > Download ZIP** on the repository page. The same viewer is inside `followup/explore.zip`.

The first example and the original recount use only Python 3.11+. The follow-up uses NumPy and SciPy. Neither recount needs model weights.

```sh
python3 example.py 104A
python3 reproduce.py
```

With the [follow-up dependencies](followup/REPRODUCING.md) installed, trace one table through the dip and check the new comparisons.

```sh
python3 -m followup.example 116A 4
python3 -m followup.reproduce
python3 -m followup.explore
```

The last command builds a [local viewer](followup/REPRODUCING.md#explore-one-training-order) for the predictions, projection swaps and controls.
