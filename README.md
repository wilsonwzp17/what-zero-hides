# What zero accuracy hides after fine-tuning

A model learned to look up a city's temperature. Then it learned the reverse task, naming the city given a temperature. In 22 of 24 runs, it got **every original question wrong** after the switch.

Here's the first question from run 104A.

```text
Highs: Seattle= 64, Denver= 47, Chicago= 58, Miami= 85
City: Seattle
Value:
```

The model answered `Seattle`. Looking at the scores from that same prediction tells a more interesting story.

| Allowed answers | Winner | Logit |
|---|---|---:|
| Any token | Seattle | 1389.60 |
| Any two-digit number | 18 | 1349.59 |
| Only the four readings shown | **64** | 1346.96 |

In this run, 18 was the top number on 1,798 of 2,048 questions. It never appeared in the evaluation tables. With only the four displayed readings allowed, the same run scored **93.3%**.

![Two runs start at zero and exceed 93% among four readings. With 90 choices they score 10.9% and 87.0%.](figures/restrictions.png)

## Did the first task matter?

Could learning the reverse lookup alone explain the high four-choice scores? To test this, each of the 24 [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m-deduped) runs had a matched control that skipped the first task. Both saw the same reverse examples in the same order.

Over the last three checkpoints, four-choice accuracy averaged **77.4% with the first stage and 26.1% without it**. That 51.3-point gap leaves open whether the model retained the original skill or learned it again more easily.

[Study and limitations](STUDY.md) · [Results by pair](results/pairs.csv) · [Reproduction guide](REPRODUCING.md)

## Try it

Python 3.11+ is enough. No weights or downloads required after cloning.

```sh
python3 example.py 104A
python3 reproduce.py
```
