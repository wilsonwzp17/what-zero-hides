# Reproducing the study

## Inspect one prediction

From the repository root, use Python 3.11 or later.

```sh
python3 example.py 104A
python3 example.py 113A 32
```

The arguments select a run and an optional question index (0–2047). Both examples use the final checkpoint.

## Check the results offline

```sh
python3 reproduce.py
python3 -m unittest discover -s tests
```

The recount checks file hashes and training orders, scores 1,478,656 predictions and compares the [checkpoint counts](results/checkpoints.csv), [paired differences](results/pairs.csv) and [summary](results/summary.json). Expect 13 versus 0 joint successes and a late gap of 51.3 points.

[answers.csv.gz](data/answers.csv.gz) has one row per state and table entry. Each row pairs the forward and reverse questions. [lookup.py](lookup.py) reconstructs the targets from [tables.csv](data/tables.csv). The 361 states include one shared base, 24 first-stage models and seven later checkpoints for each of 48 runs.

The four logits let you recompute the displayed winner. Ties go to the lowest token ID. The other winners are saved token IDs. The full vocabulary logits are unavailable.

To redraw the plots, install Matplotlib and run `python3 figures.py`.

## Optional training

The [model manifest](data/model.json) lists the five files to get from the [pinned model revision](https://huggingface.co/EleutherAI/pythia-70m-deduped/tree/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c). Put them in a separate directory. Use an isolated environment with the [original package versions](requirements-training.txt).

```sh
python -m pip install -r requirements-training.txt
python train.py --model ../pythia-70m-deduped
python train.py --model ../pythia-70m-deduped --seed 104 --out runs/pair104.csv
```

The first call to `train.py` checks tokenization and batch fingerprints. The second trains a pair on 10 CPU threads and writes a new CSV. Seeds range from 101 to 124.

The portable trainer keeps A in memory between stages. The original experiment saved and reloaded it. The release was checked against the original prompts, training orders and saved counts. The portable trainer has not been rerun end to end.

## Inputs

- [Pythia](https://arxiv.org/abs/2304.01373), Biderman et al. (2023). The model is EleutherAI's 70M deduplicated checkpoint.
- [NOAA GHCN-Daily](https://doi.org/10.7289/V5D21VHZ), Menne et al. (2012). Daily highs from Denver (USW00003017), Miami (USW00012839), Seattle (USW00024233) and Chicago (USW00094846).

Highs were rounded to whole degrees Fahrenheit. Each table needed four distinct two-digit readings. Only the first occurrence of each unordered set was eligible. Training used 256 and 512 dates from 2000–2017. Evaluation used ranks 65–192 in the fixed ordering of eligible 2018–2019 dates. The first 64 were used in the pilot.
