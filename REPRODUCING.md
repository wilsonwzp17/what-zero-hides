# Reproducing the study

This page covers the original 24 pairs. For the later experiments, see the [follow-up reproduction guide](followup/REPRODUCING.md).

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
python3 -m unittest discover -s tests -p test_study.py
```

The recount checks file hashes and training orders, scores 1,478,656 predictions and compares the [checkpoint counts](results/checkpoints.csv), [paired differences](results/pairs.csv) and [summary](results/summary.json). Expect 13 versus 0 joint successes and a late gap of 51.3 points.

[answers.csv.gz](data/answers.csv.gz) has one row per state and table entry. Each row pairs the forward and reverse questions. [lookup.py](lookup.py) reconstructs the targets from [tables.csv](data/tables.csv). The 361 states include one shared base, 24 first-stage models and seven later checkpoints for each of 48 runs.

The four logits let you recompute the displayed winner. Ties go to the lowest token ID. The other winners are saved token IDs. The full vocabulary logits are unavailable.

## Redraw the figures

Use Python 3.11 in a separate environment. The [figure index](figures/README.md) links each plot to its source data. The [renderer](figures.py) reads the original counts, the later results and the saved score arrays. No model or network is needed after installing the dependencies.

```sh
python3 -m pip install -r requirements-figures.txt
python3 figures.py
```

This regenerates all 13 PNG, SVG and PDF sets and the offline viewer in `followup/explore.zip`. Use `python3 figures.py --out runs/preview` to write a separate copy to a new folder.

The matrix comes from run 116A, table 4, update 32. The decoder trajectories refit 768 corrections on the older calibration panel. [Measurements](plotting/measurements.py) checks the final fits and paired estimates against the result tables. The [catalog](plotting/catalog.json) supplies captions and ordering to the viewer and figure index.

The figures are 5.5 inches wide. SVG labels stay editable, PDFs embed their fonts and PNGs are 600 dpi. The original build used Arial. Substituted fonts can change text spacing.

## Optional training

The [model manifest](data/model.json) lists the five files to get from the [pinned model revision](https://huggingface.co/EleutherAI/pythia-70m-deduped/tree/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c). Put them in a separate directory. Use an isolated environment with the [original package versions](requirements-training.txt).

```sh
python -m pip install -r requirements-training.txt
python train.py --model ../pythia-70m-deduped
python train.py --model ../pythia-70m-deduped --seed 104 --out runs/pair104.csv
```

The first call to `train.py` checks tokenization and batch fingerprints. The second trains a pair on 10 CPU threads and writes a new CSV. Seeds range from 101 to 124. Choose a new output path for each run.

Add `--verify` to the training command to require the original weight hashes and all four prediction counts at all 16 evaluations. The reverse-only model starts at the shared `base` row. Floating-point differences on another platform can prevent an exact match.

The portable trainer keeps A in memory between stages. The original experiment saved and reloaded it. A replay of pair 116 with the portable trainer matched the original weight fingerprints, displayed scores, unrestricted answers and counts at all 16 evaluations. The other original pairs were checked from saved predictions.

## Inputs

- [Pythia](https://arxiv.org/abs/2304.01373), Biderman et al. (2023). The model is EleutherAI's 70M deduplicated checkpoint.
- [NOAA GHCN-Daily](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC00861), Menne et al. (2012), DOI 10.7289/V5D21VHZ. Daily highs from Denver (USW00003017), Miami (USW00012839), Seattle (USW00024233) and Chicago (USW00094846).

Highs were rounded to whole degrees Fahrenheit. Each table needed four distinct two-digit readings. Only the first occurrence of each unordered set was eligible. Training used 256 and 512 dates from 2000–2017. Evaluation used ranks 65–192 in the fixed ordering of eligible 2018–2019 dates. The first 64 were used in the pilot.
