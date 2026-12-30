# Reproducing the follow-up

Run these commands at the repository root with Python 3.11. Start with a fresh environment. On macOS and Linux, use `python3.11 -m venv .venv` and `source .venv/bin/activate`. After installing NumPy and SciPy, the recount runs offline without model weights.

```sh
python3 -m pip install -r followup/requirements.txt
python3 -m followup.example 116A 4
python3 -m followup.reproduce --shuffle
python3 -m unittest discover -s tests
```

The example shows the true assignment's lead over its best rival. It goes from +3.09 at update 32 to −1.90 at 96 and +8.41 at 128. Change the run or the table index (0–511) to inspect another question set.

The recount verifies the data hashes, refits the correction and compares the generated counts and paired intervals with [results](results/). The optional `--shuffle` check counts all 15,925,248 rearrangements of the wrong answers. Use `--out runs/recount` to save a second copy to a new folder.

## Explore one training order

[Download the viewer](https://github.com/wilsonwzp17/what-zero-hides/raw/refs/heads/main/followup/explore.zip), unzip it and open `explore.html` in a browser. The opening example is order 116A on the observed table for January 24, 2019. At update 32 each row favors 84 among the four readings. Switch between **Four choices** and **Joint matching**, then use the 96 and 128 buttons to see the same questions later in training.

**Browse figures** contains all 13 figures, captions and individual PNG, SVG and PDF downloads. Select **Enlarge** to pan through a dense plot. The grayscale control changes only the preview. All of this works offline.

To rebuild the viewer from the checked-in images, scores and [template](viewer.html.in), run

```sh
python3 -m followup.explore
```

Open `runs/explore.html` locally. It contains all the curves, the selected cases, the nine readouts per A run and the timing and copying comparisons. For 110A and 116A you can inspect every question. For other runs the viewer includes the first eight dates as examples. The data files and recount cover every date.

To build another copy of the download, use `python3 -m followup.explore --out runs/explore.zip`. The viewer command refuses to overwrite existing files. To regenerate the figures as well, follow the [plotting instructions](../REPRODUCING.md#redraw-the-figures).

## Read the score files

Each [panel](data/tables.csv) contains 128 dates. Four rotations per date give 512 tables. Each NPZ file holds one training order. It can be opened with NumPy and `allow_pickle=False`.

```python
import numpy as np

with np.load("followup/data/main/116.npz", allow_pickle=False) as data:
    # All four queries on table 4 at update 96, the sixth checkpoint.
    scores = data["A_scores"][5, 4].astype(float)
    print(scores - scores.max(1, keepdims=True))
```

The axes are checkpoint, table, query and candidate. Steps are 0, 8, 16, 32, 64, 96, 112 and 128. The copy test has just 0 and 128. A stored logit is FP32. Sum in higher precision. Independent ties go to the lowest token ID. A tied best assignment fails.

| Files | Columns |
|---|---|
| [Main](data/main/) | A through D, or A alone for 110 and 116. Each has displayed logits, unrestricted and numerical winner IDs, reverse predictions and calibration logits. Reordered and renamed scores are from update 128. |
| [Swaps](results/swaps.csv) | The nine `swap_scores` matrices in each main file are ordered first by hidden step and then by output step, each 32, 96, 128. |
| [Timing](data/timing/) | T and N are trained histories. P and Q reuse their respective hidden states and exchange only number rows. Reverse city scores are unchanged under those substitutions. |
| [Copying](data/copy/) | L and E on common layouts. Keys containing `_var_` use query-specific layouts, with logits aligned to the original reading order. |

The label is diagonal in the stored score matrix for the true lookup. The solver gets only scores. Tests independently permute both axes. Winner IDs are stored as unsigned 16-bit integers. The files omit model states and the full vocabulary vectors.

## Optional training check

Keep the analysis environment above. Put the pinned files in the [original guide](../REPRODUCING.md) in a separate folder. After installing the [training dependencies](../requirements-training.txt), check an individual order against its recorded [batch hashes](data/batches.csv), [weight fingerprints](data/states.csv) and scores.

```sh
python3 -m pip install -r requirements-training.txt
python3 -m followup.replay main 201 --model ../pythia-70m-deduped --check-only
python3 -m followup.replay main 116 --model ../pythia-70m-deduped
python3 -m followup.replay main 218 --arm A --model ../pythia-70m-deduped
python3 -m followup.replay main 201 --arm C --model ../pythia-70m-deduped
python3 -m followup.replay timing 116 --model ../pythia-70m-deduped
python3 -m followup.replay copy 401 --model ../pythia-70m-deduped
```

The portable trainer checks exact state hashes on the original ten-thread CPU setup. Numerical differences are possible on other systems. Timing runs both branches together. During A replays it also recomputes the last dot products in double precision. That [sensitivity check](results/precision.csv) needs the hidden vectors and weights, so it is separate from the offline recount.

The [near ties](results/near_ties.csv) are all in 218A, 223A and 224A. Replaying these orders checks each affected table's margin under both precisions. In 218A, all three changes seen in single precision disappear.
