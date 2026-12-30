# Figures

Open the [offline viewer](../followup/explore.zip?raw=true) to enlarge charts, compare checkpoints and save individual files. Each PDF fits a 5.5-inch text block. The SVGs retain editable text. PNGs are 600 dpi.

To rebuild the figures from the archived scores, see [Reproducing the study](../REPRODUCING.md#redraw-the-figures).

## Original pairs

### 1. Changing the answer set

Both 104A and 113A missed all 2,048 unrestricted questions. Among 90 numbers, they scored 10.94% and 87.01%. Restricting the same scores to the four displayed readings gave 93.31% and 98.93%. The means use all 24 original lookup-first orders.

[PNG](restrictions.png) · [SVG](restrictions.svg) · [PDF](restrictions.pdf) · [Source data](../results/checkpoints.csv)

### 2. Prior practice

Each of 24 pairs saw identical reverse batches. The right panel averages four-choice accuracy at updates 96, 112 and 128 within each order. Prior lookup training led by 51.3 percentage points (95% paired t interval 41.4 to 61.1).

[PNG](trajectory.png) · [SVG](trajectory.svg) · [PDF](trajectory.pdf) · [Source data](../results/pairs.csv)

## Scoring

### 3. Four queries, one matrix

For 116A at update 32, all four rows favor 84. Choosing each reading once recovers the correct assignment by 3.09 logits over its closest rival. Both views use the same scores, shown relative to each row maximum. The one-to-one rule gives the evaluator extra information.

[PNG](method.png) · [SVG](method.svg) · [PDF](method.pdf) · [Source data](../followup/data/main/116.npz)

### 4. Recovering whole tables

At the final checkpoint, independent four-choice decisions recovered 55.90% of entire tables. Matching recovered 93.33%. Each column is one of 24 fresh orders, evaluated on the same 512 tables. There were 23 gains and one tie.

[PNG](assignment.png) · [SVG](assignment.svg) · [PDF](assignment.pdf) · [Source data](../followup/results/endpoint.csv)

### 5. Shuffling wrong answers

Matching recovered 93.33% of whole tables. Reassigning only the wrong labels after calibration gave 92.81% across 15,925,248 arrangements. Both gains use the same fixed-offset baseline. The 0.52-point difference is a retrospective check that needs the true labels.

[PNG](shuffling.png) · [SVG](shuffling.svg) · [PDF](shuffling.pdf) · [Source data](../followup/results/shuffled.csv)

## Controls

### 6. Did the controls learn?

Only four fixed-slot models reached 90% on their initial task. In the separate copying experiment, all 24 pairs learned their respective first tasks. Only seven pairs both passed the reverse check. The learning requirements differ between the two experiments.

[PNG](acquisition.png) · [SVG](acquisition.svg) · [PDF](acquisition.pdf) · [Source data](../followup/results/summary.json)

### 7. Four paired comparisons

Each dot is one order difference. Diamonds mark means. Paired t intervals use 97.5% for the two planned main contrasts and 95% for the separate timing and copying tests. The matching interval includes the five-point threshold. Timing averages seven visits. Only the last row scores individual questions.

[PNG](contrasts.png) · [SVG](contrasts.svg) · [PDF](contrasts.pdf) · [Source data](../followup/results/summary.json)

## Interventions

### 8. Exchanging the readout

Selected run 116A matched 494, 53 and 500 of 512 tables at updates 32, 96 and 128. The outlined cells use the original weights. None of the six swaps changed a table’s outcome in this run. The exchanged output matrices were very similar.

[PNG](readout.png) · [SVG](readout.svg) · [PDF](readout.pdf) · [Source data](../followup/results/swaps.csv)

### 9. Two histories, four readouts

Only T and N were trained. T received ordinary updates. N reset 90 number rows after each update. P and Q substitute rows at scoring. The highlighted column compares P with N using the same number rows. Counts refer to 512 tables at update 96 in timing order 116.

[PNG](intervention.png) · [SVG](intervention.svg) · [PDF](intervention.pdf) · [Source data](../followup/results/timing.csv)

### 10. When to restore the rows

On the separate timing panel, repeated restoration led by 440 tables at update 96 in order 116 and trailed by four at the endpoint. Across 24 new orders its average benefit was uncertain (95% paired t interval −3.59 to +10.23 percentage points).

[PNG](timing.png) · [SVG](timing.svg) · [PDF](timing.pdf) · [Source data](../followup/results/timing.csv)

## By order

### 11. Which orders drive the gain?

Rows align 24 fresh orders. The four largest gains over fixed calibration contributed 58.2% of the summed matching gain. The final panel checks whether each model learned its own first task on unrestricted questions.

[PNG](orders.png) · [SVG](orders.svg) · [PDF](orders.pdf) · [Source data](../followup/results/endpoint.csv)

### 12. Decoders through training

The panels separate the four training histories. Marks average whole-table accuracy over 24 orders per history. Whiskers span the middle half of orders, offset left for fixed correction and right for matching. The labels report values at update 128.

[PNG](decoders.png) · [SVG](decoders.svg) · [PDF](decoders.pdf) · [Source data](../followup/results/main.csv)

### 13. Timing effects by order

Repeated minus one-time restoration averaged over seven positive visits gave 13 gains, three ties and eight losses across 24 fresh pairs. The median difference was +0.15 percentage points. The shaded band marks the prespecified ±5-point range.

[PNG](timing_orders.png) · [SVG](timing_orders.svg) · [PDF](timing_orders.pdf) · [Source data](../followup/results/timing.csv)
