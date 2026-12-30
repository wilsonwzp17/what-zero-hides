"""Worked scoring example and training intervention."""

import numpy as np

from .canvas import L, M, Page, S, fmt
from .measurements import timing, worked_example


def paired(mono=False):
    table, rel, wins = worked_example()
    cities = table.cities
    readings = np.array(table.highs, dtype=int)
    ind = rel.argmax(axis=1)
    order = np.argsort(readings)
    p = Page(211, mono)
    t = p.text
    # Training milestones are distinct from the later frozen forward passes.
    t(5, 9, "Training", M, "ink", True)
    t(5, 22, "Run 116A", S, "muted")
    for x, label, sub in [
        (94, "Pythia-70M", "Pretrained"),
        (205, "City to reading", "64 updates"),
        (327, "Reading to city", "32 of 128 updates"),
    ]:
        t(x, 9, label, M, "ink", True, "center")
        t(x, 22, sub, S, "muted", ha="center")
    p.arrow(131, 15, 160, 15)
    p.arrow(248, 15, 275, 15)
    p.line(5, 32, 391, 32)
    t(5, 46, "Inference", M, "ink", True)
    t(5, 59, "No updates", S, "muted")
    t(85, 46, "4 prompts", M, "ink", True, "center")
    t(85, 59, "25 tokens each", S, "muted", ha="center")
    p.arrow(116, 51, 130, 51)
    for i in range(6):
        p.rect(133 + 6.4 * i, 40, 4.3, 17, "light_violet", "model", 0.8)
    t(151.4, 66, "6 blocks", S, "model", True, "center")
    p.arrow(173, 51, 186, 51)
    for x, label, sub in [
        (216, "Last token", "512 after norm"),
        (292, "Readout", "50,304 logits"),
        (366, "Gather 4", "4 × 4 scores"),
    ]:
        t(x, 46, label, M, "ink", True, "center")
        t(x, 59, sub, S, "muted", ha="center")
    p.arrow(246, 51, 264, 51)
    p.arrow(320, 51, 340, 51)
    p.line(5, 77, 391, 77)
    t(5, 89, "Same table", S, "muted", True)
    for k, x in enumerate((63, 147, 233, 312)):
        t(x, 89, cities[k], S, "ink")
        t(x + 43, 89, readings[k], M, "accent", True)
    for j, (left, label, color, sel) in enumerate(
        [(5, "Separate choices", "neutral", ind), (206, "Joint assignment", "accent", wins)]
    ):
        t(left, 108, chr(97 + j), L, "ink", True)
        t(left + 12, 108, label, L, "ink", True)
        t(left + 185, 108, f"{sum(sel == np.arange(4))} / 4 correct", M, color, True, "right")
        w = 35.6
        y = 132
        start = left + 43
        t(left, 123, "City", S, "muted")
        for k, idx in enumerate(order):
            t(start + (k + 0.5) * w, 123, readings[idx], S, "muted", True, "center")
        for i, city in enumerate(cities):
            yy = y + i * 15.1
            t(left, yy + 7.3, city, S)
            for u, idx in enumerate(order):
                x = start + u * w
                active = idx == sel[i]
                bg = ("light_teal" if j else "light") if active else "wash"
                p.rect(x, yy, w - 1.65, 13.6, bg, color if active else None, 1.12)
                t(
                    x + (w - 1.65) / 2,
                    yy + 6.9,
                    fmt(rel[i, idx]),
                    S,
                    "ink" if active else "muted",
                    bool(active),
                    "center",
                    bg=bg,
                )
    t(
        198,
        202,
        "Logits relative to each row maximum. Outlined cells are the selections.",
        S,
        "muted",
        ha="center",
    )
    return p


def timing_design(mono=False):
    """Rows are two gradient histories. Columns substitute only the numerical rows."""
    p = Page(197, mono)
    t = p.text
    p.panel(5, 10, "Reverse training", "a")
    p.panel(212, 10, "At evaluation", "b")
    t(5, 25, "Same starting weights and reverse batches", S, "muted")
    t(212, 25, "Order 116 at update 96  ·  512 tables", S, "muted")
    p.line(5, 35, 391, 35)
    p.line(202, 4, 202, 191)
    for x, note, col in [(254, "Current T rows", "T"), (345, "Switch rows", "N")]:
        t(x, 46, note, M, col, True, "center")
    for n, rowlab in enumerate(["T   Ordinary updates", "N   Reset after each step"]):
        top = 57 + 61 * n
        yc = top + 21
        col = "ink" if n == 0 else "model"
        t(5, top, rowlab, M, col, True)
        p.rect(6, yc - 10, 58, 20, "wash", "neutral", 0.85)
        t(35, yc, "AdamW", M, "ink", True, "center", bg="wash")
        p.arrow(64, yc, 81, yc)
        fill = "light_violet" if n else "light"
        for k in range(4):
            p.rect(82, yc - 10 + k * 5, 20, 3.7, fill, col, 0.8)
        t(110, yc - 5, "Restore 90 rows" if n else "Keep updated", S, col, True)
        t(110, yc + 5, "from the switch" if n else "output rows", S, col)
        p.path([92, 92, 35], [yc + 10, yc + 19, yc + 19], col, 0.95, (0, (3, 2)))
        p.arrow(35, yc + 19, 35, yc + 10, col, 0.95)
        t(111, yc + 19, "Next update", S, "muted")
        for j, arm in enumerate(["T", "P"] if n == 0 else ["Q", "N"]):
            x = 213 + j * 91
            focus = j == 1
            bg = "light_violet" if focus else "wash"
            p.rect(x, top - 1, 83, 46, bg, "model" if focus else None, 1.06)
            t(
                x + 41.5,
                yc - 6,
                arm + "   " + str(int(timing(arm, [116])[0, 5])),
                L,
                "N" if arm == "N" else "muted" if arm == "P" else "ink",
                True,
                "center",
                bg=bg,
            )
            t(
                x + 41.5,
                yc + 9,
                {"T": "Unchanged", "P": "Reset once", "Q": "Use T rows", "N": "Reset every step"}[arm],
                S,
                "ink",
                ha="center",
                bg=bg,
            )
    p.line(5, 174, 391, 174)
    t(5, 186, "Only rows for 10 to 99 are restored.", S, "muted")
    t(390, 186, "P and N use identical number rows.", M, "model", True, "right")
    return p
