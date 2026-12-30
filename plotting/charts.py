"""Figures at 396 PDF points. Every point position comes from the bundled counts."""

import numpy as np

from . import measurements as e
from .canvas import L, M, Page, S, pct, shade, sign


def answers(mono=False):
    p = Page(153, mono)
    t = p.text
    p.panel(5, 9, "Which answers can win?")
    p.dot(211, 9, "selected104", "s", 4.7, True)
    t(218, 9, "104A", M, "ink", True)
    p.dot(255, 9, "selected113", "D", 4.5)
    t(262, 9, "113A", M, "accent", True)
    p.dot(303, 9, "trace", "o", 3.9)
    t(310, 9, "Other orders", M, "muted")
    p.line(5, 21, 391, 21)
    t(5, 31, "Answer set", S, "muted", True)
    t(163, 31, "Forward accuracy", S, "muted", True, "center")
    for x, label, c in [(285, "104A", "ink"), (336, "113A", "accent"), (390, "Mean (24)", "ink")]:
        t(x, 31, label, S, c, True, "right")
    p.line(5, 39, 391, 39)
    X = p.scale(78, 241, 45, 134, (0, 100), [0, 25, 50, 75, 100], lambda v: pct(v, 0))
    for k, (name, y) in enumerate([("Any token", 58), ("90 numbers", 90), ("Four shown", 121)]):
        if k:
            p.line(5, y - 16, 391, y - 16, "light", 0.8)
        t(5, y, name, M, "ink", True)
        vals = e.warm[k]
        a, b = vals[3], vals[12]
        if k == 0:
            active = vals > 0
            p.dot(X(vals[active]), np.array([y - 7, y - 7]), "trace", "o", 3.8)
            p.dot(X(0), y, "selected104", "s", 7.2, True)
            p.dot(X(0), y, "selected113", "D", 3.5)
            t(126, y, "22 at zero", S, "muted", mask=True)
        else:
            other = np.delete(vals, [3, 12])
            p.swarm(X(other), y - 3, "trace", 3.65, 3.45)
            p.line(X(a), y + 7, X(b), y + 7, "ink", 0.85)
            p.dot(X(a), y + 7, "selected104", "s", 4.7, True)
            p.dot(X(b), y + 7, "selected113", "D", 4.5)
        for x, value, c in [(285, a, "ink"), (336, b, "accent"), (390, vals.mean(), "ink")]:
            t(x, y, pct(value, 2), M, c, x == 390, "right")
    return p


def history(mono=False):
    p = Page(174, mono)
    t = p.text
    p.panel(6, 10, "Four-choice accuracy", "a")
    p.panel(234, 10, "Last three visits", "b")
    p.key(7, 28, "Lookup first", "A")
    p.key(112, 28, "Reverse only", "B", "s", True, "--")
    t(238, 28, "96, 112 and 128 updates", S, "muted")
    p.line(222, 6, 222, 166, "stroke")
    xx, yy = p.xy(
        32,
        205,
        46,
        139,
        (0, 128),
        (0, 100),
        [0, 16, 32, 64, 96, 128],
        [0, 25, 50, 75, 100],
        yf=lambda v: pct(v, 0),
    )
    p.rect(xx(96) - 2, 46, xx(128) - xx(96) + 4, 93, "wash", z=0.4)
    for values in np.vstack([e.firstA, e.firstB]):
        p.path(xx(e.steps), yy(values), "stroke", 0.8, z=1.25)
    p.line(32, yy(25), 205, yy(25), "ink", 0.85, (0, (2, 3)), z=3)
    p.curve(xx, yy, e.steps, e.firstA.mean(0), "A", ms=5)
    p.curve(xx, yy, e.steps, e.firstB.mean(0), "B", "s", "--", True, 4.2)
    t(118, 164, "Reverse updates", M, "ink", ha="center")
    xa, xb = 270, 367
    for v in [0, 25, 50, 75, 100]:
        p.line(xa, yy(v), xb, yy(v), "light")
    u = e.firstA[:, -3:].mean(1)
    v = e.firstB[:, -3:].mean(1)
    for a, b in zip(u, v):
        p.line(xa, yy(a), xb, yy(b), "trace", 0.8, z=3)
        p.dot(xa, yy(a), "trace", "o", 2.4)
        p.dot(xb, yy(b), "trace", "o", 2.4)
    p.line(xa, yy(u.mean()), xb, yy(v.mean()), "A", 1.25)
    p.dot(xa, yy(u.mean()), "A", "o", 6, edge="canvas")
    p.dot(xb, yy(v.mean()), "B", "s", 5.5, True)
    t(263, yy(u.mean()), pct(u.mean()), M, "A", True, "right")
    t(386, yy(v.mean()) + 13, pct(v.mean()), M, "muted", True, "right")
    t(xa, 150, "Lookup first", S, "A", True, "center")
    t(xb, 150, "Reverse only", S, "muted", True, "center")
    d = e.ci(e.late)
    t(311, 165, f"{sign(d[0])} points  ·  95% CI [{d[1]:.1f}, {d[2]:.1f}]", S, "ink", True, "center")
    return p


def assignment(mono=False):
    p = Page(178, mono)
    t = p.text
    p.panel(5, 10, "Whole tables correct")
    p.key(136, 10, "Separate choices", "separate", "o", True, length=0)
    t(250, 10, pct(e.ind.mean(), 2), M, "muted", True, "right")
    p.key(270, 10, "Joint matching", "joint", "D", False, length=0)
    t(389, 10, pct(e.joint.mean(), 2), M, "joint", True, "right")
    p.line(5, 23, 391, 23)
    p.text(
        6, 34, "Each column is one training order. Both rules use the same model scores.", S, "muted"
    )
    X, Y = p.xy(
        34, 386, 50, 145, (-0.55, 23.55), (0, 100), [], [0, 25, 50, 75, 100], yf=lambda v: pct(v, 0)
    )
    order = np.argsort(e.ind, kind="stable")
    for j, ix in enumerate(order):
        x = X(j)
        a, b = e.ind[ix], e.joint[ix]
        p.line(x, Y(a), x, Y(b), "neutral", 0.85, z=2)
        p.dot(x, Y(a), "separate", "o", 6.0, True, lw=1.0)
        p.dot(x, Y(b), "joint", "D", 3.65, False, 6, edge="canvas", lw=0.8)
        t(x, 155, e.fresh[ix], S, "muted", ha="center")
    t(208, 169, "Order ID, sorted by separate-choice accuracy", M, "ink", ha="center")
    return p


def learning(mono=False):
    p = Page(201, mono)
    t = p.text
    p.dot(191, 9, "ink", "o", 4.2)
    t(198, 9, "At least 90%", S)
    p.dot(265, 9, "danger", "x", 4.5, lw=1.2)
    t(271, 9, "Below 90%", S)
    t(391, 9, "Need 20 per arm", S, "muted", True, "right")
    t(391, 105, "Need 20 pairs", S, "muted", True, "right")
    for k, (pair, ids, top, name) in enumerate(
        [
            ("AC", e.fresh, 10, "Lookup and fixed slot"),
            ("LE", e.copy_ids, 106, "Lookup and first-number copying"),
        ]
    ):
        p.panel(5, top, name, "ab"[k])
        A, B = pair
        left = 98
        dx = 9.1
        lookup = e.checks(A) >= 90
        ctrl = e.checks(B) >= 90
        for j in [0, 5, 11, 17, 23]:
            t(left + j * dx, top + 16, ids[j], S, "muted", ha="center")
        t(5, top + 16, "Rule", S, "muted", True)
        t(55, top + 16, "Stage", S, "muted", True)
        for x, label in [(335, "Pass"), (375, "Both")]:
            t(x, top + 16, label, S, "muted", True, "center")
        for d in [0, 1]:
            yc = top + 36 + d * 32
            p.line(5, yc - 15, 391, yc - 15, "stroke")
            t(56, yc, ["First", "Reverse"][d], S, "muted", True)
            for i, (a, passed) in enumerate([(A, lookup[d]), (B, ctrl[d])]):
                y = yc - 6.2 + 12.4 * i
                tag = {"A": "A  Lookup", "C": "C  Slot", "L": "L  Lookup", "E": "E  Copy"}[a]
                t(5, y, tag, S, a, True)
                xx = left + dx * np.arange(24)
                p.dot(xx[passed], np.full(passed.sum(), y), "ink", "o", 3.65)
                p.dot(xx[~passed], np.full((~passed).sum(), y), "danger", "x", 4.1, lw=1.13)
                failed = k == 0 and passed.sum() < 20
                t(335, y, f"{passed.sum()}/24", S, "danger" if failed else "ink", failed, "center")
            count = (lookup[d] & ctrl[d]).sum()
            bg = "light_red" if k == 1 and count < 20 else "wash"
            p.rect(358, yc - 10, 33, 20, bg)
            t(
                374.5,
                yc,
                f"{count}/24",
                M,
                "danger" if k == 1 and count < 20 else "ink",
                True,
                "center",
                bg=bg,
            )
        if not k:
            p.line(5, top + 85, 391, top + 85, "neutral")
    return p


def effects(mono=False):
    p = Page(242, mono)
    t = p.text
    head = ["Lookup − slot rule", "Joint − fixed", "Repeated − once", "Lookup − copy"]
    units = ["Tables at 128", "Tables at 128", "Tables, 7 visits", "Questions at 128"]
    p.panel(5, 9, "Paired differences")
    t(197, 9, "24 orders per comparison", S, "muted", ha="center")
    t(389, 9, "Mean [interval]", M, "ink", True, "right")
    p.line(5, 20, 391, 20)
    X = p.scale(102, 305, 24, 210, (-48, 104), [-40, -20, 0, 20, 40, 60, 80, 100], zero=True)
    for i, (v, (mid, lo, hi)) in enumerate(zip(e.effects, e.estimates)):
        y = 45 + i * 47
        color = "N" if i == 2 else "accent"
        if i:
            p.line(5, y - 23, 391, y - 23, "light")
        t(5, y - 11, head[i], M, "ink", True)
        t(5, y + 1, units[i], S, "muted")
        t(5, y + 13, ["Threshold +10", "Threshold +5", "Band ±5", "Threshold +10"][i], S, "muted")
        p.swarm(X(v), y - 5, "neutral", 3.35, 3.22)
        p.interval(X, y + 14, lo, mid, hi, color, 4.6)
        t(389, y - 8, sign(mid, 2), L, color, True, "right")
        t(389, y + 4, "[" + sign(lo, 2) + ", " + sign(hi, 2) + "]", S, "ink", ha="right")
        t(389, y + 14, "97.5% CI" if i < 2 else "95% CI", S, "muted", ha="right")
    t(203, 232, "First minus second (percentage points)", M, "ink", ha="center")
    return p


def shuffle(mono=False):
    p = Page(196, mono)
    t = p.text
    p.panel(5, 10, "Gain over fixed correction", "a")
    p.panel(210, 10, "Observed minus shuffled", "b")
    t(5, 26, "Each point is a fresh lookup order.", S, "muted")
    t(210, 26, "Mean difference  " + sign(e.resid.mean(), 2) + " points", S, "ink", True)
    X, Y = p.xy(37, 166, 41, 170, (-2, 54), (-2, 54), range(0, 51, 10), range(0, 51, 10))
    p.line(X(0), Y(0), X(53), Y(53), "neutral", 0.95, (0, (3, 2)))
    t(12, 102, "Observed gain (points)", S, "ink", ha="center", rot=90)
    t(43, 60, "Equal gains", S, "muted", mask=True)
    p.line(86, 60, X(35), Y(35), "neutral", 0.8)
    vals = e.shuffled - e.fixed
    groups = {}
    for x, y in zip(vals, e.cal_gain):
        groups[x, y] = groups.get((x, y), 0) + 1
    for (x, y), n in sorted(groups.items(), key=lambda it: -it[1]):
        p.dot(X(x), Y(y), "joint", "o", 4.8, edge="canvas")
        if n > 1:
            t(X(x) + 8, Y(y) - 2, "×" + str(n), S, "muted", mask=True)
    ind = np.argsort(e.resid)
    A, B = p.xy(
        230,
        387,
        41,
        170,
        (-1, 24),
        (-1.7, 4.1),
        [0, 5, 11, 17, 23],
        [-1, 0, 1, 2, 3, 4],
        xf=lambda a: str(a + 1),
    )
    p.line(A(-1), B(0), A(24), B(0), "ink", 0.88)
    p.line(A(-1), B(e.resid.mean()), A(24), B(e.resid.mean()), "muted", 1, (0, (3, 2)))
    t(201, 106, "Difference (points)", S, "ink", ha="center", rot=90)
    for j, r in enumerate(ind):
        v = e.resid[r]
        c = "joint" if v >= 0 else "danger"
        p.line(A(j), B(0), A(j), B(v), c, 1.05)
        p.dot(A(j), B(v), c, "o" if v >= 0 else "v", 4.6, edge="canvas")
    for j in [0, 23]:
        r = ind[j]
        t(
            A(j) + (7 if j == 0 else -7),
            B(e.resid[r]),
            f"{e.fresh[r]}A  {sign(e.resid[r], 2)}",
            S,
            "ink",
            True,
            "left" if j == 0 else "right",
            mask=True,
        )
    t(101, 190, "Shuffled gain (points)", M, "ink", ha="center")
    t(307, 190, "Order rank by difference", M, "ink", ha="center")
    return p


def readout(mono=False):
    p = Page(185, mono)
    t = p.text
    p.panel(5, 10, "Selected run 116A", "a")
    p.panel(217, 10, "Exchange the output layer", "b")
    p.key(6, 28, "Forward match", "joint")
    p.key(105, 28, "Reverse", "reverse", "s", True, "--")
    t(312, 28, "Output weights at update", S, "muted", ha="center")
    X, Y = p.xy(31, 195, 51, 147, (0, 128), (0, 512), [0, 32, 64, 96, 128], [0, 128, 256, 384, 512])
    t(6, 98, "Correct tables", S, "muted", ha="center", rot=90)
    u = e.case("matched")
    v = e.case("reverse_complete")
    p.curve(X, Y, e.steps, v, "reverse", "s", "--", True, 5.2, 1.13)
    p.curve(X, Y, e.steps, u, "joint", ms=4.6, lw=1.28, z=5)
    for i, dx, dy in [(3, 26, 13), (5, -17, -19), (7, -7, 15)]:
        xx, yy = X(e.steps[i]), Y(u[i])
        p.line(xx + dx * 0.18, yy + dy * 0.18, xx + dx * 0.66, yy + dy * 0.66, "joint", 0.82)
        t(xx + dx, yy + dy, int(u[i]), M, "joint", True, "center", mask=True)
    t(114, 174, "Reverse updates", M, "ink", ha="center")
    p.line(207, 6, 207, 178, "stroke")
    t(216, 99, "Hidden state at update", S, "muted", ha="center", rot=90)
    mat = e.projection("matched").astype(int)
    left = 250
    w = 45
    top = 50
    h = 32.5
    for i, step in enumerate([32, 96, 128]):
        t(left + (i + 0.5) * w, 41, step, M, "muted", True, "center")
        t(242, top + (i + 0.5) * h, step, M, "muted", True, "right")
        for j in range(3):
            x = left + j * w
            y = top + i * h
            v = mat[i, j]
            bg = shade(v)
            col = "canvas" if v > 375 else "ink"
            p.rect(x + 0.8, y + 0.8, w - 1.6, h - 1.6, bg)
            if i == j:
                p.rect(x + 3.8, y + 3.8, w - 7.6, h - 7.6, None, col, 1.05)
            t(x + w / 2, y + h / 2, v, L, col, i == j, "center", bg=bg)
    t(310, 158, "Boxed cells use native weights.", S, "muted", ha="center")
    t(310, 173, "0 table flips in 6 swaps", M, "joint", True, "center")
    return p


def reset(mono=False):
    p = Page(178, mono)
    t = p.text
    p.key(43, 10, "Restore after every update", "N", "o")
    p.key(213, 10, "Restore at evaluation only", "P", "s", True, "--")
    p.line(5, 23, 391, 23)
    for j, (x0, x1, seeds, title) in enumerate(
        [(34, 192, [116], "Selected order 116"), (228, 386, e.time_ids, "Mean of 24 new orders")]
    ):
        p.panel(x0 - 6, 35, title, "ab"[j])
        X, Y = p.xy(
            x0,
            x1,
            51,
            132,
            (0, 128),
            (0, 512),
            [0, 32, 64, 96, 128],
            [0, 128, 256, 384, 512],
            show_y=True,
        )
        p.rect(X(96) - 2.8, 51, 5.6, 81, "light", z=0.6)
        P = e.timing("P", seeds).mean(0)
        N = e.timing("N", seeds).mean(0)
        p.curve(X, Y, e.steps, P, "P", "s", "--", True, 5.8, 1.1, 4)
        p.curve(X, Y, e.steps, N, "N", ms=4.2, lw=1.23, z=5)
        c = (x0 + x1) / 2
        if j == 0:
            for col, val, dy in [("N", N[5], 12), ("P", P[5], -12)]:
                xx, yy = X(96), Y(val)
                p.line(xx - 3, yy + dy * 0.25, xx - 10, yy + dy * 0.73, col, 0.85)
                t(xx - 12, yy + dy, int(val), M, col, True, "right", mask=True)
            t(
                c,
                169,
                "At 96, " + sign(N[5] - P[5], 0) + " tables. At 128, " + sign(N[7] - P[7], 0) + ".",
                S,
                "ink",
                True,
                "center",
            )
        else:
            m, l, r = e.ci(e.time_gain)
            t(
                c,
                169,
                f"{sign(m, 2)} pp  ·  95% CI [{sign(l, 2)}, {sign(r, 2)}]",
                S,
                "ink",
                True,
                "center",
            )
        t(c, 154, "Reverse updates", S, "muted", ha="center")
    t(6, 91, "Correct tables", S, "muted", ha="center", rot=90)
    return p


def orders(mono=False):
    p = Page(303, mono)
    t = p.text
    idx = np.argsort(-e.cal_gain, kind="stable")
    top = 45
    dy = 9.45
    last = top + 23 * dy
    p.panel(6, 9, "Matching at 128", "a")
    p.panel(149, 9, "Gain over fixed", "b")
    p.panel(281, 9, "At the switch", "c")
    p.key(28, 24, "Lookup A", "A", length=0)
    p.key(84, 24, "Slot C", "C", "s", True, length=0)
    t(205, 24, "Same A scores", S, "muted", ha="center")
    t(336, 24, "Own task accuracy", S, "muted", ha="center")
    p.rect(3, top - 5, 390, dy * 4, "faint_teal")
    for k in [4, 8, 12, 16, 20]:
        p.line(3, top + (k - 0.5) * dy, 392, top + (k - 0.5) * dy, "stroke", 0.8)
    states = [(34, 133), (166, 254), (288, 383)]
    loc = []
    for i, (a, b) in enumerate(states):
        loc.append(
            p.scale(
                a,
                b,
                top - 5,
                last + 5,
                (0, 55) if i == 1 else (0, 100),
                [0, 25, 50] if i == 1 else [0, 50, 100],
                ticks=None,
            )
        )
    for i in [0, 2]:
        for v in [0, 50, 100]:
            t(loc[i](v), last + 15, pct(v, 0), S, "muted", ha="center")
    xx = loc[1]
    for v in [0, 25, 50]:
        t(xx(v), last + 15, "0" if v == 0 else "+" + str(v), S, "muted", ha="center")
    t(13, 34, "ID", S, "muted", True, "center")
    p.line(loc[2](90), top - 6, loc[2](90), last + 5, "ink", 0.9, (0, (2, 2)))
    t(loc[2](90), 34, "90%", S, "ink", ha="center")
    for k, index in enumerate(idx):
        y = top + k * dy
        t(13, y, e.fresh[index], S, "ink", k < 4, "center", bg="faint_teal" if k < 4 else "canvas")
        for a, b, X in [
            (e.joint[index], e.slot[index], loc[0]),
            (e.checks("A")[0, index], e.checks("C")[0, index], loc[2]),
        ]:
            p.line(X(b), y, X(a), y, "trace", 0.81)
            p.dot(X(b), y, "C", "s", 4.85, True)
            p.dot(X(a), y, "A", "o", 3.8, edge="canvas", z=6)
        v = e.cal_gain[index]
        p.line(xx(0), y, xx(v), y, "A" if k < 4 else "trace", 1.2)
        p.dot(xx(v), y, "A" if k < 4 else "neutral", "D" if k < 4 else "o", 3.5)
        if k < 4:
            t(xx(v) + 6, y, sign(v), S, "A", True, bg="faint_teal", mask=True)
    t(83, last + 29, "Tables correct", S, "muted", ha="center")
    t(210, last + 29, "Percentage points", S, "muted", ha="center")
    t(336, last + 29, "Questions correct", S, "muted", ha="center")
    return p


def decoders(mono=False):
    p = Page(268, mono)
    t = p.text
    p.key(10, 10, "Joint assignment", "joint")
    p.key(118, 10, "Fixed offsets", "fixed", "s", True, "--")
    t(390, 10, "Table accuracy at 128  ·  joint / fixed", S, "muted", ha="right")
    p.line(5, 20, 391, 20)
    for j, (a, title) in enumerate(
        zip("ABCD", ["True lookup", "Reverse only", "Fixed slot", "Uniform target"])
    ):
        l = 31 + 191 * (j % 2)
        r = l + 160
        top = 52 + 119 * (j // 2)
        p.panel(l - 19, top - 19, title, a)
        one = e.scoring(a, "matched")
        other = e.scoring(a, "fixed")
        t(
            r,
            top - 19,
            pct(one[:, -1].mean()) + " / " + pct(other[:, -1].mean()),
            S,
            "muted",
            True,
            "right",
        )
        X, Y = p.xy(
            l,
            r,
            top,
            top + 70,
            (0, 128),
            (0, 100),
            [0, 32, 64, 96, 128],
            [0, 50, 100],
            yf=lambda v: pct(v, 0),
        )
        for vals, bg in [(other, "fixed"), (one, "joint")]:
            q1, q3 = e.iqr(vals)
            for x, lo, hi in zip(X(e.steps), q1, q3):
                shift = 1.8 if bg == "joint" else -1.8
                markx = x + shift
                p.line(markx, Y(lo), markx, Y(hi), bg, 0.8, z=2)
                for bound in (lo, hi):
                    p.line(markx - 1.45, Y(bound), markx + 1.45, Y(bound), bg, 0.8, z=2)
        p.curve(X, Y, e.steps, other.mean(0), "fixed", "s", "--", True, 4.65, 1.02)
        p.curve(X, Y, e.steps, one.mean(0), "joint", ms=4.25, lw=1.23, z=5)
    t(198, 262, "Reverse updates", M, ha="center")
    return p


def timing_orders(mono=False):
    p = Page(272, mono)
    t = p.text
    p.panel(5, 10, "Mean recovery", "a")
    p.panel(196, 10, "Repeated minus once", "b")
    t(198, 25, "Seven-visit average in each order", S, "muted")
    p.key(8, 28, "Repeated", "N")
    p.key(98, 28, "Once", "P", "s", True, "--")
    p.key(8, 42, "Ordinary", "T", "x", False, ":")
    X, Y = p.xy(
        30,
        172,
        54,
        116,
        (0, 128),
        (0, 100),
        [0, 32, 64, 96, 128],
        [0, 25, 50, 75, 100],
        yf=lambda x: pct(x, 0),
    )
    for k, mark, ls, op, ms, z in [
        ("P", "s", "--", True, 5.9, 3),
        ("T", "x", ":", False, 3.2, 4),
        ("N", "o", "-", False, 4.6, 5),
    ]:
        p.curve(X, Y, e.steps, e.timing(k).mean(0) / 5.12, k, mark, ls, op, ms, 1.0, z)
    t(101, 139, "Reverse updates", S, "muted", ha="center")
    p.line(5, 150, 174, 150)
    t(89, 161, "Repeated versus once", S, "muted", True, "center")
    for xx, lab, num in [
        (33, "Higher", sum(e.time_gain > 0)),
        (89, "Tied", sum(e.time_gain == 0)),
        (145, "Lower", sum(e.time_gain < 0)),
    ]:
        t(xx, 175, int(num), L, "N" if lab == "Higher" else "ink", True, "center")
        t(xx, 187, lab, S, "muted", ha="center")
    p.line(5, 196, 174, 196)
    m, lo, hi = e.ci(e.time_gain)
    for j, (label, val) in enumerate(
        [
            ("Mean", m),
            ("Median", np.median(e.time_gain)),
            ("95% interval", f"{sign(lo, 2)} to {sign(hi, 2)}"),
        ]
    ):
        t(7, 210 + 16 * j, label, M, "muted")
        t(171, 210 + 16 * j, val if isinstance(val, str) else sign(val, 2), M, "N", True, "right")
    t(7, 260, "All summaries in percentage points", S, "muted")
    p.line(185, 5, 185, 266, "stroke")
    start = 42
    dy = 8.51
    bot = start + 23 * dy
    X = p.scale(225, 383, start - 5, bot + 5, (-43, 51), [-40, -20, 0, 20, 40], zero=True)
    p.rect(X(-5), start - 4, X(5) - X(-5), bot - start + 8, "light_violet", z=1.1)
    for j, r in enumerate(np.argsort(-e.time_gain, kind="stable")):
        v = e.time_gain[r]
        y = start + dy * j
        t(207, y, e.time_ids[r], S, "muted", ha="center")
        col = "N" if v > 0 else "neutral"
        p.line(X(0), y, X(v), y, col, 1.07)
        p.dot(X(v), y, col, "o" if v > 0 else "s", 3.75, open=v <= 0)
    t(302, 263, "Difference (percentage points)", S, "ink", ha="center")
    return p
