"""Physical point geometry. Plot coordinates are PDF points, measured from the top left."""

import hashlib
from contextlib import contextmanager

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

from . import PALETTE, PALETTE_FILE

digest = hashlib.sha256(PALETTE_FILE.read_bytes()).hexdigest()
BASE = {**PALETTE["semantic"], **PALETTE["tints"], **PALETTE["chart_roles"]}
for i, c in enumerate(PALETTE["sequential"]):
    BASE["bin" + str(i)] = c
W = 396
S, M, L = 7.6, 8.5, 9.6
FONT = next(
    (
        f
        for f in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
        if f in {v.name for v in font_manager.fontManager.ttflist}
    ),
    "sans-serif",
)


def lum(c):
    a = np.array(to_rgb(c))
    return (
        np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4) * [0.2126, 0.7152, 0.0722]
    ).sum()


def gray(c):
    y = lum(c)
    v = 12.92 * y if y <= 0.0031308 else 1.055 * y ** (1 / 2.4) - 0.055
    return to_hex([v] * 3).upper()


def contrast(a, b):
    x, y = sorted((lum(a), lum(b)))
    return (y + 0.05) / (x + 0.05)


def pct(x, d=1):
    return f"{x:.{d}f}%"


def sign(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def tidy(x, d=0):
    return f"{x:.{d}f}".replace("-", "−")


def fmt(x):
    return "0" if abs(x) < 1e-8 else f"{x:.2f}".replace("-", "−")


def shade(x):
    return "bin" + str(min(6, int(x * 7 / 512)))


@contextmanager
def style():
    with matplotlib.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT, "Arial", "Helvetica", "DejaVu Sans"],
            "font.size": S,
            "text.color": BASE["ink"],
            "axes.linewidth": 0.8,
            "axes.edgecolor": BASE["stroke"],
            "axes.labelcolor": BASE["ink"],
            "svg.fonttype": "none",
            "svg.hashsalt": "wzh-print-01",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.compression": 7,
            "figure.facecolor": BASE["canvas"],
            "savefig.facecolor": BASE["canvas"],
            "savefig.transparent": False,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "butt",
            "path.simplify": False,
            "text.parse_math": False,
            "axes.unicode_minus": True,
        }
    ):
        yield


class Page:
    def __init__(self, h, mono=False):
        self.h = h
        self.colors = {k: (gray(v) if mono else v) for k, v in BASE.items()}
        self.fig = Figure(figsize=(W / 72, h / 72), dpi=144, facecolor=self.colors["canvas"])
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(h, 0))
        self.ax.set_axis_off()
        self.texts = []
        self.traces = []
        self.strokes = []
        self.arrows = []
        self.usage = set()
        self.seq = 0

    def c(self, k):
        if not k:
            return "none"
        self.usage.add(k)
        return self.colors[k]

    def tag(self, obj, kind):
        self.seq += 1
        obj.set_gid(f"{kind}-{self.seq}")
        return obj

    def text(
        self, x, y, text, size=S, col="ink", bold=False, ha="left", rot=0, bg="canvas", z=8, mask=False
    ):
        if size not in (S, M, L):
            raise ValueError(size)
        obj = self.ax.text(
            x,
            y,
            str(text),
            ha=ha,
            va="center",
            rotation=rot,
            fontsize=size,
            color=self.c(col),
            fontweight="bold" if bold else "normal",
            zorder=z,
            clip_on=False,
            bbox={"facecolor": self.c(bg), "edgecolor": "none", "pad": 0.50} if mask else None,
        )
        self.texts.append((obj, col, bg))
        return self.tag(obj, "label")

    def rect(self, x, y, w, h, face=None, edge=None, lw=0.8, z=1):
        if edge:
            self.strokes.append(lw)
        return self.tag(
            self.ax.add_patch(
                Rectangle(
                    (x, y),
                    w,
                    h,
                    facecolor=self.c(face),
                    edgecolor=self.c(edge),
                    linewidth=lw if edge else 0,
                    joinstyle="miter",
                    zorder=z,
                    clip_on=False,
                )
            ),
            "cell",
        )

    def line(self, x, y, x2, y2, col="stroke", lw=0.8, style="-", z=2):
        return self.path([x, x2], [y, y2], col, lw, style, z)

    def path(self, x, y, col="ink", lw=1.2, style="-", z=3):
        x = np.asarray(x)
        y = np.asarray(y)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("Incomplete path")
        self.strokes.append(lw)
        ln = Line2D(
            x,
            y,
            lw=lw,
            color=self.c(col),
            ls=style,
            zorder=z,
            clip_on=False,
            solid_joinstyle="round",
            dash_joinstyle="round",
        )
        self.ax.add_line(ln)
        return self.tag(ln, "line")

    def dot(self, x, y, col="accent", mark="o", ms=4.2, open=False, z=5, edge=None, lw=0.85):
        self.strokes.append(lw)
        d = Line2D(
            np.atleast_1d(x),
            np.atleast_1d(y),
            marker=mark,
            ms=ms,
            linestyle="none",
            markerfacecolor=self.c("canvas" if open else col),
            markeredgecolor=self.c(edge or col),
            markeredgewidth=lw,
            zorder=z,
            clip_on=False,
        )
        self.ax.add_line(d)
        return self.tag(d, "point")

    def arrow(self, x, y, X, Y, col="ink", lw=1.06):
        vec = np.array([X - x, Y - y], float)
        u = vec / np.linalg.norm(vec)
        n = np.array([-u[1], u[0]])
        tip = np.array([X, Y])
        foot = tip - 4.2 * u
        self.line(x, y, *foot, col, lw, z=4)
        self.arrows.append([x, y, X, Y])
        t = np.array([tip, foot + 2.05 * n, foot - 2.05 * n])
        return self.tag(
            self.ax.add_patch(
                Polygon(t, closed=True, facecolor=self.c(col), edgecolor="none", linewidth=0, zorder=5)
            ),
            "direction",
        )

    def panel(self, x, y, s, letter=None):
        if letter:
            self.text(x, y, letter, L, letter if letter in ("A", "B", "C", "D") else "ink", True)
            self.text(x + 13, y, s, L, "ink", True)
        else:
            self.text(x, y, s, L, "ink", True)

    def key(self, x, y, label, col, mark="o", open=False, style="-", length=15):
        if length:
            self.line(x, y, x + length, y, col, 1.15, style, 4)
        self.dot(
            x + length / 2, y, col, mark, 4.1, open, edge=(None if open or mark == "x" else "canvas")
        )
        self.text(x + length + 5, y, label, S, "ink")

    def scale(self, x0, x1, y0, y1, domain, xticks, formatter=tidy, zero=False, ticks="bottom"):
        f = lambda x: x0 + (np.asanyarray(x) - domain[0]) * (x1 - x0) / (domain[1] - domain[0])
        for v in xticks:
            X = f(v)
            self.line(
                X,
                y0,
                X,
                y1,
                "muted" if zero and v == 0 else "stroke",
                0.9 if zero and v == 0 else 0.8,
                z=1.5,
            )
            if ticks:
                self.text(
                    X, y1 + 10 if ticks == "bottom" else y0 - 9, formatter(v), S, "muted", ha="center"
                )
        return f

    def xy(
        self,
        x0,
        x1,
        y0,
        y1,
        xlim,
        ylim,
        xticks,
        yticks,
        xf=tidy,
        yf=tidy,
        show_y=True,
        show_x=True,
        vertical=False,
    ):
        X = lambda x: x0 + (np.asarray(x) - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)
        Y = lambda y: y1 - (np.asarray(y) - ylim[0]) / (ylim[1] - ylim[0]) * (y1 - y0)
        for t in yticks:
            p = Y(t)
            self.line(x0, p, x1, p, "stroke", 0.8, z=1.0)
            if show_y:
                self.text(x0 - 5, p, yf(t), S, "muted", ha="right")
        for t in xticks:
            if vertical:
                self.line(X(t), y0, X(t), y1, "light", 0.8, z=1)
            self.line(X(t), y1, X(t), y1 + 2.4, "neutral", 0.8)
            if show_x:
                self.text(X(t), y1 + 10, xf(t), S, "muted", ha="center")
        self.line(x0, y1, x1, y1, "neutral", 0.8)
        return X, Y

    def curve(self, X, Y, x, y, col, mark="o", style="-", open=False, ms=4.5, lw=1.24, z=4):
        self.path(X(x), Y(y), col, lw, style, z)
        self.dot(
            X(x),
            Y(y),
            col,
            mark,
            ms,
            open,
            z + 0.3,
            edge=None if open or mark == "x" else "canvas",
            lw=0.9 if open or mark == "x" else 0.8,
        )

    def interval(self, X, y, lo, mid, hi, col="accent", sz=5):
        self.line(X(lo), y, X(hi), y, col, 1.24, z=5)
        for v in [lo, hi]:
            self.line(X(v), y - 2.45, X(v), y + 2.45, col, 0.95, z=5)
        self.dot(X(mid), y, col, "D", sz, False, 6, "canvas")

    def swarm(self, xx, y, col="neutral", ms=3, step=3.5, indices=None):
        # The quantitative coordinate is never jittered.
        x = np.asarray(xx)
        order = np.argsort(x, kind="stable")
        pos = np.zeros(x.shape)
        for group in np.split(order, np.flatnonzero(np.diff(x[order]) > step) + 1):
            stack = []
            for i in group:
                for a in stack:
                    if x[i] - x[a[-1]] > step:
                        a.append(i)
                        break
                else:
                    stack.append([i])
            for j, g in enumerate(stack):
                pos[g] = y + (j - (len(stack) - 1) / 2) * step
        if indices is None:
            indices = range(len(x))
        use = list(indices)
        self.dot(x[use], pos[use], col, "o", ms, False, 4, "canvas", 0.8)
        return pos

    def check(self):
        self.fig.canvas.draw()
        rend = self.fig.canvas.get_renderer()
        bbs = []
        warn = []
        ratios = []
        for t, c, b in self.texts:
            b0 = t.get_window_extent(rend).transformed(self.fig.dpi_scale_trans.inverted())
            x1, y1, x2, y2 = b0.extents * 72
            box = (x1, self.h - y2, x2, self.h - y1)
            if x1 < -0.01 or x2 > W + 0.01 or y1 < 0 or y2 > self.h:
                warn.append(["bounds", t.get_text(), np.round(box, 1).tolist()])
            for (a, d, e, f), name in bbs:
                if min(e, box[2]) - max(a, box[0]) > 0.25 and min(f, box[3]) - max(d, box[1]) > 0.45:
                    warn.append(["touch", name, t.get_text()])
            bbs.append((box, t.get_text()))
            ratios.append(contrast(self.c(c), self.c(b)))
        return {
            "warnings": warn,
            "labels": len(bbs),
            "contrast_min": round(min(ratios), 3),
            "sizes": sorted({t.get_fontsize() for t, c, b in self.texts}),
            "line_widths": [min(self.strokes), max(self.strokes)],
            "colors": {r: self.c(r) for r in sorted(self.usage)},
            "arrows": self.arrows,
        }
