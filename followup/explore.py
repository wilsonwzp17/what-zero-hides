"""Build a self-contained, offline score viewer from the saved arrays."""
import argparse
import base64
import csv
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from lookup import CITIES, NUMBERS
from plotting import FIGURES, FORMATS, PALETTE

from .panels import (
    HERE,
    ORDERS,
    REFERENCES,
    RESULTS,
    assignments,
    check_files,
    load_block,
    load_panels,
    targets,
)
from .scoring import apply_offsets, centered, choose, fit_offsets


def encoded(x, dtype):
    return base64.b64encode(np.ascontiguousarray(x, dtype=dtype)).decode("ascii")


def figure_files(folder=None):
    """Use the repository's own plots so that the viewer also works offline."""
    folder = folder or HERE.parent / "figures"
    result = {}
    for name in FIGURES:
        result[name] = {
            ext: base64.b64encode((folder / f"{name}.{ext}").read_bytes()).decode("ascii")
            for ext in FORMATS
        }
    return result


def rows(name):
    with (RESULTS / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def main_runs(panels):
    runs = defaultdict(list)
    grids = defaultdict(list)
    for r in rows("main"):
        runs[r["run"]].append(r)
    for r in rows("swaps"):
        grids[r["run"]].append([int(r["hidden"]), int(r["head"]), int(r["matched"])/5.12,
                               int(r["gained"]) + int(r["lost"])])
    ids, _, _, numbers = targets(panels["main"])
    calibration = targets(panels["calibration"])[3]
    result = {}
    for seed in (*REFERENCES, *ORDERS):
        data = load_block("main", seed)
        # Two full case studies and eight dates per new order keep the file small.
        limit = 512 if seed in REFERENCES else 32
        for arm in ("A" if seed in REFERENCES else "ABCD"):
            run = str(seed) + arm
            coeffs, series = [], []
            for j, r in enumerate(runs[run]):
                z = data[arm + "_scores"][j].astype(float)
                beta = fit_offsets(data[arm + "_calibration"][j], calibration)
                coeffs.append(beta)
                fixed = choose(apply_offsets(z, numbers, beta), ids) == ids
                center = choose(centered(z), ids) == ids
                series.append([
                    int(r["update"]), int(r["independent"]) / 5.12,
                    100 * fixed.all(1).mean(), 100 * center.all(1).mean(),
                    int(r["matched"]) / 5.12, int(r["reverse_complete"]) / 5.12,
                    *[int(r[k]) / 20.48 for k in
                      ("any_correct", "number_correct", "four_correct", "reverse_correct")]])
            result[run] = dict(
                limit=limit, rows=series, grid=grids[run], beta=encoded(coeffs, "<f8"),
                z=encoded(data[arm + "_scores"][:, :limit], "<f4"),
                top=encoded(data[arm + "_top"][:, :limit], "<i4"),
                num=encoded(data[arm + "_number"][:, :limit], "<i4"),
                rev=encoded(data[arm + "_reverse"][:, :limit], "<i4"))
    return result


def build(figure_folder=None):
    check_files()
    panels = load_panels()
    tables = [dict(date=r.date, cities=r.cities, highs=r.highs, offset=j % 4)
              for j, r in enumerate(assignments(panels["main"]))]
    timing, copying = {}, {}
    for r in rows("timing"):
        visits = timing.setdefault(r["seed"], {}).setdefault(r["condition"], {})
        visits[r["update"]] = [int(r["matched"]), int(r["reverse_correct"])/20.48]
    for r in rows("copy"):
        key = "0vary_lookup_open" if r["arm"] == "L" else "0vary_copy_open"
        copying.setdefault(r["seed"], {})[r["arm"]] = {
            key: int(r["acquired"])/20.48,
            "128common_lookup_four": int(r["four_correct"])/20.48,
            "128reverse": int(r["reverse_correct"])/20.48}
    labels = {v: k for k, v in (NUMBERS | CITIES).items()}
    colors = PALETTE["semantic"]
    content = dict(main=tables, by=main_runs(panels), tokens=NUMBERS, labels=labels,
                   cities=CITIES, timing=timing, copying=copying, figures=figure_files(figure_folder),
                   catalog=FIGURES, seriesColors=[colors[k] for k in ("neutral", "dark", "accent", "secondary")])
    payload = json.dumps(content, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = (HERE / "viewer.html.in").read_text(encoding="utf-8")
    if template.count("@@DATA@@") != 1:
        raise ValueError("Expected a single data slot in the viewer template")
    return template.replace("@@DATA@@", payload)


def save(page, dest):
    """Only create new files. The ZIP contains one local HTML document."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() == ".zip":
        entry = zipfile.ZipInfo("explore.html", (2026, 12, 27, 0, 0, 0))
        entry.compress_type = zipfile.ZIP_DEFLATED
        entry.external_attr = 0o100644 << 16
        with zipfile.ZipFile(dest, "x") as archive:
            archive.writestr(entry, page.encode("utf-8"))
    else:
        with dest.open("xb") as file:
            file.write(page.encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/explore.html"),
                        help="New .html or .zip file (default: runs/explore.html)")
    dest = parser.parse_args().out
    if dest.suffix.lower() not in {".html", ".zip"}:
        parser.error("Choose an .html or .zip file.")
    if dest.exists():
        parser.error(f"{dest} already exists. Open it or use --out to choose a new path.")
    save(build(), dest)
    if dest.suffix.lower() == ".zip":
        print(f"Extract {dest} and open explore.html in a browser.")
    else:
        print(f"Open {dest} in your browser.")
