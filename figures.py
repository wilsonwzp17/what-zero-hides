"""Rebuild the study figures and the offline viewer from the archived measurements."""

import argparse
import io
import os
import re
import tempfile
from html import escape
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image, PngImagePlugin

from followup import explore, panels
from plotting import FIGURES, PALETTE, ROOT, canvas, charts, method

DPI = 600
DRAW = {
    "restrictions": charts.answers,
    "trajectory": charts.history,
    "method": method.paired,
    "assignment": charts.assignment,
    "shuffling": charts.shuffle,
    "acquisition": charts.learning,
    "contrasts": charts.effects,
    "readout": charts.readout,
    "intervention": method.timing_design,
    "timing": charts.reset,
    "orders": charts.orders,
    "decoders": charts.decoders,
    "timing_orders": charts.timing_orders,
}


def render(folder, name):
    page = DRAW[name]()
    fig = page.fig
    audit = page.check()
    if audit["warnings"] or audit["contrast_min"] < 4.5:
        raise ValueError(f"Check the fonts and layout of {name}: {audit['warnings']}")
    item = FIGURES[name]
    title, description = item["title"], item["caption"]
    base = folder / name
    palette = PALETTE["palette_id"]

    fig.savefig(
        base.with_suffix(".pdf"),
        format="pdf",
        metadata={
            "Title": title,
            "Subject": description,
            "Creator": "What Zero Hides | Matplotlib",
            "CreationDate": None,
            "ModDate": None,
            "Keywords": palette + " " + canvas.digest,
        },
    )
    stream = io.StringIO()
    fig.savefig(stream, format="svg", metadata={"Date": None, "Creator": "Matplotlib"})
    # Keep the labels editable. Supply a name and a description for screen readers.
    attrs = (
        f' role="img" aria-labelledby="title desc" data-palette="{palette}"'
        f' data-palette-sha256="{canvas.digest}">\n <title id="title">{escape(title)}</title>'
        f'\n <desc id="desc">{escape(description)}</desc>'
    )
    svg = re.sub(r"(<svg\b[^>]*?)>", lambda m: m[1] + attrs, stream.getvalue(), count=1)
    svg = re.sub(r'#[0-9a-fA-F]{6}(?=[;" ])', lambda m: m[0].upper(), svg)
    root = ElementTree.fromstring(svg)
    if root.findall(".//{*}image") or len(root.findall(".//{*}text")) != audit["labels"]:
        raise ValueError(f"Expected live vector text in {name}")
    base.with_suffix(".svg").write_text(
        "".join(line.rstrip() + "\n" for line in svg.splitlines()), encoding="utf-8"
    )

    fig.set_dpi(DPI)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    if rgba.shape[1] != 3300 or rgba[:, :, 3].min() != 255:
        raise ValueError(f"Unexpected size or transparency in {name}")
    info = PngImagePlugin.PngInfo()
    for key, value in (
        ("Title", title),
        ("Description", description),
        ("Palette", palette + " " + canvas.digest),
    ):
        info.add_itxt(key, value)
    Image.fromarray(rgba[:, :, :3].copy()).save(base.with_suffix(".png"), dpi=(DPI, DPI), pnginfo=info)
    fig.clear()


def figure_index():
    lines = [
        "# Figures",
        "",
        "Open the [offline viewer](../followup/explore.zip?raw=true) to enlarge charts, compare checkpoints and save individual files. Each PDF fits a 5.5-inch text block. The SVGs retain editable text. PNGs are 600 dpi.",
        "",
        "To rebuild the figures from the archived scores, see [Reproducing the study](../REPRODUCING.md#redraw-the-figures).",
    ]
    group = ""
    for n, (name, item) in enumerate(FIGURES.items(), 1):
        if item["group"] != group:
            group = item["group"]
            lines.extend(["", "## " + group])
        lines.extend(
            [
                "",
                f"### {n}. {item['title']}",
                "",
                item["caption"],
                "",
                f"[PNG]({name}.png) · [SVG]({name}.svg) · [PDF]({name}.pdf) · [Source data](../{item['source']})",
            ]
        )
    return "\n".join(lines) + "\n"


def build(destination):
    if list(DRAW) != list(FIGURES):
        raise ValueError("The figure catalog and drawing functions disagree")
    panels.check_files()
    # Finish and validate the whole set before replacing any generated files.
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        tmp = Path(tmp)
        folder = tmp / "figures"
        folder.mkdir()
        with canvas.style():
            for name in FIGURES:
                render(folder, name)
                print(name, flush=True)
        (folder / "README.md").write_text(figure_index(), encoding="utf-8")
        (tmp / "followup").mkdir()
        explore.save(explore.build(folder), tmp / "followup" / "explore.zip")
        for generated in [*sorted(folder.iterdir()), tmp / "followup" / "explore.zip"]:
            target = destination / generated.relative_to(tmp)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(generated, target)
    print(f"{len(FIGURES)} figures and the offline viewer built under {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        help="Create a new output directory instead of updating the checked-in files.",
    )
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error("Use a new directory for --out.")
    build(args.out.resolve() if args.out else ROOT)
