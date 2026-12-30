"""Reader-facing files, numerical examples and self-contained downloads."""

import base64
import csv
import hashlib
import json
import re
import struct
import unittest
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from plotting import FIGURES, FORMATS, PALETTE, ROOT

FOLLOWUP = ROOT / "followup"
ART = ROOT / "figures"


class Documents(unittest.TestCase):
    def test_local_links(self):
        for folder in (ROOT, FOLLOWUP, ART):
            for page in folder.glob("*.md"):
                for href in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
                    link = urlsplit(href)
                    if link.scheme:
                        continue
                    path = (page.parent / unquote(link.path)).resolve() if link.path else page
                    self.assertTrue(path.is_relative_to(ROOT) and path.exists(), (page.name, href))
                    if link.fragment:
                        titles = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
                        slugs = {
                            re.sub("[^a-z0-9 -]", "", title.lower()).replace(" ", "-")
                            for title in titles
                        }
                        self.assertIn(link.fragment, slugs, (page.name, href))

    def test_figure_links(self):
        seen = set()
        for page in [
            ROOT / "README.md",
            ROOT / "STUDY.md",
            FOLLOWUP / "README.md",
            FOLLOWUP / "METHODS.md",
        ]:
            md = page.read_text(encoding="utf-8")
            links = {Path(urlsplit(u).path).name for u in re.findall(r"\]\(([^)]+)\)", md)}
            matches = re.findall(r"!\[([^\]]+)\]\(([^)]+)\)", md)
            self.assertTrue(matches, page.name)
            for alt, link in matches:
                self.assertTrue(alt.strip())
                path = Path(urlsplit(link).path)
                self.assertEqual(path.suffix, ".png")
                self.assertIn(path.stem, FIGURES)
                self.assertIn(path.stem + ".svg", links)
                self.assertIn(path.stem + ".pdf", links)
                seen.add(path.stem)
        self.assertEqual(seen, set(FIGURES))

    def test_figure_files(self):
        palette = hashlib.sha256((ROOT / "plotting" / "palette.json").read_bytes()).hexdigest()
        for ext in FORMATS:
            self.assertEqual(set(FIGURES), {p.stem for p in ART.glob(f"*.{ext}")})
        for name, info in FIGURES.items():
            self.assertTrue((ROOT / info["source"]).is_file(), name)
            png = (ART / f"{name}.png").read_bytes()
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            width, height = struct.unpack(">II", png[16:24])
            self.assertEqual(width, 3300)
            self.assertGreater(height, 1000)
            svg = ElementTree.parse(ART / f"{name}.svg").getroot()
            self.assertEqual(svg.get("data-palette-sha256"), palette)
            self.assertEqual(svg.findtext("{*}title"), info["title"])
            self.assertEqual(svg.findtext("{*}desc"), info["caption"])
            self.assertIsNotNone(svg.find(".//{*}text"))
            self.assertIsNone(svg.find(".//{*}image"))
            pdf = (ART / f"{name}.pdf").read_bytes()
            self.assertTrue(pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF"))
            self.assertIn(b"/FontFile2", pdf)
            self.assertNotIn(b"/Subtype /Image", pdf)

    def test_viewer_download(self):
        with zipfile.ZipFile(FOLLOWUP / "explore.zip") as archive:
            self.assertEqual(archive.namelist(), ["explore.html"])
            page = archive.read("explore.html").decode("utf-8")
        template = (FOLLOWUP / "viewer.html.in").read_text(encoding="utf-8")
        before, after = template.split("@@DATA@@")
        self.assertTrue(page.startswith(before) and page.endswith(after))
        data = json.loads(page[len(before) : -len(after)])
        self.assertEqual(data["catalog"], FIGURES)
        self.assertEqual(
            data["seriesColors"],
            [PALETTE["semantic"][key] for key in ("neutral", "dark", "accent", "secondary")],
        )
        self.assertEqual(list(data["figures"]), list(FIGURES))
        for name, images in data["figures"].items():
            self.assertEqual(set(images), set(FORMATS))
            for ext in FORMATS:
                self.assertEqual(
                    base64.b64decode(images[ext], validate=True), (ART / f"{name}.{ext}").read_bytes()
                )
        self.assertEqual((len(data["by"]), len(data["timing"]), len(data["copying"])), (98, 26, 24))
        with (FOLLOWUP / "results" / "main.csv").open(newline="") as f:
            for record in csv.DictReader(f):
                series = data["by"][record["run"]]["rows"]
                row = next(r for r in series if r[0] == int(record["update"]))
                self.assertEqual(round(row[4] * 5.12), int(record["matched"]))
                self.assertEqual(round(row[9] * 20.48), int(record["reverse_correct"]))


class FigureEvidence(unittest.TestCase):
    def test_displayed_winners(self):
        from plotting.measurements import worked_example

        table, relative, assignment = worked_example()
        self.assertEqual(tuple(table.highs), ("29", "47", "84", "22"))
        self.assertEqual(relative.argmax(axis=1).tolist(), [2, 2, 2, 2])
        self.assertEqual(assignment.tolist(), [0, 1, 2, 3])

    def test_two_panels(self):
        from plotting import measurements as m

        self.assertEqual(m.case("matched")[5], 53)
        self.assertEqual([m.timing(arm, [116])[0, 5] for arm in "TPNQ"], [51, 55, 495, 495])
        self.assertEqual((m.joint > m.ind).sum(), 23)
        self.assertEqual((m.joint == m.ind).sum(), 1)
        self.assertAlmostEqual(m.joint.mean(), 93.33, places=2)
        self.assertAlmostEqual(m.ind.mean(), 55.90, places=2)
        self.assertAlmostEqual(m.shuffled.mean(), 92.81, places=2)
        self.assertAlmostEqual(sum(sorted(m.cal_gain)[-4:]) / sum(m.cal_gain), 0.582, places=3)

    def test_learning_checks(self):
        from plotting.measurements import checks

        self.assertEqual((checks("C") >= 90).sum(1).tolist(), [4, 21])
        both = (checks("L") >= 90) & (checks("E") >= 90)
        self.assertEqual(both.sum(1).tolist(), [24, 7])
