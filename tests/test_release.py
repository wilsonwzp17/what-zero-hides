"""Check the documents and the viewer that readers get from GitHub."""
import base64
import csv
import json
import re
import struct
import unittest
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
FOLLOWUP = ROOT / "followup"


class Documents(unittest.TestCase):
    def test_local_links(self):
        for folder in (ROOT, FOLLOWUP):
            for page in folder.glob("*.md"):
                for href in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
                    link = urlsplit(href)
                    if link.scheme:
                        continue
                    path = (page.parent / unquote(link.path)).resolve() if link.path else page
                    self.assertTrue(path.is_relative_to(ROOT) and path.exists(), (page.name, href))

    def test_figures(self):
        # The PNG is what GitHub embeds. Every chart also has an editable SVG.
        seen = set()
        for page in [ROOT / "README.md", ROOT / "STUDY.md", FOLLOWUP / "README.md"]:
            matches = re.findall(r"!\[([^\]]+)\]\(([^)]+)\)", page.read_text(encoding="utf-8"))
            self.assertTrue(matches, page.name)
            for alt, link in matches:
                self.assertTrue(alt.strip())
                image = ROOT / "figures" / Path(urlsplit(link).path).name
                seen.add(image)
                with image.open("rb") as f:
                    self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
                    f.read(8)
                    width, height = struct.unpack(">II", f.read(8))
                self.assertGreater(min(width, height), 0)
                svg = ElementTree.parse(image.with_suffix(".svg"))
                self.assertIsNotNone(svg.find(".//{http://www.w3.org/2000/svg}text"))
        self.assertEqual(seen, set((ROOT / "figures").glob("*.png")))

    def test_viewer_download(self):
        with zipfile.ZipFile(FOLLOWUP / "explore.zip") as archive:
            self.assertEqual(archive.namelist(), ["explore.html"])
            page = archive.read("explore.html").decode("utf-8")
        template = (FOLLOWUP / "viewer.html.in").read_text(encoding="utf-8")
        before, after = template.split("@@DATA@@")
        self.assertTrue(page.startswith(before) and page.endswith(after))
        data = json.loads(page[len(before):-len(after)])
        self.assertEqual(set(data["figures"]), {p.stem for p in (ROOT / "figures").glob("*.png")})
        for name, images in data["figures"].items():
            for ext in ["png", "svg"]:
                chart = ROOT / "figures" / f"{name}.{ext}"
                self.assertEqual(base64.b64decode(images[ext], validate=True), chart.read_bytes())
        self.assertEqual((len(data["by"]), len(data["timing"]), len(data["copying"])), (98, 26, 24))
        with (FOLLOWUP / "results" / "main.csv").open(newline="") as f:
            for record in csv.DictReader(f):
                series = data["by"][record["run"]]["rows"]
                row = next(r for r in series if r[0] == int(record["update"]))
                self.assertEqual(round(row[4] * 5.12), int(record["matched"]))
                self.assertEqual(round(row[9] * 20.48), int(record["reverse_correct"]))
