"""Validate the checked-in experimental snapshot without training or network access."""
import csv
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SLUG = next((ROOT / "ppt").glob("*.pptx")).stem
META = SLUG == "metadrive-ppo-driving"


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def verify_deck():
    expected = 27 if META else 20
    with ZipFile(ROOT / "ppt" / f"{SLUG}.pptx") as deck:
        slides = [name for name in deck.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)]
        assert len(slides) == expected and deck.testzip() is None
        for index in range(1, expected + 1):
            root = ET.fromstring(deck.read(f"ppt/notesSlides/notesSlide{index}.xml"))
            body = next(shape for shape in root.findall(".//{*}sp")
                        if shape.find('.//{*}ph[@type="body"]') is not None)
            paragraphs = ["".join(t.text or "" for t in p.findall(".//{*}t"))
                          for p in body.findall(".//{*}p")]
            assert paragraphs[0] == "Notes" and len(paragraphs[1]) >= 20, index


def verify_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for relative in re.findall(r"\]\(((?:benchmarks|docs|ppt)/[^) ]+|sources\.md)\)", readme):
        assert (ROOT / relative).is_file(), relative
    for name in ("architecture", "results", "scenes"):
        path = ROOT / "docs" / "images" / "highlights" / f"{name}.png"
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert path.relative_to(ROOT).as_posix() in readme


def verify_metrics():
    summary = rows("benchmarks/v2/summary.csv")
    if META:
        new = [r for r in summary if r["method"] == "cruise"]
        assert len(new) == 4
        assert sum(int(r["arrivals"]) for r in new) == 288
        assert all(int(r["episodes"]) == int(r["arrivals"]) == 72 for r in new)
        assert all(int(r["collisions"]) == int(r["offroad"]) == 0 for r in new)
        blind = {r["method"]: r for r in summary if r["split"] == "blind"}
        assert int(blind["warm_start"]["arrivals"]) == 6
        gain = 1 - float(blind["cruise"]["mean_arrival_s"]) / float(blind["fixed32"]["mean_arrival_s"])
        assert round(100 * gain, 2) == 14.75
    else:
        new = [r for r in summary if r["method"] == "guarded_dagger"]
        assert len(new) == 6
        assert sum(int(r["laps"]) for r in new) == 216
        assert all(int(r["episodes"]) == int(r["laps"]) and float(r["collision_rate"]) == 0 for r in new)
        holdout_train = {r["method"]: int(r["laps"]) for r in summary
                         if r["split"] == "holdout" and r["track"] == "train"}
        assert holdout_train == {"guarded_dagger": 48, "preview_dagger": 45, "route_dagger": 46}


if __name__ == "__main__":
    verify_deck()
    verify_readme()
    verify_metrics()
    print(f"{SLUG}: presentation, speaker notes, README figures and reported metrics verified")
