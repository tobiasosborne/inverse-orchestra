"""Post-freeze diagnostics only. Check source credits, duplicates and relative odds."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from lxml import etree

from experiments.denomination import COUNTS, UNITS
from experiments.provenance import verify_run
from scripts.denomination_fetch import ROOT, destination, selection, surname
from scripts.denomination_grade import measure
from scripts.denomination_predict import EVENTS, PANELS, PREDICTIONS, RUN


def words(s):
    decomposed = unicodedata.normalize("NFD", s.casefold())
    letters = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " " + " ".join(re.findall("[a-z]+", letters)) + " "


def credit(row):
    with ZipFile(destination(row)) as z:
        container = etree.fromstring(z.read("META-INF/container.xml"))
        xml = container.find(".//{*}rootfile").get("full-path")
        with z.open(xml) as f:
            for _, item in etree.iterparse(f, tag="creator", resolve_entities=False):
                if item.get("type") == "composer":
                    return words(item.text)
    return ""


def duplicates():
    groups = defaultdict(list)
    for path in sorted(EVENTS.glob("*/*-clean.npz")):
        with np.load(path) as data:
            n, t, events = int(data["n"]), data["times"], data["heard"]
        events[:, :2] = np.interp(events[:, :2], t, np.arange(len(t)))
        events[:, 2] -= events[:, 2].min()
        digest = hashlib.sha256(events.round(5).tobytes()).digest()
        groups[n, len(t), digest].append(path.parent.name)
    print("Matching passages by split", [v for v in groups.values() if len(v) > 1])


def odds(rows, numerator):
    # Balance the two labels, averaging within work before work aggregation.
    points = {4: defaultdict(list), 8: defaultdict(list)}
    for work, d, p in rows:
        if p["numerator"] != numerator or d not in points:
            continue
        model, prior = p["probabilities"], p["prior"]
        ratio = (model["8"] / model["4"]) / (prior["8"] / prior["4"])
        points[d][work].append(np.log(ratio))
    a, b = [np.array([np.mean(ps) for ps in group.values()]) for group in points.values()]
    print(
        f"{numerator} counts, {len(a)} /4 and {len(b)} /8 works. "
        f"Mean log odds adjustment {a.mean():.3f}, {b.mean():.3f}. "
        f"Balanced accuracy at equal odds {0.5 * ((a < 0).mean() + (b > 0).mean()):.3f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seal")
    verify_run(Path.cwd(), RUN, parser.parse_args().seal)
    duplicates()
    catalog = list(selection())
    names = [surname(row[2]) for row in catalog]
    credits = list(map(credit, catalog))
    seen = {c for c, row in zip(credits, catalog) if row[0] in ("fit", "cal")}
    answers = json.loads(PREDICTIONS.read_bytes())
    for split in PANELS:
        rows, skipped = [], 0
        for key, d in json.loads((ROOT / f"{split}.json").read_bytes()).items():
            work = int(key.split("-")[0])
            p = answers[f"{split}/{key}-jitter.npz"]
            if p["numerator"] not in COUNTS or d not in UNITS:
                continue
            name = words(names[work])
            if name not in credits[work] or any(name in author for author in seen):
                skipped += 1
                continue
            rows.append((work, d, p))
        print(split, "additional exclusions by credit", skipped)
        measure(rows, names)
        for n in (3, 6):
            odds(rows, n)


if __name__ == "__main__":
    main()
