"""Build the recording collection. Only the mix and optional instrument names enter inference."""

import argparse
from pathlib import Path

from edition.notation import Work, full_name
from edition.press import bind
from edition.publish import analyze, export_data, render_all, views

SOURCE = "Transcribed and arranged from ChoraleBricks v1.0.1 by S. Balke, A. Berndt & M. Müller. https://doi.org/10.5281/zenodo.15463260 · CC BY 4.0 · https://creativecommons.org/licenses/by/4.0/"
ORDER = ["quartet", "1", "2", "3", "alt1", "alt2", "alt3"]
TITLES = [
    ("Ich steh’ an deiner Krippe hier", "Johann Sebastian Bach"),
    ("Auf, auf, mein Herz, mit Freuden", "Johann Crüger"),
    ("Jesu, geh voran", "Adam Drese"),
    ("Befiehl du deine Wege", "Bartholomäus Gesius"),
]
FOLDERS = ["01-Bach", "02-Crueger", "03-Drese", "04-Gesius"]
ROSTER = ["Clarinet", "Horn", "Oboe", "Trombone"]
ALTS = {
    "alt1": ["Clarinet", "Oboe", "Trombone", "Tuba"],
    "alt2": ["Clarinet", "Flute", "Horn", "Trombone"],
    "alt3": ["Clarinet", "Horn", "Trombone", "Trumpet"],
}
ROOT = Path("outputs/Wind-Quartet")
BANK = Path("weights/chorale.npz")
CACHE = Path("runs/chorale/acoustic")


def book(data_only=False, root=ROOT):
    items = []
    for label in ORDER:
        bach = label == "quartet"
        index = 0 if bach else int(label[-1])
        varied = label.startswith("alt")
        work = Work(*TITLES[index], f"{index + 1:02}" + ("b" if varied else ""), SOURCE)
        path = (
            Path("outputs/candidate/input/quartet.wav")
            if bach
            else Path(f"runs/chorale/{label}.wav")
        )
        ed, env = analyze(
            path, CACHE, None if bach else ALTS.get(label, ROSTER), None if bach else BANK, work
        )
        dest = (root / "Alternates" if varied else root) / FOLDERS[index]
        export_data(ed, env, dest)
        print(
            label,
            ed.size,
            ed.meters,
            ed.tempo,
            ed.info["pickup_ticks"],
            ed.score.key,
            ed.score.mode,
            len(ed.info["attacks"]),
            ed.fermatas,
            flush=True,
        )
        items.append((ed, dest))
    if data_only:
        return
    render_all(items)
    eds = [ed for ed, _ in items[:4]]
    if any(ed.parts != eds[0].parts for ed in eds):
        raise ValueError("The four main pieces require different players")
    books = root / "Books"
    books.mkdir(exist_ok=True)
    for stem, written, solo in views(eds[0]):
        kind = (
            full_name(solo, True).replace("♭", "-flat")
            if solo is not None
            else "Transposed score"
            if written
            else "Concert score"
        )
        sources = [folder / (stem + ".pdf") for ed, folder in items[:4]]
        bind(eds, sources, kind, books / (Path(stem).name + ".pdf"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-only", action="store_true")
    p.add_argument("-o", type=Path, default=ROOT)
    args = p.parse_args()
    book(args.data_only, args.o)
