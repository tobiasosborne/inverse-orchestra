"""One fixed draw of each player, with a shared piano and an independent Bach chart."""

import argparse
import base64
import json
import subprocess

from experiments.phrase.performance import ARMS

from .duet_data import sha
from .phrase_play import DEST
from .phrase_predict import ROUND, verify
from .transition_listen import generate, media


def page_image(path):
    raw = subprocess.check_output(
        ["pdftoppm", "-scale-to", "1740", "-singlefile", "-png", str(path)]
    )
    return base64.b64encode(raw).decode("ascii")


def editions():
    from .phrase_roundtrip import HERE, MODES, SCORE, seal

    file = HERE / "results.json"
    if not file.exists():
        raise FileNotFoundError("Run scripts.phrase_roundtrip before requesting the editions")
    report = json.loads(file.read_text())
    if report["seal"] != seal() or sha(SCORE / "score.musicxml") != report["score"]:
        raise ValueError("Stale round trip")
    result = {"original": page_image(SCORE / "score.pdf")}
    for mode in MODES:
        layers = []
        for player in ARMS:
            dest = HERE / mode / player
            row = report["table"][mode][player]
            if json.loads((dest / "audit.json").read_text())["pages"] != 1:
                raise ValueError("The score viewer needs single-page editions")
            layers.append(
                {
                    "score": page_image(dest / "score.pdf"),
                    "attacks": row["scheduled"]["player"]["f1"],
                    "written": row["written"]["written"]["f1"],
                    "spelling": row["written"]["spelling"]["f1"],
                    "count": row["scheduled"]["player"]["correct"],
                }
            )
        result[mode] = layers
    return result


def piano_results():
    from .tuning_panel import DEST as piano

    report = json.loads((piano / "results.json").read_text())
    if report["seal"] != sha(piano / "seal.json"):
        raise ValueError("Changed piano estimates")
    item = report["totals"]["all-pretrained"]
    cards = {}
    for group in ("All works", "Bach", "Beethoven"):
        ids = [r["id"] for r in report["entries"] if group == "All works" or r["composer"] == group]
        cards[group] = {
            "values": [
                100 * sum(item["by_work"][arm][k] for k in ids) / len(ids)
                for arm in ("opposite", "fixed", "tuned")
            ],
            "wins": sum(item["paired"]["by_work"][k] > 0 for k in ids),
            "count": len(ids),
        }
    return cards


def main(include_editions=False, include_piano=False):
    report = json.loads((DEST / "report.json").read_text())
    for k, digest in report["audio"].items():
        if sha(DEST / (k + ".wav")) != digest:
            raise ValueError("Changed audio")
    tracks, seconds = media(DEST, ARMS)
    state = {
        "audio": tracks,
        "seconds": seconds,
        "melody": report["melody"],
        "joins": report["joins"],
        "versions": ["Piano", "Context", "Independent", "Phrase"],
        "choices": [
            "",
            "The original transition model follows pitch, timing and neighboring notes.",
            "The violinist draws a fresh gesture for each change of note.",
            "The previous gesture influences the next one until a break in the line.",
        ],
    }
    results = ROUND / "results.json"
    if results.exists():
        verify()
        summary = json.loads(results.read_text())
        if summary["seal"] != sha(ROUND / "seal.json"):
            raise ValueError("Stale results")
        state["bach"] = summary["overall"]
    if include_editions:
        state["editions"] = editions()
    if include_piano:
        if "bach" not in state:
            raise ValueError("Run the Bach synthesis study first")
        state["piano"] = piano_results()
    generate(DEST, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--editions",
        action="store_true",
        help="Embed the transcribed and original pages after the round trip",
    )
    parser.add_argument(
        "--piano", action="store_true", help="Include the independent piano tuning study"
    )
    args = parser.parse_args()
    main(args.editions, args.piano)
