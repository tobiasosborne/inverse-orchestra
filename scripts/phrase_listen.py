"""One fixed draw of each player, with a shared piano and an independent Bach chart."""

import json

from experiments.phrase.performance import ARMS

from .duet_data import sha
from .phrase_play import DEST
from .phrase_predict import ROUND, verify
from .transition_listen import generate, media


def main():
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
    generate(DEST, state)


if __name__ == "__main__":
    main()
