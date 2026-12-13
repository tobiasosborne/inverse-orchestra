"""Fit isolated CC0 tones. Never open the held recordings during training."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.colours.learn import BASE, fit
from experiments.colours.material import MANIFEST, ROOT, acquire, audio, recordings
from experiments.provenance import begin_run, file_sha256

BANK = ROOT / "bank"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BANK)
    args = parser.parse_args()
    rows = recordings(True)
    with ThreadPoolExecutor(4) as pool:
        media = list(pool.map(acquire, rows))
    files = [
        MANIFEST,
        BASE,
        Path(__file__),
        "benchmarks/colours.md",
        *Path("experiments/library").glob("*.py"),
        *(Path("experiments/colours") / (k + ".py") for k in ("material", "modal", "learn")),
        *media,
    ]
    outputs = [args.bank / f for f in ("pitched.npz", "drums.npz")]
    frozen = begin_run(
        Path.cwd(),
        args.bank,
        inputs=files,
        outputs=outputs,
        settings={"training_clips": len(rows), "manifest": file_sha256(MANIFEST)},
    )
    fit([(r, audio(r)) for r in rows], args.bank)
    for path in outputs:
        print(path, file_sha256(path), flush=True)
    print("seal", frozen.seal())


if __name__ == "__main__":
    main()
