"""Cache anonymous multi-view note evidence on the 80 real BSED performances or local audio."""

import argparse
import subprocess
import time
from pathlib import Path

from experiments.sections.views import Views


def bsed():
    folder = Path("data/bsed/BSED_1.0/02_Audio/wav_44100_440Hz")
    paths = sorted(folder.glob("BSED-??_[1234]_*.wav"))
    if len(paths) != 80:
        raise ValueError("Expected 80 real performances")
    return paths


def run(paths):
    from orchestra.listen import Listener

    subprocess.run(["sha256sum", "-c", "--quiet", "scripts/models.sha256"], check=True)
    views = Views()
    listener = Listener()
    start = time.monotonic()
    for i, wav in enumerate(paths, 1):
        key = views.observe(wav, listener)
        print("Observed", i, len(paths), key, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bsed", action="store_true")
    p.add_argument("files", type=Path, nargs="*")
    args = p.parse_args()
    if not args.bsed and not args.files:
        p.error("Supply audio or --bsed")
    run((bsed() if args.bsed else []) + args.files)
