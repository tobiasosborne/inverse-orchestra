"""Prepare the ten development recordings only. No test assets are requested."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from experiments.chamber.listening import Listening

from .chamber_data import DEVELOPMENT, ROOT, panels, reference_files, roster, waveform
from .duet_data import dump


def prepare(device):
    from orchestra.listen import Listener

    rows = panels()["dev"]
    subprocess.run(["sha256sum", "-c", "--quiet", "scripts/models.sha256"], check=True)
    file = ROOT / "dev.json"
    card = {r["files"][0]["sha256"]: list(roster(r)) for r in rows}
    if not file.exists():
        dump(file, card)
    if json.loads(file.read_text()) != card:
        raise ValueError("Unexpected local development instruments")

    def get(row):
        return waveform(row, acquire=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(get, rows))
    listener = Listening()
    network = None
    for row, path in zip(rows, paths, strict=True):
        expected = row["files"][0]["sha256"]
        if any(not listener.views.path(v, expected).exists() for v in listener.views.banks):
            if network is None:
                network = Listener(device)
            listener.views.observe(path, network)
        result = listener.read(path, expected)
        print(expected[:10], len(result["notes"]), "proposals", flush=True)
    for row in rows:
        reference_files(row, DEVELOPMENT, acquire=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"))
    args = p.parse_args()
    prepare(args.device)
