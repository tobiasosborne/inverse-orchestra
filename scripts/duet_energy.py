"""Cache note-wise spectral evidence without reading any performance annotation."""

import argparse
import json
import time

import numpy as np
import torch

from experiments.duet.auditory import measured
from experiments.duet.separate import Splitter, separate

from .duet_data import AUDIO, ROOT, rows, sha
from .duet_listen import MODEL
from .duet_train import source

ENERGY = ROOT / "energy"


def run(roles):
    torch.set_num_threads(3)
    start = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Splitter()
    version = sha(MODEL)
    if json.loads(MODEL.with_name("fit.json").read_text())["sha256"] != version:
        raise ValueError("Separator mismatch")
    net.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    net.to(device).eval()
    ENERGY.mkdir(exist_ok=True, parents=True)
    for role in roles:
        for i, r in enumerate(rows(role)):
            key = r["sha256"]
            wav = AUDIO / (key + ".wav")
            if sha(wav) != key:
                raise ValueError("Wrong audio")
            path = ENERGY / (key + ".npz")
            if not path.exists():
                y = separate(net, source(wav))
                tmp = path.with_suffix(".pending.npz")
                np.savez_compressed(tmp, model=version, sha256=key, levels=measured(y))
                tmp.replace(path)
            with np.load(path) as a:
                if str(a["model"]) != version or str(a["sha256"]) != key:
                    raise ValueError("Stale measurement")
            print(role, i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=("train", "dev", "test"))
    run(parser.parse_args().roles)
