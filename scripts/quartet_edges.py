"""Populate the original string decoder's onset-context cache with one listener."""

import time

import numpy as np

from orchestra.listen import Listener, retune
from strings.audio import SR, Spectra

from .quartet_data import FEATURES, audio, items


def main():
    start = time.monotonic()
    model = None
    for role in ("dev", "train", "test"):
        for i, r in enumerate(items(role)):
            key = r["sha256"]
            dest = FEATURES / (key + "-edge.npz")
            if dest.exists():
                continue
            with np.load(FEATURES / (key + ".npz")) as f:
                if str(f["sha256"]) != key:
                    raise ValueError("Cache mismatch")
                first = float(f["meta"][f["repair"] > 0, 0].min())
                env = f["env"]
                if first < 0.25 or env[: round(first * 50)].mean() < 0.1 * np.median(env):
                    continue
                spec = Spectra(audio(r), f["tuning"][0])
            if model is None:
                model = Listener()
            x = np.pad(spec.samples, (SR, SR))
            raw = model.pitched(x, retune.ratio(x))
            raw["meta"][:, :2] -= 1
            tmp = dest.with_suffix(".pending.npz")
            np.savez_compressed(tmp, **raw, sha256=key)
            tmp.replace(dest)
            print("Edge cache", role, i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
