"""Audit score-derived replay and the saved PCM likelihood independently."""

import json

import numpy as np
import soundfile as sf
from scipy.fft import rfft

from .audio import offsets, replay
from .observations import OUT


def check(i):
    folder = OUT / "mahler" / str(i)
    p = folder / "performance.npz"
    a = dict(np.load(p))
    post = dict(np.load(folder / "posterior.npz"))
    if "times" in a:
        ids = np.flatnonzero(post["chosen"] >= 0)
        gate = post["rows"][post["chosen"][ids], 9]
        a["deviation"] = offsets(a["notes"], a.pop("times"), a["grid"], gate)
        a.update(site_ids=ids, gate=gate)
        np.savez_compressed(p, **a)
    y, sr = replay(p)
    log = json.loads((folder / "search.json").read_text())
    gain = float(log["playback_gain"])
    delta = 0.0
    num = 0.0
    mag = 0.0
    den = 0.0
    with (
        sf.SoundFile(folder / "performance.flac") as ref,
        sf.SoundFile(f"data/mahler/{i}.mp3") as recording,
    ):
        assert sr == ref.samplerate == recording.samplerate and ref.frames == len(y)
        for t in range(0, len(y), 2048 * 256):
            row = y[t : t + 2048 * 256]
            cmp = ref.read(len(row), dtype="float32")
            x = recording.read(len(row), dtype="float32")
            delta = max(delta, float(np.max(abs(cmp - gain * row))))
            den += np.sum(x**2, dtype=float)
            num += np.sum((x - row) ** 2, dtype=float)

            def spectrum(q):
                return abs(
                    rfft(np.pad(q, ((0, (-len(q)) % 2048), (0, 0))).reshape(-1, 2048, 2), axis=1)
                )

            df = (spectrum(x) - spectrum(row)) ** 2
            mag += (2 * df.sum(dtype=float) - df[:, [0, -1]].sum(dtype=float)) / 2048
    print(i, delta, num / den, mag / den, log["pcm_after"][1:], flush=True)
    assert delta < 3.0e-7
    np.testing.assert_allclose([num / den, mag / den], log["pcm_after"][1:], rtol=2.0e-5)
    (folder / "verified.json").write_text(
        json.dumps(
            {
                "samples": len(y),
                "peak_replay_error": delta,
                "signal_energy": den,
                "squared_error": num,
                "fft_error": mag,
                "max_onset_offset": float(np.max(abs(a["deviation"][:, 0]))),
                "max_release_offset": float(np.max(abs(a["deviation"][:, 1]))),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    for i in "43125":
        check(i)
