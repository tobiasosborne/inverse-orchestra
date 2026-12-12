"""Audit the delivered files, including full-movement frequency error."""

import json
import subprocess

import numpy as np
import soundfile as sf
from scipy import fft

from .analysis import OUT


def check(i):
    folder = OUT / i
    x, sr = sf.read(f"data/mahler/{i}.mp3", always_2d=True, dtype="float32")
    y, rate = sf.read(folder / "console.wav", always_2d=True, dtype="float32")
    assert sr == rate == 48000 and x.shape == y.shape
    assert np.isfinite(y).all()
    energy = np.sum(x * x, dtype=np.float64)
    e = np.sum((y - x) ** 2, dtype=np.float64)
    size = 1 << (len(x) - 1).bit_length()
    f = 0.0
    for ch in range(2):
        a = np.abs(fft.rfft(x[:, ch], size))
        b = np.abs(fft.rfft(y[:, ch], size))
        q = (a - b) ** 2
        f += (2 * q.sum(dtype=np.float64) - float(q[0]) - float(q[-1])) / size
        del a, b, q
    log = json.loads((folder / "concert.json").read_text())
    np.testing.assert_allclose(
        [e / energy, f / energy], log["losses"][log["fractions"].index(log["wet"])], atol=2.0e-6
    )
    with sf.SoundFile(folder / "reconstruction.flac") as flac:
        assert flac.frames == len(x) and flac.samplerate == sr and flac.subtype == "PCM_24"
        peak = 0.0
        for block in flac.blocks(blocksize=524288, dtype="float32"):
            peak = max(peak, float(np.max(abs(block))))
        assert 0 < peak < 0.90
    print(i, len(x), e / energy, f / energy, peak, flush=True)
    return {"frames": len(x), "energy": energy, "error": e, "fft_error": f, "flac_peak": peak}


def main():
    audit = [check(i) for i in "12345"]
    n = sum(a["frames"] for a in audit)
    energy = sum(a["energy"] for a in audit)
    result = {
        "tracks": audit,
        "frames": n,
        "time_nmse": sum(a["error"] for a in audit) / energy,
        "fft_nmse": sum(a["fft_error"] for a in audit) / energy,
    }
    assert n == 243216000
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "chapter=start_time:format=duration",
                "-of",
                "json",
                OUT / "Mahler-II-synthetic.mp3",
            ]
        )
    )
    assert len(info["chapters"]) == 5 and abs(float(info["format"]["duration"]) - n / 48000) < 0.1
    result["mp3"] = info
    (OUT / "audit.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    main()
