"""Make one portable research listening guide, with no external media requests."""

import argparse
import base64
import hashlib
import io
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf

SOURCE = Path("docs/field-guide.html")
MARK = '<script id="media" type="application/json">{}</script>'
TARGET = Path("outputs/guide/Inverse-Orchestra.html")


def embed(item):
    return base64.b64encode(item).decode("ascii")


def take(name, source, begin=0, seconds=None):
    """Match average signal power for auditions, check peak and duration after encoding."""
    with sf.SoundFile(source) as s:
        rate = s.samplerate
        s.seek(round(rate * begin))
        x = s.read(-1 if seconds is None else round(rate * seconds), always_2d=True)
    if seconds is not None and len(x) != round(rate * seconds):
        raise ValueError(f"Truncated input for {name}")
    if not np.isfinite(x).all() or len(x) < rate or np.max(abs(x)) == 0:
        raise ValueError(f"No usable sound for {name}")
    fade = np.linspace(0, 1, round(0.012 * rate))[:, None]
    x[: len(fade)] *= fade
    x[-len(fade) :] *= fade[::-1]
    x *= min(0.078 / np.sqrt(np.mean(x * x)), 0.82 / np.max(abs(x)))
    payload = io.BytesIO()
    sf.write(payload, x, rate, format="MP3", subtype="MPEG_LAYER_III", compression_level=0.24)
    raw = payload.getvalue()
    y, sr = sf.read(io.BytesIO(raw), always_2d=True)
    if (
        sr != rate
        or x.shape != y.shape
        or not np.isfinite(y).all()
        or np.max(abs(y)) >= 1
        or np.sum((y - x) ** 2) > 0.15 * np.sum(x**2)
    ):
        raise ValueError(f"The decoded audio lost timing or level fidelity for {name}")
    profile = np.array([np.max(abs(a)) for a in np.array_split(y, 220)])
    return {
        "name": name,
        "seconds": len(y) / sr,
        "peaks": (100 * np.sqrt(profile / profile.max())).round().astype(int).tolist(),
        "bytes": embed(raw),
    }


def listening(root):
    output = root / "outputs"
    solo = output / "solo/performance"
    bow = output / "bow/transitions/night-ferry"
    lantern = output / "visiting/lantern"
    tern = output / "play-midi/the-tern"
    study = output / "tern/study"
    example = (output / "andante-example/index.html").read_text(encoding="utf-8")
    match = re.search(
        r'<script id="example-data" type="application/json">(.*?)</script>', example, re.DOTALL
    )
    bass = json.loads(match[1])
    if (bass["selection"]["first"], bass["pulse"]) != (54, [[0, 6, 9], [0, 4, 8]]):
        raise ValueError("Different Andante selection")
    recordings = {
        "oboe": [
            take(n, solo / (k + ".wav"))
            for n, k in (
                ("Recording", "original"),
                ("Player model", "player"),
                ("Fitted harmonics", "harmonics"),
            )
        ],
        "bow": [
            take(n, bow / (k + ".wav"), 33.25, 8.5)
            for n, k in (
                ("Earlier player", "original"),
                ("Common join", "common"),
                ("Contextual join", "context"),
            )
        ],
        "lantern": [
            take(n, lantern / k / "ensemble.wav", 1, 22)
            for n, k in (("Neutral", "neutral"), ("Amsterdam", "amsterdam"), ("DuPage", "dupage"))
        ],
        "andante": [
            take(n, io.BytesIO(base64.b64decode(bass["wave"][k], validate=True)))
            for n, k in (
                ("Concert", "concert"),
                ("Earlier", "original"),
                ("Revised", "both"),
                ("Bass before", "bass-original"),
                ("Bass after", "bass-both"),
            )
        ],
        "tern": [
            take(n, tern / k / "ensemble.wav")
            for n, k in (
                ("Neutral", "neutral"),
                ("Amsterdam", "amsterdam"),
                ("DuPage", "dupage"),
                ("Procedural", "procedural"),
            )
        ],
        "returned": [
            take("Input", tern / "neutral/ensemble.wav", 0, 17),
            take("Original reader", study / "single/readback/mix.wav", 0, 17),
            take("Student", study / "pooled/readback/mix.wav", 0, 17),
        ],
    }
    for key, clips in recordings.items():
        if len({c["seconds"] for c in clips}) != 1:
            raise ValueError(f"Cannot switch takes at the same time within {key}")
    sheets = {
        "mahler": output / "andante-desk/pages/amsterdam-both/page-04.png",
        **{name: study / f"desk/pages/{name}/page-1.png" for name in ("single", "pooled")},
    }
    pages = {key: path.read_bytes() for key, path in sheets.items()}
    if not all(b.startswith(b"\x89PNG\r\n\x1a\n") for b in pages.values()):
        raise ValueError("Invalid study page")
    return {"sound": recordings, "sheets": {k: embed(v) for k, v in pages.items()}}


def build(root, output):
    root = root.resolve()
    target = root / output
    if (
        not target.resolve().is_relative_to(root / "outputs")
        or target.suffix.lower() != ".html"
        or target.is_symlink()
    ):
        raise ValueError("Keep the media edition under local outputs")
    source = (root / SOURCE).read_text(encoding="utf-8")
    if source.count(MARK) != 1:
        raise ValueError("Expected exactly one media placeholder")
    bundle = json.dumps(listening(root), separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    html = source.replace(MARK, MARK.replace("{}", bundle))
    if target.exists():
        with target.open("rb") as f:
            if b"<!-- Inverse Orchestra field guide." not in f.read(200):
                raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(html.encode("utf-8"))
            f.close()
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    print(target, target.stat().st_size, "bytes", hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=TARGET)
    build(Path.cwd(), p.parse_args().out)
