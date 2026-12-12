"""Lock MusicNet audio, then run fixed KRAISLER detectors on anonymous waveforms."""

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import wavfile

from .duet_data import ROOT as FIT
from .duet_data import dump, rows, sha
from .fetch import download

ROOT = Path("runs/external-duet")
OUT = Path("outputs/external-duet/round-1")
CATALOGUE = "https://zenodo.org/records/5120004/files/musicnet_metadata.csv?download=1"
REVISION = "15078b3037afe83bdcacb9cea14232e4debffd2b"
MIRROR = f"https://huggingface.co/datasets/DreamyWanderer/MusicNet/resolve/{REVISION}/data"
METADATA = "1308d938bafb594e3b0471f2bdda3630da352f881857f265f92114cf398de7ca"
# SHA-256 of concatenated binary prefix digests in recording ID order.
PREFIXES = "b9c510aa6f6f6223f2158e209cfdc52fff41e8758dad7090445b70caf8a2da01"
SR, SECONDS = 44100, 40
METHODS = ("grouped", "direct", "separated", "fusion")


def catalogue():
    path = ROOT / "musicnet.csv"
    if sha(path) != METADATA:
        raise ValueError("Unexpected MusicNet catalogue")
    with path.open() as f:
        return {
            r["id"]: {"work": r["catalog_name"], "movement": int(r["movement"].split(".")[0])}
            for r in csv.DictReader(f)
            if r["ensemble"] == "Accompanied Violin"
        }


def url(recording):
    partition = "test" if recording == "2628" else "train"
    return f"{MIRROR}/{partition}/{recording}"


def waveform(prefix):
    """Preserve float samples exactly with a deterministic, metadata-free header."""
    audio, rate = sf.read(prefix, frames=SR * SECONDS, dtype="float32")
    if rate != SR or audio.shape != (SR * SECONDS,) or not np.isfinite(audio).all():
        raise ValueError(f"Invalid mono prefix {prefix}")
    stream = io.BytesIO()
    wavfile.write(stream, SR, audio)
    return stream.getvalue()


def panel(prepare=False):
    if prepare:
        download(CATALOGUE, ROOT / "musicnet.csv")
    ids = sorted(catalogue())
    prefixes = {k: ROOT / "prefixes" / (k + ".prefix") for k in ids}
    if prepare:

        def get(k):
            download(url(k) + ".wav", prefixes[k], span=(0, SR * SECONDS * 4 + 65536))

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(get, ids))
    raw = {k: sha(f) for k, f in prefixes.items()}
    if hashlib.sha256(b"".join(bytes.fromhex(h) for h in raw.values())).hexdigest() != PREFIXES:
        raise ValueError("MusicNet audio prefixes changed")
    result = {}
    for k, prefix in prefixes.items():
        data = waveform(prefix)
        key = hashlib.sha256(data).hexdigest()
        wav = ROOT / "audio" / (key + ".wav")
        if prepare and not wav.exists():
            wav.parent.mkdir(parents=True, exist_ok=True)
            wav.write_bytes(data)
        if sha(wav) != key or key in result:
            raise ValueError("Changed or repeated audio")
        result[key] = {"id": k, "prefix": raw[k]}
    return result


def models():
    train = rows("train")
    keys = [r["sha256"] for r in train]
    names = {f"{r['id']}_{part}_{r['room']}.wav" for r in train for part in ("PF", "VN")}
    result = {}
    for name in ("direct", "fusion", "separator"):
        if name == "separator":
            file, record = FIT / "separator/splitter.pt", FIT / "separator/fit.json"
        else:
            file, record = FIT / (name + ".joblib"), FIT / (name + ".json")
        fit = json.loads(record.read_text())
        ok = set(fit["inputs"]) == names if name == "separator" else fit["inputs"] == keys
        if not ok or sha(file) != fit["sha256"]:
            raise ValueError("Missing or stale KRAISLER fit")
        result[name] = {"sha256": fit["sha256"], "fit": sha(record)}
    return result


def manifest():
    from .duet_round import FILES

    files = FILES + [
        "benchmarks/external-duet.md",
        "scripts/external_duet.py",
        "scripts/fetch.py",
        "requirements.txt",
    ]
    subprocess.run(["sha256sum", "--quiet", "-c", "scripts/models.sha256"], check=True)
    return {
        "panel": panel(),
        "metadata": METADATA,
        "revision": REVISION,
        "code": {f: sha(Path(f)) for f in files},
        "models": models(),
    }


def predict(wav, mixture, other):
    """Use exactly the grouped, direct, separated and Fusion arms of the duet experiment."""
    from experiments.duet.auditory import measured
    from experiments.duet.events import evidence, grouped, simple
    from experiments.duet.fusion import decode
    from experiments.duet.separate import separate

    from .duet_round import model
    from .duet_train import source

    def classify(name, *views):
        x, candidates = evidence(*views)
        return decode(candidates, [m.estimate(x) for m in model(name)])

    features = ROOT / "features" / (wav.stem + ".npz")
    mixture.extract(wav, features)
    with np.load(features) as data:
        if str(data["sha256"]) != wav.stem:
            raise ValueError("Unexpected mixture")
        mix = dict(data)
    yield "grouped", grouped(mix)
    yield "direct", classify("direct", mix)
    x = source(wav)
    stems = separate(other.model, x)
    np.testing.assert_allclose(stems.sum(0), x, atol=2e-6)
    parts = {
        label + "_" + k: v
        for label, y in zip(("pf", "vn"), stems, strict=True)
        for k, v in other.notes(y).items()
    }
    yield "separated", simple(mix, parts)["separated"]
    levels = measured(stems)
    yield "fusion", classify("fusion", mix, parts, levels)
    # Preserve the frozen source evidence for subsequent development experiments.
    cache = ROOT / "sources" / (wav.stem + ".npz")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, sha256=wav.stem, model=other.id, levels=levels, **parts)


def run():
    from orchestra.listen import Listener as Mixture

    from .duet_listen import Listener

    if OUT.exists() or (ROOT / "grading").exists():
        raise FileExistsError("Preserving the first attempt")
    os.environ["DETTATO_WEIGHTS"] = str(Path("weights").resolve())
    frozen = manifest()
    dump(OUT / "freeze.json", frozen)
    start = time.monotonic()
    mix, other = Mixture(), Listener()
    files, failed = {}, {}
    dest = OUT / "predictions"
    dest.mkdir()
    for key in sorted(frozen["panel"]):
        wav = ROOT / "audio" / (key + ".wav")
        events = {}
        try:
            for name, result in predict(wav, mix, other):
                events[name] = result
        except Exception as exc:  # noqa: BLE001 - keep all completed arms and mark missing arms
            failed[key] = {"error": repr(exc), "missing": sorted(set(METHODS) - events.keys())}
            print(key, failed[key], flush=True)
        path = dest / (key + ".npz")
        with path.open("xb") as file:
            np.savez_compressed(
                file, sha256=key, **{m: events.get(m, np.empty((0, 4))) for m in METHODS}
            )
        files[key] = sha(path)
        print(len(files), key[:10], round(time.monotonic() - start, 1), flush=True)
    elapsed = time.monotonic() - start
    if frozen != manifest():
        raise ValueError("Inputs changed during inference")
    seal = {
        "freeze": sha(OUT / "freeze.json"),
        "files": files,
        "failed": failed,
        "device": mix.device,
        "seconds": elapsed,
    }
    dump(OUT / "seal.json", seal)
    print("Predictions", sha(OUT / "seal.json"))


def verify():
    seal = json.loads((OUT / "seal.json").read_text())
    freeze = OUT / "freeze.json"
    frozen = json.loads(freeze.read_text())
    if sha(freeze) != seal["freeze"] or frozen != manifest():
        raise ValueError("Inputs changed")
    if seal["files"].keys() != frozen["panel"].keys():
        raise ValueError("Incomplete panel")
    for key, digest in seal["files"].items():
        file = OUT / "predictions" / (key + ".npz")
        if sha(file) != digest:
            raise ValueError("Predictions changed")
        with np.load(file) as z:
            if str(z["sha256"]) != key or set(METHODS) - set(z):
                raise ValueError("Incomplete prediction")
    return frozen["panel"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "predict", "verify"])
    step = parser.parse_args().step
    if step == "prepare":
        print(len(panel(prepare=True)), "validated excerpts")
    elif step == "predict":
        run()
    else:
        print(len(verify()), "sealed excerpts")
