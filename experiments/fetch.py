"""Reproduce the two optional research downloads locally, without system installs."""

import argparse
import hashlib
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.fetch import download

FLUID = Path("data/fonts/unpacked/usr/share/sounds/sf2/FluidR3_GM.sf2")
TIM = Path("/usr/share/sounds/sf2/TimGM6mb.sf2")
PH = Path("data/phenicx")


def font():
    if FLUID.exists():
        return
    f = download(
        "https://archive.ubuntu.com/ubuntu/pool/universe/f/fluid-soundfont/fluid-soundfont-gm_3.1-5.3_all.deb",
        "data/fonts/fluid.deb",
    )
    if (
        hashlib.sha256(f.read_bytes()).hexdigest()
        != "eadee8a07697a15789c16c542b355cdf5bc01f97f7c19d1ac8ae237c7d73fce4"
    ):
        raise ValueError("Check FluidR3 download")
    subprocess.run(["dpkg-deb", "-x", f, "data/fonts/unpacked"], check=True)


def phenicx():
    PH.mkdir(exist_ok=True, parents=True)
    full = PH / "PHENICX.zip"
    url = "https://zenodo.org/records/1289821/files/PHENICX-Anechoic_1.zip?download=1"
    size = 736199301

    def fetch(i):
        return download(url, PH / f"p{i:02}.part", span=(size * i // 12, size * (i + 1) // 12))

    if not full.exists() or full.stat().st_size != size:
        with ThreadPoolExecutor(5) as pool, full.open("wb") as file:
            for part in pool.map(fetch, range(12)):
                file.write(part.read_bytes())
    with full.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != "9ba83a1beef6cb44ec7c7b96853263a9":
            raise ValueError("Check PHENICX archive")
    with zipfile.ZipFile(full) as z:
        z.extractall(PH)
    for i in range(12):
        (PH / f"p{i:02}.part").unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phenicx", action="store_true")
    args = p.parse_args()
    font()
    if args.phenicx:
        phenicx()
