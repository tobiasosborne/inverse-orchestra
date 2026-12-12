"""Public inputs and pinned acoustic models. Run from the project root."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from pathlib import Path

REVISIONS = {
    "dettato": "a0d1e354d282c4ed458b83b287065587979b053e",
    "dettato-evidence": "5633f28ee330a48bc31bdd3f9f98bb1a71206141",
    "dettato-grouper": "5a94cea2329f53228d7bcf1fd6a9f8d9778cc75b",
    "dettato-drums": "97801f2328e32e4c87b12586aa81121f62cacacb",
}
DUPAGE = [
    "c515bf3271901554a2abc649beafe4ac",
    "b5c637c9e2561be014cefe6fbff207f3",
    "76a8273a81f64c6c132422fcafbab48a",
    "67c1f9fd801c8893bb098e4fe4343f19",
    "8238c07603a559722b2d123037cf5b0a",
]


def download(url, dest, digest=None, span=None):
    f = Path(dest)
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists() and (digest is None or md5(f.read_bytes()).hexdigest() == digest):
        return f
    tmp = f.with_suffix(f.suffix + ".tmp")
    opts = ["-r", f"{span[0]}-{span[1] - 1}"] if span else []
    subprocess.run(["curl", "-fsSL", "--retry", "5", *opts, url, "-o", tmp], check=True)
    if span and tmp.stat().st_size != span[1] - span[0]:
        raise OSError("Bad range response for " + url)
    if digest and md5(tmp.read_bytes()).hexdigest() != digest:
        raise OSError("Checksum failed for " + url)
    tmp.replace(f)
    print(f, flush=True)
    return f


def bsed():
    url = "https://zenodo.org/records/20344500/files/BSED.zip?download=1"
    f = Path("data/BSED.zip")
    f.parent.mkdir(exist_ok=True)
    size = 908879730
    if not f.exists() or f.stat().st_size != size:

        def get(i):
            return download(
                url, f"data/parts/{i:02}.part", span=(i * size // 16, (i + 1) * size // 16)
            )

        with ThreadPoolExecutor(5) as pool, f.open("wb") as out:
            for part in pool.map(get, range(16)):
                out.write(part.read_bytes())
    if md5(f.read_bytes()).hexdigest() != "9e9fa72d23031c0921eaa381793c14dc":
        raise OSError("Bad BSED.zip")
    subprocess.run(["unzip", "-qo", f, "-d", "data/bsed"], check=True)
    for i in range(16):
        Path(f"data/parts/{i:02}.part").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+", choices=["models", "mahler", "bsed"])
    args = parser.parse_args()
    if "models" in args.sets:
        for name, rev in REVISIONS.items():
            for fn in ["config.json", "model.safetensors"]:
                download(
                    f"https://huggingface.co/kobimusic/{name}/resolve/{rev}/{fn}",
                    f"weights/{name}/{fn}",
                )
        download(
            "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt",
            "weights/final0.ckpt",
        )
        subprocess.run(["sha256sum", "-c", "scripts/models.sha256"], check=True)
    if "mahler" in args.sets:
        for i, digest in enumerate(DUPAGE, 1):
            download(
                f"https://archive.org/download/dupageso-2004-05-22/dso-2004-05-22_{i}.mp3",
                f"data/mahler/{i}.mp3",
                digest,
            )
    if "bsed" in args.sets:
        bsed()
