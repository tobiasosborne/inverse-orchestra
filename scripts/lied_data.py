"""Acquire only released Winterreise ZIP members, with no extraction by original filename."""

import bisect
import hashlib
import io
import json
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from experiments.provenance import begin_run, file_sha256, verify_run

HOME = Path("runs/lied")
INDEX = HOME / "catalogue/index.bin"
LEARN = HOME / "learn"
URL = "https://zenodo.org/records/10839767/files/Schubert_Winterreise_Dataset_v2-1.zip"
SIZE = 517380038
START = 517123998
INDEX_SHA = "04e6fbef76ad713326f99a2125476eee64eff7cfd96a2478c9b2129eb97719e8"
TRAIN = (1, 2, 4, 5, 8, 10, 12, 13, 14, 19, 20, 21, 24)
DEV = (9, 16, 17, 18)
TEST = (3, 6, 7, 11, 15, 22, 23)
TAKES = ("HU33", "SC06")


def request(start, end):
    size = end - start
    if not 0 < size < 80000000:
        raise ValueError("Invalid byte range")
    raw = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "5",
            "--range",
            f"{start}-{end - 1}",
            "--max-filesize",
            str(size),
            URL,
        ]
    )
    if len(raw) != size:
        raise ValueError("Incomplete byte range")
    return raw


def index():
    if not INDEX.exists():
        content = request(START, SIZE)
        if hashlib.sha256(content).hexdigest() != INDEX_SHA:
            raise ValueError("Different source release")
        INDEX.parent.mkdir(parents=True, exist_ok=True)
        with INDEX.open("xb") as f:
            f.write(content)
    if file_sha256(INDEX) != INDEX_SHA:
        raise ValueError("Invalid archive index")
    return INDEX.read_bytes()


class Member(io.RawIOBase):
    """Expose just the central directory and one requested entry to Python's ZIP reader."""

    def __init__(self, directory):
        self.offset = 0
        self.ranges = [(START, SIZE, directory)]

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, SIZE)[whence] + offset
        return self.offset

    def read(self, size=-1):
        a = self.offset
        b = SIZE if size < 0 else min(a + size, SIZE)
        for start, stop, data in self.ranges:
            if start <= a <= b <= stop:
                self.offset = b
                return data[a - start : b - start]
        raise OSError("Unreleased archive member")


def fetch(name):
    stream = Member(index())
    with ZipFile(stream) as z:
        offsets = sorted(f.header_offset for f in z.infolist()) + [START]
        a = z.getinfo(name).header_offset
        b = offsets[bisect.bisect_right(offsets, a)]
        stream.ranges.append((a, b, request(a, b)))
        return z.read(name)


def path(song, performer, audio):
    key = f"Schubert_D911-{song:02}_{performer}"
    return (
        f"01_RawData/audio_wav/{key}.wav" if audio else f"02_Annotations/ann_audio_note/{key}.csv"
    )


def acquire(folder, songs, audio):
    """Copy exact release bytes locally. Only hashes identify waveforms on disk."""
    suffix = "wav" if audio else "csv"
    root = folder / suffix
    root.mkdir(exist_ok=True, parents=True)

    def transfer(key):
        raw = fetch(path(*key, audio))
        digest = hashlib.sha256(raw).hexdigest()
        out = root / f"{digest}.{suffix}"
        with out.open("xb") as f:
            f.write(raw)
        print(suffix, digest, len(raw), flush=True)
        return key, digest

    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(transfer, [(n, p) for n in songs for p in TAKES]))


def write_index(folder, waves, labels):
    rows = [
        {"song": n, "performance": p, "wave": waves[n, p], "notes": labels[n, p]}
        for n, p in sorted(waves)
    ]
    with (folder / "pairs.json").open("x") as f:
        json.dump(rows, f, indent=2, sort_keys=True)


def associate(directory, songs):
    """Use published CRC/length to associate anonymous recordings only at grading."""
    by_crc = {}
    for file in directory.glob("*.wav"):
        content = file.read_bytes()
        if hashlib.sha256(content).hexdigest() != file.stem:
            raise ValueError("Wrong audio checksum")
        by_crc[len(content), zlib.crc32(content)] = file.stem
    with ZipFile(Member(index())) as z:
        result = {}
        for n in songs:
            for p in TAKES:
                info = z.getinfo(path(n, p, True))
                result[n, p] = by_crc[info.file_size, info.CRC]
    if len(set(result.values())) != len(result):
        raise ValueError("Duplicate recording")
    return result


def prepare():
    index()
    run = begin_run(
        Path.cwd(),
        LEARN,
        inputs=[Path(__file__), INDEX, "benchmarks/lied.md"],
        outputs=[LEARN / "pairs.json"],
        output_dirs=[LEARN / "wav", LEARN / "csv"],
        settings={"train": TRAIN, "development": DEV, "url": URL},
    )
    songs = TRAIN + DEV
    notes = acquire(LEARN, songs, False)
    waves = acquire(LEARN, songs, True)
    if associate(LEARN / "wav", songs) != waves:
        raise ValueError("Source association changed")
    write_index(LEARN, waves, notes)
    digest = run.seal()
    verify_run(Path.cwd(), LEARN, digest)
    print("Learning seal", digest, flush=True)


if __name__ == "__main__":
    prepare()
