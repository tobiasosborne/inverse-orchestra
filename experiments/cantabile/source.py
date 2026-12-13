"""Access only the selected isolated vowel exercises from the CC BY 4.0 VocalSet release."""

import bisect
import hashlib
import io
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from experiments.provenance import begin_run, file_sha256, verify_run

HOME = Path("runs/cantabile")
INDEX = HOME / "catalogue/index.bin"
SIZE = 2077243579
FIRST = 2076682133
SHA = "e156fbb55169d8a21ac6e2346a51e0ecf4de3d2074469b24f3a6c325e77ddd44"
URL = "https://zenodo.org/records/1203819/files/VocalSet11.zip"
ROLES = {
    "S": ["f1", "f2", "f3", "f4", "f6", "f7", "f9"],
    "A": ["f5", "f8", "m9"],
    "T": ["m2", "m3", "m7", "m11"],
    "B": ["m1", "m4", "m5", "m6", "m8", "m10"],
}
PEOPLE = {person: role for role, rows in ROLES.items() for person in rows}
TEST = ("f2", "f8", "m3", "m5", "m10")
DEV = ("f3", "m2")
STYLES = {
    "long_tones": ("pp", "forte", "straight", "messa"),
    "scales": ("slow_piano", "slow_forte", "straight", "vibrato"),
}


def request(start, stop, path):
    n = stop - start
    if not 0 < n < 80000000:
        raise ValueError("Invalid archive byte range")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".partial")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "--range",
                f"{start}-{stop - 1}",
                "--max-filesize",
                str(n),
                URL,
                "-o",
                temp,
            ],
            check=True,
        )
        if temp.stat().st_size != n:
            raise OSError("Truncated download")
        temp.replace(path)
    if path.stat().st_size != n:
        raise OSError("Truncated archive slice")
    return path.read_bytes()


class Slice(io.RawIOBase):
    def __init__(self, index, extra=None):
        self.offset = 0
        self.ranges = [(FIRST, SIZE, index)]
        if extra is not None:
            self.ranges.append(extra)

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.offset = (0, self.offset, SIZE)[whence] + offset
        return self.offset

    def read(self, size=-1):
        a = self.offset
        b = SIZE if size < 0 else min(SIZE, a + size)
        for start, end, raw in self.ranges:
            if start <= a <= b <= end:
                self.offset = b
                return raw[a - start : b - start]
        raise OSError("Unrequested archive member")


def metadata(name):
    parts = name.split("/")
    if len(parts) != 5 or parts[0] != "FULL" or parts[3] not in STYLES.get(parts[2], ()):
        return None
    if not re.search(r"_[aeiou]\.wav$", name):
        return None
    singer = parts[1].replace("female", "f").replace("male", "m")
    return {
        "singer": singer,
        "role": PEOPLE[singer],
        "exercise": parts[2],
        "style": parts[3],
        "vowel": name[-5],
        "entry": name,
    }


def ranges(index, held):
    """Merge contiguous ZIP members inside the split and never read across a gap."""
    groups = []
    with ZipFile(Slice(index)) as z:
        offsets = sorted(f.header_offset for f in z.infolist()) + [FIRST]
        for f in sorted(z.infolist(), key=lambda f: f.header_offset):
            row = metadata(f.filename)
            if not row or (row["singer"] in TEST) != held:
                continue
            start = f.header_offset
            end = offsets[bisect.bisect_right(offsets, start)]
            if groups and groups[-1][1] == start:
                groups[-1][1] = end
                groups[-1][2].append(row)
            else:
                groups.append([start, end, [row]])
    if sum(len(g[2]) for g in groups) != (250 if held else 739):
        raise ValueError("Unexpected release layout")
    return groups


def acquire(folder, held, *, prediction=None):
    if held and not prediction:
        raise ValueError("An independent prediction seal is required")
    index = request(FIRST, SIZE, INDEX)
    if file_sha256(INDEX) != SHA:
        raise ValueError("Different archive index")
    groups = ranges(index, held)
    destination = folder / "wav"
    manifest = folder / "index.json"
    frozen = begin_run(
        Path.cwd(),
        folder,
        inputs=[Path(__file__), INDEX, "benchmarks/cantabile.md"],
        outputs=[manifest],
        output_dirs=[destination],
        settings={"url": URL, "held": held, "prediction": prediction},
    )
    destination.mkdir()

    def transfer(group):
        a, b, selected = group
        raw = request(a, b, HOME / "archive" / f"{a}-{b}.bin")
        with ZipFile(Slice(index, (a, b, raw))) as z:
            for r in selected:
                content = z.read(r["entry"])
                digest = hashlib.sha256(content).hexdigest()
                r["sha256"] = digest
                name = hashlib.sha256(r["entry"].encode()).hexdigest()[:16] + ".wav"
                r["path"] = name
                with (destination / name).open("xb") as f:
                    f.write(content)
        return selected

    records = []
    with ThreadPoolExecutor(4) as pool:
        for i, chunk in enumerate(pool.map(transfer, groups)):
            records.extend(chunk)
            print(i + 1, len(groups), len(records), flush=True)
    records.sort(key=lambda r: r["entry"])
    with manifest.open("x") as f:
        json.dump(records, f, indent=2, sort_keys=True)
    seal = frozen.seal()
    verify_run(Path.cwd(), folder, seal)
    print("Recordings", len(records), "distinct", len({r["sha256"] for r in records}), "seal", seal)
    return seal
