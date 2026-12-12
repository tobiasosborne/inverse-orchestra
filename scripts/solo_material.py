"""Fetch only the oboe tracks, song catalogue and labels in the listening study."""

import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.adaptation import digest

from .fetch import download

URL = "https://zenodo.org/records/15463260/files/01_AudioAndAnnotations.zip?download=1"
SIZE = 1157900369
START = SIZE - 800000
DIRECTORY_HASH = "a3c86e81443b16bd3072fbd78e6baefeb4d3f23923d750c2892f2e85d158a56f"


def member(info, root):
    name = Path(info.filename)
    if name.is_absolute() or ".." in name.parts or name.parts[0] != "01_AudioAndAnnotations":
        raise ValueError("Invalid archive path")
    path = root / name
    if path.exists():
        data = path.read_bytes()
    else:
        pos = START + info.header_offset
        tmp = path.with_suffix(path.suffix + ".range")
        block = download(URL, tmp, span=(pos, pos + info.compress_size + 256)).read_bytes()
        n, m = struct.unpack_from("<HH", block, 26)
        if block[:4] != b"PK\x03\x04" or block[30 : 30 + n].decode() != info.filename:
            raise ValueError("Invalid archive member")
        begin = 30 + n + m
        data = block[begin : begin + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Unsupported compression")
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(f"Bad checksum {name}")
    if not path.exists():
        path.write_bytes(data)
        tmp.unlink()


def fetch(root=Path("runs/candidate")):
    directory = download(URL, root / "cbdir.zip", span=(START, SIZE))
    if digest(directory) != DIRECTORY_HASH:
        raise ValueError("Unexpected archive directory")
    with zipfile.ZipFile(directory) as z:
        selected = [
            info
            for info in z.infolist()
            if info.filename.endswith(
                (
                    "/tracks_normalized/01_ob.wav",
                    "/annotations/01_ob_notes.csv",
                    ".musicxml",
                    "/metadata_songs.csv",
                )
            )
        ]
    if len(selected) != 31:
        raise ValueError("Expected three entries per song and a catalogue")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda info: member(info, root), selected))


if __name__ == "__main__":
    fetch()
