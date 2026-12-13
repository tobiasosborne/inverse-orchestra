"""Pack only the synthetic listening takes, new score and controls for local use."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .acoustics_common import OUT, ROOT, config, finish, freeze, verified

NOTES = """Crossing Light
A listening comparison from Inverse Orchestra

Extract this directory and open listen/index.html in your browser.
The 14 performances of Crossing Light are synthesized from the same
original score. The concert profile was learned on short passages of
a recording. No concert audio or external score is in this package.

score/ledger.json is the input to the renderer. The MusicXML and
MIDI are editable copies checked against the note ledger. The two
profile files store only static settings. The instrument bank stays
separate. See docs/research/library.md in the repository for the
University of Iowa sample credits and bank build instructions.

To render again, place the extracted directory under local/ in the
repository and run from its root, with the bank in runs/library/

python -m scripts.acoustics_play local/CrossingLight/profiles/studio-a.json --score local/CrossingLight/score/ledger.json --dest outputs/acoustics/replayed

Use concert.json in place of studio-a.json for the second fit. The
listening files have one peak adjustment per comparison group. The
renderer outputs floating-point audio without that final adjustment.
For the method and limitations see docs/research/acoustics.md.
"""


def build(play, play_seal, listen, listen_seal, fit, recording, dest):
    checked = verified(listen, listen_seal)
    verified(play, play_seal)
    files = {
        "score/ledger.json": play / "files/ledger.json",
        "score/crossing-light.musicxml": play / "files/concert.musicxml",
        "score/crossing-light.mid": play / "files/score.mid",
        "profiles/studio-a.json": fit / "files/A/joint.json",
        "profiles/concert.json": recording / "files/concert/joint.json",
    }
    gallery = listen / "files"
    groups = json.loads((gallery / "comparison.json").read_text())
    for name in ("index.html", "comparison.json"):
        files["listen/" + name] = gallery / name
    for group in groups:
        for track in group["takes"]:
            name = track["file"]
            if (
                Path(name).name != name
                or not name.endswith(".wav")
                or str(gallery / name) not in checked
            ):
                raise ValueError("Unexpected synthetic take")
            files["listen/" + name] = gallery / name
    run = freeze(
        dest,
        [play / "seal.json", listen / "seal.json", *files.values()],
        ["CrossingLight.zip"],
        scripts=["pack"],
        settings={"play": play_seal, "listen": listen_seal},
    )
    folder = dest / "files"
    folder.mkdir()
    path = folder / "CrossingLight.zip"
    members = {key: value.read_bytes() for key, value in files.items()}
    members["START-HERE.txt"] = NOTES.encode()
    members["performance.json"] = (
        json.dumps(config().to_dict(), indent=2, sort_keys=True).encode() + b"\n"
    )
    members["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(raw).hexdigest()}  {name}\n" for name, raw in sorted(members.items())
    ).encode()
    with ZipFile(path, "x") as archive:
        for name, raw in sorted(members.items()):
            entry = ZipInfo("CrossingLight/" + name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, raw, compress_type=ZIP_DEFLATED, compresslevel=2)
    with ZipFile(path) as archive:
        if archive.testzip() is not None or any(
            archive.read("CrossingLight/" + n) != v for n, v in members.items()
        ):
            raise ValueError("Package content mismatch")
    finish(dest, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("play_seal")
    parser.add_argument("listen_seal")
    parser.add_argument("--play", type=Path, default=OUT / "play")
    parser.add_argument("--listen", type=Path, default=OUT / "listen")
    parser.add_argument("--fit", type=Path, default=ROOT / "fit")
    parser.add_argument("--recording", type=Path, default=ROOT / "recording-fit")
    parser.add_argument("--dest", type=Path, default=OUT / "package")
    args = parser.parse_args()
    build(
        args.play,
        args.play_seal,
        args.listen,
        args.listen_seal,
        args.fit,
        args.recording,
        args.dest,
    )
