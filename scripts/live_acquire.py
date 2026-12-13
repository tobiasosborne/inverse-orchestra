"""Freeze or acquire the fixed MusicNet panel in separate prediction and grading stages."""

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen

from experiments.provenance import (
    _atomic_file,
    _freeze,
    _root_path,
    begin_run,
    file_sha256,
    verify_run,
)

INVENTORY = Path("benchmarks/chamber-live-sources.json")
PROTOCOL = Path("benchmarks/chamber-live.md")
GRADE_SOURCES = tuple(
    Path("scripts") / f"{name}.py"
    for name in (
        "live_acquire",
        "live_grade",
        "live_grader",
        "live_midi",
        "beethoven_grade",
        "chamber_metrics",
        "chamber_reference",
    )
)
FORMAT = "chamber-live/1"
MODES = ("ungrouped", "withheld", "supplied")
ARMS = ("original", "ranked")
RECORDINGS = frozenset(str(i) for i in range(2075, 2084))
BLOCK = 1024 * 1024


def inventory(repo=None):
    repo = Path.cwd() if repo is None else Path(repo)
    panel = json.loads((repo / INVENTORY).read_bytes())
    rows = panel["recordings"]
    if (
        panel["format"] != "chamber-live-sources/1"
        or panel["sample_rate"] != 44100
        or panel["unordered_roster"] != [0, 1, 2, 3, 4]
        or len(rows) != len(RECORDINGS)
        or {r["id"] for r in rows} != RECORDINGS
    ):
        raise ValueError("Expected the nine frozen MusicNet wind-quintet movements")
    works = {r["work"] for r in rows}
    if len(works) != 3 or any(
        sorted(r["movement"] for r in rows if r["work"] == w) != [1, 2, 3] for w in works
    ):
        raise ValueError("Each of the three works must contain all movements")
    for r in rows:
        a, t = r["audio"], r["labels"]
        if (
            a["path"] != f"data/train/{r['id']}.wav"
            or t["path"] != f"data/train/{r['id']}.csv"
            or not re.fullmatch(r"[0-9a-f]{64}", a["sha256"])
            or not re.fullmatch(r"[0-9a-f]{40}", t["git_blob"])
            or min(a["bytes"], t["bytes"]) <= 0
        ):
            raise ValueError(f"Invalid pinned source object for recording {r['id']}")
    if len({r["audio"]["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate waveform digest in the live test panel")
    return panel


def _anonymous(panel, mode):
    return {
        r["audio"]["sha256"]: panel["unordered_roster"] if mode == "supplied" else None
        for r in panel["recordings"]
    }


def _expected(run, panel):
    for mode in MODES:
        yield run / "inputs" / f"{mode}.json"
    for r in panel["recordings"]:
        key = r["audio"]["sha256"]
        yield run / "inputs" / "audio" / f"{key}.wav"
        for mode in MODES:
            folder = run / "predictions" / key / mode
            for name in ("attacks", *ARMS):
                yield folder / f"{name}.json"


def freeze(repo, run, inputs, settings=None):
    """Reserve a new run before audio acquisition, freezing code and model digests."""
    repo = Path(repo).resolve(strict=True)
    run = _root_path(repo, run)
    panel = inventory(repo)
    inputs = tuple(inputs)
    if not inputs:
        raise ValueError(
            "Declare code and model files for both clocks and the shared detector and export"
        )
    recorded = dict(settings or {}) | {
        "protocol": FORMAT,
        "arms": list(ARMS),
        "roster_modes": list(MODES),
    }
    return begin_run(
        repo,
        run,
        inputs=(*inputs, INVENTORY, PROTOCOL, *GRADE_SOURCES),
        outputs=list(_expected(run, panel)),
        output_dirs=[run / "predictions"],
        settings=recorded,
    )


def _verified_freeze(repo, run, digest, panel):
    record = _freeze(repo, run, digest)
    expected = {_root_path(repo, p).relative_to(repo).as_posix() for p in _expected(run, panel)}
    if (
        record["settings"].get("protocol") != FORMAT
        or set(record["outputs"]) != expected
        or record["output_dirs"] != [(run / "predictions").relative_to(repo).as_posix()]
        or INVENTORY.as_posix() not in record["inputs"]
    ):
        raise ValueError("Freeze record does not declare the full nine-movement live protocol")
    return record


def _hash_for(record):
    if "sha256" in record:
        return hashlib.sha256(), record["sha256"]
    if "git_blob" in record:
        prefix = f"blob {record['bytes']}\0".encode()
        return hashlib.sha1(prefix, usedforsecurity=False), record["git_blob"]
    return hashlib.md5(usedforsecurity=False), record["md5"]


def _verify_stream(source, record, target=None):
    check, expected = _hash_for(record)
    size = 0
    for data in iter(lambda: source.read(BLOCK), b""):
        size += len(data)
        if size > record["bytes"]:
            raise ValueError("Downloaded more bytes than declared")
        check.update(data)
        if target is not None:
            target.write(data)
    if size != record["bytes"] or check.hexdigest() != expected:
        raise ValueError("Release file differs from its pinned size or digest")


def _fetch(url, dest, record):
    if dest.exists():
        with dest.open("rb") as current:
            _verify_stream(current, record)
        return
    with urlopen(url, timeout=60) as source, _atomic_file(dest) as target:
        _verify_stream(source, record, target)


def _mirror(panel, path):
    where = panel["mirror"]
    return f"https://huggingface.co/datasets/{where['repository']}/resolve/{where['revision']}/{quote(path)}"


def _record(path, value):
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Preserve the earlier record {path.name}")
    else:
        with _atomic_file(path) as file:
            file.write(data)


def acquire_audio(repo, run, freeze_digest):
    """Fetch only the signed input WAVs and publish the anonymous roster files."""
    import soundfile as sf

    repo = Path(repo).resolve(strict=True)
    run = _root_path(repo, run)
    panel = inventory(repo)
    _verified_freeze(repo, run, freeze_digest, panel)
    if (run / "grading").exists() or (run / "seal.json").exists():
        raise ValueError("Use the preserved inputs from the signed run")
    for row in panel["recordings"]:
        audio = row["audio"]
        path = _root_path(repo, run / "inputs" / "audio" / f"{audio['sha256']}.wav")
        _fetch(_mirror(panel, audio["path"]), path, audio)
        info = sf.info(path)
        if info.samplerate != panel["sample_rate"] or info.frames <= 0:
            raise ValueError("Input WAV cannot be used with the frozen sample-index convention")
    anonymous = {mode: _anonymous(panel, mode) for mode in MODES}
    for mode, value in anonymous.items():
        _record(_root_path(repo, run / "inputs" / f"{mode}.json"), value)
    return anonymous


def _arm_record(path, fixed_hash, output, repo, mode):
    result = json.loads(path.read_bytes())
    if result.get("attacks_sha256") != fixed_hash:
        raise ValueError(f"Clock arm uses a different acoustic attack ledger: {path.name}")
    if result.get("failure"):
        if result.get("musicxml"):
            raise ValueError("A failed reading must not name a successful MusicXML export")
    else:
        xml = _root_path(repo, path.parent / result["musicxml"])
        if not xml.is_relative_to(path.parent) or xml.suffix.lower() not in (
            ".musicxml",
            ".xml",
            ".mxl",
        ):
            raise ValueError("The clock result must name MusicXML in its prediction folder")
        parts = result.get("part_map")
        if xml.relative_to(repo).as_posix() not in output or not isinstance(parts, dict):
            raise ValueError("MusicXML and part identity must be included in the prediction seal")
        if mode == "ungrouped" and len(parts) != 1:
            raise ValueError("The successful ungrouped arm must declare one anonymous part")
    return result


def prediction_records(repo, run, seal_digest):
    """Verify both clock arms in all three modes and their shared attacks."""
    from .live_grader import read_attacks

    repo = Path(repo).resolve(strict=True)
    run = _root_path(repo, run)
    panel = inventory(repo)
    output = verify_run(repo, run, seal_digest)
    seal = json.loads((run / "seal.json").read_bytes())
    _verified_freeze(repo, run, seal["freeze"], panel)
    for mode in MODES:
        table = json.loads((run / "inputs" / f"{mode}.json").read_bytes())
        if table != _anonymous(panel, mode):
            raise ValueError("Anonymous panel or roster changed")
    result = {}
    for row in panel["recordings"]:
        key = row["audio"]["sha256"]
        wave = run / "inputs" / "audio" / f"{key}.wav"
        if output[wave.relative_to(repo).as_posix()] != key:
            raise ValueError("Sealed WAV bytes differ from the pinned waveform")
        modes = {}
        for mode in MODES:
            folder = run / "predictions" / key / mode
            attack = folder / "attacks.json"
            fixed = output[attack.relative_to(repo).as_posix()]
            events = read_attacks(attack)
            if mode == "ungrouped" and len({a.chair for a in events}) > 1:
                raise ValueError("Ungrouped attacks must share one anonymous chair")
            modes[mode] = {
                arm: _arm_record(folder / f"{arm}.json", fixed, output, repo, mode) for arm in ARMS
            }
        result[key] = modes
    return result


def acquire_references(repo, run, seal_digest):
    """Fetch aligned labels and the source MIDI archive only after verifying the prediction seal."""
    repo = Path(repo).resolve(strict=True)
    run = _root_path(repo, run)
    prediction_records(repo, run, seal_digest)
    panel = inventory(repo)
    grade = _root_path(repo, run / "grading")
    files = []
    for row in panel["recordings"]:
        annotation = row["labels"]
        path = _root_path(repo, grade / "alignment" / f"{row['id']}.csv")
        _fetch(_mirror(panel, annotation["path"]), path, annotation)
        files.append(path)
    archive = panel["reference_midi_archive"]
    path = _root_path(repo, grade / "musicnet_midis.tar.gz")
    _fetch(archive["url"], path, archive)
    files.append(path)
    result = {f.relative_to(grade).as_posix(): file_sha256(f) for f in files}
    _record(
        _root_path(repo, grade / "acquisition.json"),
        {"prediction_seal": seal_digest, "files": result},
    )
    return path


def midi_members(archive):
    """List MIDI member names without extracting any member."""
    with tarfile.open(archive, "r:gz") as tar:
        return tuple(
            sorted(
                m.name
                for m in tar.getmembers()
                if m.isfile() and PurePosixPath(m.name).suffix.lower() in (".mid", ".midi")
            )
        )


def select_midi(archive, members, dest):
    """Materialize just the independently identified source MIDI members."""
    if not members or not set(members) <= RECORDINGS or len(set(members.values())) != len(members):
        raise ValueError("Each MIDI assignment must identify a distinct selected movement")
    with tarfile.open(archive, "r:gz") as tar:
        selected = {}
        for key, name in members.items():
            path = PurePosixPath(name)
            matches = [m for m in tar.getmembers() if m.name == name]
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.suffix.lower() not in (".mid", ".midi")
                or len(matches) != 1
                or not matches[0].isfile()
                or not 0 < matches[0].size <= 2 * BLOCK
            ):
                raise ValueError(f"Unsafe or ambiguous source MIDI member for recording {key}")
            selected[key] = matches[0]
        for key, member in selected.items():
            output = dest / f"{key}.mid"
            with tar.extractfile(member) as source:
                raw = source.read()
            if len(raw) != member.size:
                raise ValueError("Incomplete selected score MIDI")
            if output.exists():
                if output.read_bytes() != raw:
                    raise ValueError(f"Preserve the selected MIDI for recording {key}")
            else:
                with _atomic_file(output) as target:
                    target.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="stage", required=True)
    for stage in ("audio", "references"):
        sub = command.add_parser(stage)
        sub.add_argument("run", type=Path)
        sub.add_argument(
            "--digest", required=True, help="Independent freeze or prediction seal SHA-256"
        )
    args = parser.parse_args()
    if args.stage == "audio":
        acquire_audio(Path.cwd(), args.run, args.digest)
    else:
        acquire_references(Path.cwd(), args.run, args.digest)


if __name__ == "__main__":
    main()
