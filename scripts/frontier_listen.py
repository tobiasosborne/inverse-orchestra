"""Anonymous inputs only. Preserve every pitched note, including unisons."""

import sys
import traceback
from pathlib import Path

import mido
import numpy as np

from experiments.provenance import _atomic_file, _write_record, file_sha256

DEST = Path("forecast")


def write_pitch_midi(rows, path):
    """Cover overlapping keys with separate tracks at the benchmark precision."""
    tracks = []
    free = []
    count = 0
    for start, stop, pitch in sorted(tuple(r[:3]) for r in rows):
        if not (
            np.isfinite(start + stop)
            and 0 <= start < stop
            and pitch == int(pitch)
            and 0 <= pitch <= 127
        ):
            raise ValueError("Invalid pitched event")
        note = int(pitch)
        a, b = round(1920 * float(start)), round(1920 * float(stop))
        if a >= b:
            raise ValueError("A note is shorter than the MIDI grid")
        slot = next((i for i, f in enumerate(free) if f.get(note, 0) <= a), len(free))
        if slot == len(free):
            tracks.append([])
            free.append({})
        free[slot][note] = b
        tracks[slot].extend(((a, 1, note), (b, 0, note)))
        count += 1
    mid = mido.MidiFile(type=1, ticks_per_beat=960)
    mid.add_track().append(mido.MetaMessage("set_tempo", tempo=500000))
    for events in tracks:
        track = mid.add_track()
        last = 0
        for t, on, p in sorted(events):
            track.append(
                mido.Message(
                    "note_on" if on else "note_off", note=p, velocity=100 * on, time=t - last
                )
            )
            last = t
    with _atomic_file(path) as f:
        mid.save(file=f)
    return count


def plain(result):
    return np.array(
        [[a, b, p, t.program] for t in result.tracks if not t.is_drum for a, b, p, _ in t.notes],
        float,
    ).reshape(-1, 4)


def run(device, joint):
    import torch

    from experiments.sections import trained
    from experiments.sections.detect import events, infer
    from experiments.sections.views import VIEWS, Views
    from experiments.selfplay.front import JOINT
    from orchestra.listen import Listener
    from orchestra.parts import PERC

    torch.manual_seed(401)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.50)
    net = Listener(device)
    if joint:
        cache = Views(directory=Path("work"))
        weights, decoder = trained.load(JOINT)
    for path in sorted(Path("input").glob("*.wav")):
        key = path.stem
        if key != file_sha256(path):
            raise ValueError("Changed audio")
        folder = DEST / key
        folder.mkdir()
        record = {}
        for arm in ("dettato", "joint") if joint else ("dettato",):
            try:
                if arm == "dettato":
                    notes = plain(net.net.transcribe(str(path)))
                else:
                    if cache.observe(path, net) != key:
                        raise ValueError("Changed recording")
                    views = [cache.load(v, key) for v in VIEWS]
                    evidence = infer(views, weights, decoder)
                    calls = events(evidence, views[0]["env"], additional=True)
                    notes = np.array(
                        [[a.start, a.end, a.pitch, a.part] for a in calls if a.part != PERC], float
                    ).reshape(-1, 4)
                with _atomic_file(folder / (arm + ".npy")) as f:
                    np.save(f, notes, allow_pickle=False)
                if joint:
                    write_pitch_midi(notes, folder / (arm + ".mid"))
                record[arm] = {"notes": len(notes)}
            except Exception as exc:  # noqa: BLE001 - failures are retained and graded
                traceback.print_exc()
                record[arm] = {"failed": type(exc).__name__}
            if device == "cuda":
                torch.cuda.empty_cache()
        _write_record(folder / "attempt.json", record)
        print(key[:9], record, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] == "paired")
