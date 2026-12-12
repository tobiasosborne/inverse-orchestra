"""Generate virtual multitracks from note synthesis alone, without original stems."""

import json
import os
from pathlib import Path

import fluidsynth
import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d

from experiments.fetch import FLUID, TIM

from .analysis import OUT, fit
from .instruments import MODEL, SR, harmonic_profile
from .transfer import IDS, ROOT, WORK
from .wave import DEVICE, Objective, Synth, atoms, optimize, tensor

SESSIONS = OUT / "studio"
RATE = 48000


def rock_model():
    # Internal template slots 8, 11 and 12 are guitar, bass and upper voice.
    base = np.load(MODEL)["envelopes"].copy()
    total = np.zeros_like(base)
    count = np.zeros(base.shape[:3], np.float32)
    for font in (TIM, FLUID):
        fs = fluidsynth.Synth(
            gain=0.48,
            samplerate=float(SR),
            **{"synth.reverb.active": False, "synth.chorus.active": False},
        )
        bank = fs.sfload(str(font))
        for slot, programs, low, high in [(8, (27, 29, 30), 34, 95), (11, (33, 34), 22, 68)]:
            for program in programs:
                fs.program_select(0, bank, 0, program)
                for p in range(low, high + 1):
                    for i, v in enumerate((48, 86, 116)):
                        fs.all_sounds_off(0)
                        fs.get_samples(512)
                        fs.noteon(0, p, v)
                        x = fs.get_samples(int(0.52 * SR)).reshape(-1, 2).mean(1) / 32768.0
                        fs.noteoff(0, p)
                        if x.std() < 1e-4:
                            continue
                        total[slot, p, i] += harmonic_profile(x, p, SR) ** 0.55
                        count[slot, p, i] += 1
        fs.delete()
    for k in (8, 11):
        smooth = gaussian_filter1d(total[k], 1.6, axis=0)
        weight = gaussian_filter1d(count[k], 1.6, axis=0)
        avg = (smooth / weight[:, :, None, None].clip(min=0.001)) ** (1 / 0.55)
        avg /= np.linalg.norm(avg, axis=-1, keepdims=True).clip(min=1e-8)
        valid = weight > 0.05
        base[k][valid] = avg[valid]
    print("rock training examples", int(count.sum()), flush=True)
    return base


def labels(d):
    names = d["instruments"].tolist()
    q = d["prob"]
    v = d["meta"]
    post = np.zeros((len(v), 21))
    post[:, 11] = q[
        :, [names.index(a) for a in ("electric_bass", "synth_bass", "double_bass")]
    ].sum(1)
    post[:, 12] = q[:, [names.index(a) for a in ("voice", "glockenspiel", "organ")]].sum(1)
    post[:, 8] = np.maximum(0, 1 - post[:, 11] - post[:, 12])
    post[v[:, 2] < 35, 11] = 1
    post[v[:, 2] < 35, 8] = 0
    prob = np.where(d["repair"] > 0, 0.6 * d["repair"] + 0.4 * v[:, 4], 0.75 * v[:, 4])
    return prob, post


def drums(net, x):
    net.th_router = 2.0
    return net.transcribe(x.mean(1), RATE)


def groups(perf, layout, stage, rock):
    idx = layout["note"]
    part = perf[stage][idx, 3].astype(int)
    if not rock:
        ids = np.select(
            [
                part <= 3,
                (part >= 4) & (part <= 6),
                np.isin(part, [7, 18]),
                np.isin(part, [8, 9]),
                np.isin(part, [10, 11]),
                np.isin(part, [12, 13]),
            ],
            [0, 1, 2, 3, 4, 5],
            default=6,
        )
        return [
            "Winds",
            "Brass",
            "Percussion",
            "High strings",
            "Low strings",
            "Voices",
            "Other",
        ], ids
    p = perf[stage][idx, 2].astype(int)
    ids = np.select(
        [
            part == 8,
            part == 11,
            part == 12,
            np.isin(p, [35, 36]),
            np.isin(p, [37, 38, 39, 40, 41, 43, 45, 47, 48, 50]),
        ],
        [0, 1, 2, 3, 4],
        default=5,
    )
    return ["Guitar", "Bass", "Upper", "Kick", "Snare + toms", "Cymbals"], ids


def separate(synth, z, indices, n):
    channel = tensor(indices, torch.long)
    return torch.stack([synth.render(z * (channel == i)[:, None]) for i in range(n)])


def session(dest, x, perf, rock, source):
    dest.mkdir(exist_ok=True, parents=True)
    target = Objective(tensor(x.T.copy()))
    options = {}
    best = float("inf")
    for stage in ("fixed", "edited"):
        layout = atoms(perf, stage, 0, len(x))
        synth = Synth(layout, RATE, len(x))
        z, hist = optimize(synth, target, 24)
        options[stage] = hist
        if hist[-1][0] < best:
            chosen = stage
            best = hist[-1][0]
            names, indices = groups(perf, layout, stage, rock)
            unfit = separate(synth, synth.init, indices, len(names))
            fitted = separate(synth, z, indices, len(names))
            err = (fitted.sum(0) - synth.render(z)).abs().max()
            assert err < 1.0e-4
    keep = [i for i in range(len(names)) if float(fitted[i].square().sum()) > 1e-7]
    names = [names[i] for i in keep]
    for lab, tr in [("notes", unfit), ("performance", fitted)]:
        samples = tr[keep].cpu().numpy()
        sf.write(dest / (lab + ".wav"), samples.sum(0).T, RATE, subtype="FLOAT")
        np.save(dest / (lab + ".npy"), samples)
    manifest = {
        "source": source,
        "mode": "metal" if rock else "orchestra",
        "names": names,
        "selected": chosen,
        "loss": options,
        "sr": RATE,
        "length": len(x),
    }
    (dest / "tracks.json").write_text(json.dumps(manifest, indent=2))
    print(dest, names, chosen, best, flush=True)


def rock_sessions():
    from dettato.drums import DrumTranscriber

    os.environ.setdefault("DETTATO_WEIGHTS", str(Path("weights").absolute()))
    drum_net = DrumTranscriber.from_pretrained(DEVICE)
    model = rock_model()
    for i in IDS:
        d = dict(np.load(WORK / f"{i}.npz"))
        x, sr = sf.read(ROOT / f"{i}.wav", dtype="float32", always_2d=True)
        assert sr == RATE
        d["drum"] = np.empty((0, 3))
        perf, stats, _ = fit(x, sr, d, model, labels(d))
        hits = drums(drum_net, x)
        rows = [
            [
                v["onset"],
                min(v["onset"] + 0.21, len(x) / sr),
                v["pitch"],
                18,
                max(0.1, v["velocity"] * 0.48),
                0,
                -1,
            ]
            for v in hits
            if v["onset"] < len(x) / sr
        ]
        for stage in ["fixed", "edited"]:
            perf[stage] = np.vstack([perf[stage], np.asarray(rows).reshape(-1, 7)])
        print(i, "pitched", stats["after"], "drums", len(rows), flush=True)
        session(SESSIONS / str(i), x, perf, True, str(i))


def concert_session(i, offset, label):
    d = dict(np.load(OUT / i / "performance.npz"))
    x, _sr = sf.read(
        f"data/mahler/{i}.mp3",
        start=offset * RATE,
        frames=30 * RATE,
        dtype="float32",
        always_2d=True,
    )
    for stage in ("fixed", "edited"):
        a = d[stage]
        a[:, 0:2] -= offset
        d[stage] = a[(a[:, 1] >= -1) & (a[:, 0] < 30)]
    d["level"] = d["level"][25 * offset : 25 * (offset + 30)]
    session(SESSIONS / label, x, d, False, f"{i}-{offset}")


if __name__ == "__main__":
    torch.set_num_threads(3)
    rock_sessions()
    concert_session("1", 96, "mahler-I")
    concert_session("4", 13, "mahler-IV")
    concert_session("5", 1880, "mahler-V")
