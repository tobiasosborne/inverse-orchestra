"""The same test for every approach.

    python -m chain.bench run additive          # adapt to 16 s of four unseen players, play other pieces
    python -m chain.bench run additive --notes  # the same from written notes alone
    python -m chain.bench run additive --oracle # fit the test passage itself: the best this model can do
    python -m chain.bench mix additive          # given a mixture and its notes, recover every player
    python -m chain.bench table                 # compare everything run so far

A recipe is registered with @register("recipe", "name") and has
    prepare(device)                      load whatever was pretrained. Optional.
    adapt(signal, audio, about) -> play  fit to one player, return play(signal) -> (1, channels, samples)
    unmix(parts, mix, abouts) -> stems   optional. parts holds notes only, stems maps name to (1, 1, samples)
The bench sees nothing else, so an approach may be built from chain stages or from anything.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import losses
from .analysis import harmonic_levels, loudness, track_f0
from .corpus import HOME, held_out, read
from .fit import device as pick_device
from .signal import FPS, SR, Signal
from .stage import Stage, register  # noqa: F401  (re-exported for recipes)
from .stage import build as make

CASES = Path(__file__).with_name("cases.json")
OUT = Path("outputs/chain")
TARGETS = {
    "trumpet": ("cb01-trumpet", "choralebricks"),
    "clarinet": ("cb05-clarinet", "choralebricks"),
    "oboe": ("aalto-oboe", "aalto"),
    "violin": ("aalto-violin", "aalto"),
}


def richest(clip, seconds):
    """The window with the most to learn from: well filled, over many different pitches."""
    n, step = round(seconds * FPS), FPS // 2
    key = np.round(69 + 12 * np.log2(clip.f0 / 440)).astype(int)
    best = (None, 0.0)
    for at in range(0, len(clip.f0) - n + 1, step):
        on = clip.voicing[at : at + n] > 0.5
        _, held = np.unique(key[at : at + n][on], return_counts=True)
        worth = on.mean() * min(10, (held > 0.1 * FPS).sum())
        if worth > best[1]:
            best = (at / FPS, float(worth))
    return best


def choose(adapt_seconds=16.0, test_seconds=8.0, tests=3):
    """Fix the windows: adapt on one piece, test on others. Looks at pitch and voicing, never at a model."""
    index = json.loads((HOME / "index.json").read_text())
    cases = {}
    for name, (player, _) in TARGETS.items():
        assert held_out(player)
        pieces = {}
        for key in sorted(k for k, m in index.items() if m["player"] == player):
            piece = key.split("/")[1].split("-")[0]
            for seconds in (adapt_seconds, test_seconds):
                at, share = richest(read(key), seconds)
                if at is not None and share > pieces.get((piece, seconds), (None, None, 0))[2]:
                    pieces[piece, seconds] = (key, at, share)
        ranked = sorted((v[2], k[0], v) for k, v in pieces.items() if k[1] == adapt_seconds)
        _, piece, (key, at, _) = ranked[-1]
        rest = sorted(
            (v[2], v) for k, v in pieces.items() if k[1] == test_seconds and k[0] != piece
        )
        cases[name] = {
            "player": player,
            "instrument": index[key]["instrument"],
            "adapt": [key, at, adapt_seconds],
            "test": [[v[0], v[1], test_seconds] for _, v in rest[::-1][:tests]],
        }
    CASES.write_text(json.dumps(cases, indent=1) + "\n")
    return cases


def mel_matrix(size, bands=80, low=40.0, high=SR / 2, device=None):
    def mel(f):
        return 2595 * math.log10(1 + f / 700)

    edges = torch.linspace(mel(low), mel(high), bands + 2, device=device)
    edges = 700 * (10 ** (edges / 2595) - 1)
    f = torch.linspace(0, SR / 2, size // 2 + 1, device=device)
    up = (f - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - f) / (edges[2:] - edges[1:-1])[:, None]
    m = torch.minimum(up, down).clamp_min(0)
    return m / m.sum(1, keepdim=True).clamp_min(1e-9)


def mel_db(x, size=2048):
    s = losses.spectrum(x, size, size // 4)[0]
    return 20 * torch.log10(mel_matrix(size, device=x.device) @ s + 1e-4)


@torch.no_grad()
def score(x, y, signal):
    """Errors of rendering x against recording y, both (1, samples). Lower is better throughout."""
    n = min(x.shape[-1], y.shape[-1])
    x, y = x[..., :n], y[..., :n]
    lx, ly = loudness(x)[0], loudness(y)[0]
    sounding = signal.voicing[0, : len(ly)] > 0.5
    a, b = mel_db(x), mel_db(y)
    hx = harmonic_levels(x, signal.f0)[0][0]
    hy, audible = (v[0] for v in harmonic_levels(y, signal.f0))
    on = sounding[::10][: len(hy)]
    audible = audible & on[:, None] & (hy > hy.amax(1, keepdim=True) - 50)

    def relative(h):  # timbre only: each frame relative to its own mean audible level
        return h - (h * audible).sum(1, keepdim=True) / audible.sum(1, keepdim=True).clamp_min(1)

    f, v = track_f0(x[0])
    f, v = torch.tensor(f, device=x.device), torch.tensor(v, device=x.device) > 0.5
    both = v[: len(sounding)] & sounding
    cents = (1200 * torch.log2(f[: len(sounding)] / signal.f0[0, : len(sounding)])).abs()[both]
    return {
        "mel_db": float((a - b).abs().mean()),
        "timbre_db": float(((relative(hx) - relative(hy)).abs() * audible).sum() / audible.sum()),
        "level_db": float((lx - ly).abs()[sounding].mean()),
        "pitch_cents": float(cents.median()) if len(cents) else float("nan"),
        "pitch_wrong": float((cents > 50).float().mean()) if len(cents) else 1.0,
        "pitch_missed": float(1 - both.sum() / sounding.sum().clamp_min(1)),
    }


def gradients(play, signal, target):
    """Does the error reach pitch, level and note times through the whole instrument?"""
    s = signal
    leaves = {
        k: getattr(s, k).clone().requires_grad_(True)
        for k in ("f0", "loudness")
        if getattr(s, k) is not None
    }
    if not leaves:
        n = s.notes
        leaves = {
            k: getattr(n, k).clone().requires_grad_(True) for k in ("onset", "pitch", "level")
        }
        s = s.with_(notes=type(n)(**{**n.__dict__, **leaves}))
    else:
        s = s.with_(**leaves)
    try:
        with torch.enable_grad():
            losses.default(play(s), target).backward()
    except RuntimeError as error:
        return {k: f"none: {str(error).splitlines()[0][:80]}" for k in leaves}
    out = {}
    for k, x in leaves.items():
        g = x.grad
        ok = g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0
        out[k] = "flows" if ok else "none"
    return out


def run(name, notes_only=False, cases=None, save=True, oracle=False, **options):
    import soundfile as sf

    where = pick_device()
    recipe = make(f"recipe/{name}", **options)
    start = time.perf_counter()
    if hasattr(recipe, "prepare"):
        recipe.prepare(where)
    tag = name + ("-notes" if notes_only else "") + ("-oracle" if oracle else "")
    given = ("notes" if notes_only else "controls") + (", fitted on the test" if oracle else "")
    report = {"recipe": name, "condition": given, "options": options}
    report["prepare_s"] = round(time.perf_counter() - start, 1)
    report["about"] = getattr(recipe, "about", "")
    report["players"] = {}
    folder = OUT / "bench" / tag
    folder.mkdir(parents=True, exist_ok=True)
    for target, case in json.loads(CASES.read_text()).items():
        if cases and target not in cases:
            continue
        key, at, seconds = case["adapt"]
        signal, audio = read(key).signal(at, seconds)
        signal, audio = signal.to(where), audio.to(where)
        if where.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        about = {"target": target, "instrument": case["instrument"]}
        play = None if oracle else recipe.adapt(signal, audio, about)
        row = {"adapt_s": round(time.perf_counter() - start, 1), "tests": []}
        for i, (key, at, seconds) in enumerate(case["test"]):
            signal, audio = read(key).signal(at, seconds)
            signal, audio = signal.to(where), audio.to(where)
            if oracle:
                play = recipe.adapt(signal, audio, about)
            given = signal.with_(f0=None, loudness=None, voicing=None) if notes_only else signal
            start = time.perf_counter()
            with torch.no_grad():
                made = play(given)
            if where.type == "cuda":
                torch.cuda.synchronize()
            took = time.perf_counter() - start
            made = made.mean(1)[..., : audio.shape[-1]]
            result = score(made, audio[:, 0], signal)
            result["render_s_per_s"] = took / seconds
            row["tests"].append({"clip": key, **{k: round(v, 4) for k, v in result.items()}})
            if i == 0:
                row["gradients"] = gradients(play, given, audio.expand(-1, 1, -1))
            if save:
                sf.write(folder / f"{target}-{i}.wav", made[0].clamp(-1, 1).cpu().numpy(), SR)
                truth = OUT / "bench" / "recording"
                truth.mkdir(parents=True, exist_ok=True)
                sf.write(truth / f"{target}-{i}.wav", audio[0, 0].cpu().numpy(), SR)
        if where.type == "cuda":
            row["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        metrics = [k for k in row["tests"][0] if k != "clip"]
        row["mean"] = {k: round(float(np.mean([t[k] for t in row["tests"]])), 4) for k in metrics}
        report["players"][target] = row
        print(target, row["adapt_s"], "s", row["mean"], row["gradients"], flush=True)
    rows = report["players"].values()
    report["mean"] = {k: round(float(np.mean([r["mean"][k] for r in rows])), 4) for k in metrics}
    report["parameters"] = getattr(recipe, "parameters", {})
    (folder / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(tag, report["mean"])
    return report


MIXTURES = {
    # Synchronised isolated recordings, so the true stem of every player is known.
    "duo": (["cb01-trumpet/{}-1", "cb05-clarinet/{}-2"], "DerLiebenSonneLichtUndPracht", 12.0),
    "quartet": (
        ["cb01-trumpet/{}-1", "cb05-clarinet/{}-2", "cb03-baritone_horn/{}-3", "cb06-bass_clarinet/{}-4"],
        "DerLiebenSonneLichtUndPracht",
        12.0,
    ),
    "mozart": (
        ["aalto-violin/{}-violin1", "aalto-violin/{}-violin2", "aalto-viola/{}-viola", "aalto-cello/{}-cello",
         "aalto-double_bass/{}-doublebass", "aalto-flute/{}-flute", "aalto-clarinet/{}-clarinet",
         "aalto-bassoon/{}-bassoon", "aalto-horn/{}-horn1", "aalto-horn/{}-horn2"],
        "mozart",
        12.0,
    ),
}  # fmt: skip


def mixture(name, where="cpu"):
    """Notes per part (levels flattened, since a transcription does not know them), true parts, and the mix."""
    keys, piece, seconds = MIXTURES[name]
    clips = {k.format(piece).replace("/" + piece, ""): read(k.format(piece)) for k in keys}
    n = min(len(c.f0) for c in clips.values())
    heard = np.mean([c.voicing[:n] for c in clips.values()], 0)
    cover = np.append(0, np.cumsum(heard))
    size = round(seconds * FPS)
    at = float((cover[size:] - cover[:-size]).argmax() // 125 * 125 / FPS)
    parts, truth, abouts = {}, {}, {}
    for k, c in clips.items():
        s, audio = c.signal(at, seconds)
        truth[k] = (s.to(where), audio.to(where))
        flat = type(s.notes)(**{**s.notes.__dict__, "level": torch.full_like(s.notes.level, -24.0)})
        parts[k] = Signal(notes=flat, extra={"frames": s.frames}).to(where)
        abouts[k] = {"instrument": c.instrument, "player": c.player}
    return parts, sum(a for _, a in truth.values()), abouts, truth


def run_mixture(name, cases=None):
    import soundfile as sf

    where = pick_device()
    recipe = make(f"recipe/{name}")
    if hasattr(recipe, "prepare"):
        recipe.prepare(where)
    folder = OUT / "mix" / name
    folder.mkdir(parents=True, exist_ok=True)
    report = {"recipe": name, "mixtures": {}}
    for case in cases or MIXTURES:
        parts, mix, abouts, truth = mixture(case, where)
        start = time.perf_counter()
        stems = recipe.unmix(parts, mix, abouts)
        took = time.perf_counter() - start
        rows = {}
        for k, (s, audio) in truth.items():
            if float(s.voicing.mean()) < 0.05:
                continue
            rows[k] = {
                m: round(v, 3) for m, v in score(stems[k].detach()[:, 0], audio[:, 0], s).items()
            }
            sf.write(
                folder / f"{case}-{k}.wav", stems[k][0, 0].detach().clamp(-1, 1).cpu().numpy(), SR
            )
        whole = sum(stems.values()).detach()
        sf.write(
            folder / f"{case}.wav", (whole / whole.abs().max().clamp_min(1))[0, 0].cpu().numpy(), SR
        )
        sf.write(
            folder / f"{case}-recording.wav",
            (mix / mix.abs().max().clamp_min(1))[0, 0].cpu().numpy(),
            SR,
        )
        mean = {
            m: round(float(np.mean([r[m] for r in rows.values()])), 3)
            for m in next(iter(rows.values()))
        }
        mean["mix_mel_db"] = round(float((mel_db(whole[:, 0]) - mel_db(mix[:, 0])).abs().mean()), 3)
        report["mixtures"][case] = {"seconds": round(took, 1), "mean": mean, "parts": rows}
        print(case, round(took, 1), "s", mean, flush=True)
    (folder / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def table():
    reports = [json.loads(p.read_text()) for p in sorted((OUT / "bench").glob("*/report.json"))]
    head = [
        "approach",
        "given",
        "timbre dB",
        "mel dB",
        "level dB",
        "cents",
        "pitch >50c",
        "adapt s",
        "render s/s",
        "gradients",
    ]
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in sorted(reports, key=lambda r: (r["condition"], r["mean"]["timbre_db"])):
        m, rows = r["mean"], list(r["players"].values())
        flow = {
            k: all(x["gradients"].get(k) == "flows" for x in rows) for k in rows[0]["gradients"]
        }
        cells = [
            r["recipe"], r["condition"], f"{m['timbre_db']:.2f}", f"{m['mel_db']:.2f}", f"{m['level_db']:.2f}",
            f"{m['pitch_cents']:.1f}", f"{100 * m['pitch_wrong']:.1f}%",
            f"{np.mean([x['adapt_s'] for x in rows]):.0f}", f"{m['render_s_per_s']:.3f}",
            ", ".join(k for k, ok in flow.items() if ok) or "none",
        ]  # fmt: skip
        print("| " + " | ".join(cells) + " |")
    found = sorted((OUT / "mix").glob("*/report.json"))
    if found:
        print(
            "\n| mixture | approach | level dB | timbre dB | mel dB | whole mix mel dB | fit s |\n|---|---|---|---|---|---|---|"
        )
    for case in MIXTURES:
        for p in found:
            d = json.loads(p.read_text())
            if row := d["mixtures"].get(case):
                m = row["mean"]
                print(
                    f"| {case} | {d['recipe']} | {m['level_db']:.2f} | {m['timbre_db']:.2f} | {m['mel_db']:.2f} | {m['mix_mel_db']:.2f} | {row['seconds']:.0f} |"
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("action", choices=["run", "mix", "table", "choose"])
    p.add_argument("recipe", nargs="?")
    p.add_argument(
        "--notes", action="store_true", help="give written notes only, no measured curves"
    )
    p.add_argument("--oracle", action="store_true", help="adapt to the test passage itself")
    p.add_argument("--only", nargs="*", help="a subset of the target players")
    a = p.parse_args()
    if a.action == "choose":
        print(json.dumps(choose(), indent=1))
    elif a.action == "table":
        table()
    elif a.action == "mix":
        run_mixture(a.recipe, a.only)
    else:
        run(a.recipe, a.notes, a.only, oracle=a.oracle)
