"""Replace 1,800 synthetic updates by 1,800 real updates before the same 900-step fits."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.hammer.evidence import features
from experiments.hammer.network import Hammer

from .duet_data import DEV, dump, rows, sha
from .duet_reference import piano
from .duet_round import folder
from .external_duet_grade import paired
from .hammer_adapt import BUDGETS, REPEATS, candidates, fit, select, training
from .hammer_adapt_grade import check
from .hammer_fit import BATCH, BLOCK, RANDOM, STEPS
from .hammer_real import RESULT, read

CONTROL = RESULT.parent / "real-only"


def initialize(data, device):
    """Match the original optimizer schedule and sampler with real examples."""
    torch.manual_seed(RANDOM)
    rng = np.random.default_rng(RANDOM)
    net = Hammer().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=STEPS, pct_start=0.1)
    x, y, start = data
    weight = torch.tensor(24.0, device=device)
    for _ in range(STEPS):
        ids = rng.choice(start, BATCH)[:, None] + np.arange(BLOCK)
        index = torch.from_numpy(ids).to(device)
        opt.zero_grad(set_to_none=True)
        logits = net(x[index].permute(0, 3, 1, 2))
        loss = F.binary_cross_entropy_with_logits(
            logits[:, 10:-10], y[index][:, 10:-10], pos_weight=weight
        )
        loss.backward()
        opt.step()
        scheduler.step()
    return net.eval().cpu().state_dict()


def run():
    CONTROL.mkdir(exist_ok=False)
    check()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {}
    for budget in BUDGETS:
        data = training(budget, device)
        state = initialize(data, device)
        for seed in REPEATS:
            name = f"{budget}-{seed}"
            net = fit(data, state, seed, device)
            file = CONTROL / (name + ".pt")
            torch.save(net.state_dict(), file)
            nets[name] = net.to(device, memory_format=torch.channels_last)
            print(name, sha(file)[:10], flush=True)
        del data
    dev = {name: [] for name in nets}
    for r in rows("dev"):
        key = r["sha256"]
        x = torch.from_numpy(features(read(key), True)).to(device)
        with np.load(folder("dev") / "predictions" / (key + ".npz")) as z:
            native = z["grouped"]
        truth = np.asarray(piano(DEV / (r["id"] + "_PF.mid")))
        for name, net in nets.items():
            dev[name].append((truth, native, candidates(net, x, device)))
    decisions = {
        name: {"thresholds": select(dev[name]), "model": sha(CONTROL / (name + ".pt"))}
        for name in nets
    }
    freeze = CONTROL / "freeze.json"
    dump(
        freeze,
        {"fit": decisions, "other": sha(RESULT / "seal.json"), "source": sha(Path(__file__))},
    )
    files = {}
    for key in sorted(r["sha256"] for r in rows("test")):
        x = torch.from_numpy(features(read(key), True)).to(device)
        f = CONTROL / (key + ".npz")
        np.savez_compressed(f, **{name: candidates(net, x, device) for name, net in nets.items()})
        files[key] = sha(f)
    dump(CONTROL / "seal.json", {"freeze": sha(freeze), "files": files})


def compare():
    check()
    freeze = CONTROL / "freeze.json"
    seal = json.loads((CONTROL / "seal.json").read_text())
    params = json.loads(freeze.read_text())
    if (
        params["source"] != sha(Path(__file__))
        or params["other"] != sha(RESULT / "seal.json")
        or sha(freeze) != seal["freeze"]
        or seal["files"]
        != {r["sha256"]: sha(CONTROL / (r["sha256"] + ".npz")) for r in rows("test")}
    ):
        raise ValueError("Changed estimates")
    previous = json.loads((RESULT / "results.json").read_text())
    records = []
    from experiments.hammer.network import note_array

    from .duet_data import GRADING
    from .duet_metrics import pair, summary
    from .hammer_adapt import merge

    for r in rows("test"):
        path = GRADING / (r["id"] + "_PF.mid")
        if sha(path) != previous["references"][r["id"]]:
            raise ValueError("Changed benchmark")
        ref = np.asarray(piano(path))
        key = r["sha256"]
        item = {}
        with (
            np.load(folder("test") / "predictions" / (key + ".npz")) as orig,
            np.load(CONTROL / (key + ".npz")) as z,
        ):
            native = orig["grouped"]
            for name, v in params["fit"].items():
                hits = z[name]
                t = v["thresholds"]
                item[name] = {}
                for app, proposed in [
                    ("solo", hits[hits[:, 2] >= t["solo"]]),
                    ("add", merge(native, hits, t["add"])),
                ]:
                    n = note_array(proposed)
                    item[name][app] = summary(len(pair(ref, n)), len(n), len(ref))
        records.append({**r, "scores": item})
    totals = {}
    for budget in BUDGETS:
        for app in ("solo", "add"):
            code = budget + "-" + app
            synth = previous["overall"][code]["pretrained"]["pieces"]
            means = {
                k: float(
                    np.mean(
                        [
                            r["scores"][f"{budget}-{seed}"][app]["f1"]
                            for seed in REPEATS
                            for r in records
                            if r["id"] == k
                        ]
                    )
                )
                for k in synth
            }
            delta = paired(synth, means)
            totals[code] = {"by_piece": means, "pretraining": delta}
            print(
                code,
                np.mean(list(means.values())),
                delta["delta"],
                delta["interval"],
                delta["wins"],
            )
    dump(
        CONTROL / "results.json",
        {"seal": sha(CONTROL / "seal.json"), "records": records, "totals": totals},
    )


if __name__ == "__main__":
    if not CONTROL.exists():
        run()
    compare()
