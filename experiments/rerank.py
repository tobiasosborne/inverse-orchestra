"""Small fixed product-of-experts test on top of the original decoder."""

import json

import numpy as np
import torch

from orchestra.corpus import material
from orchestra.evidence import decode_events, posteriors
from orchestra.grade import counts, describe_reference, rendered, summarize
from orchestra.notation import arrange
from orchestra.parts import PERC
from orchestra.pulse import make_grid

from .bounds import CACHE, OUT
from .simulator import DEVICE, SEED, Simulator, model, setup


def adjust(prior, q, gain=0.2):
    # Keep zeros for impossible pitches, as well as total section support.
    out = prior.copy()
    p = out[:, :12]
    s = p * (q + 0.01) ** gain
    p[:] = s * (p.sum(1, keepdims=True) / s.sum(1, keepdims=True).clip(min=1e-10))
    return out


@torch.no_grad()
def main():
    setup(SEED)
    nets = []
    sim = Simulator()
    for i in range(SEED, SEED + 3):
        net = model()
        net.load_state_dict(
            torch.load(CACHE / f"players-{i}.pt", map_location=DEVICE, weights_only=True)
        )
        nets.append(net.eval())
    w = dict(np.load("weights/sections.npz"))
    out = {}
    for split in ("dev", "test"):
        records = {}
        for path in material(split):
            f = np.load(CACHE / "probes" / path.name)
            d = dict(np.load(path))
            pr, prior = posteriors(d, w)
            x = torch.tensor(f["harmonics"], device=DEVICE)
            p = torch.tensor(d["meta"][:, 2], device=DEVICE).long()
            q = np.mean(
                [
                    torch.softmax(net(x).masked_fill(~sim.allowed[p], -1.0e4) / 2.0, dim=-1)
                    .cpu()
                    .numpy()
                    for net in nets
                ],
                axis=0,
            )
            paired = np.mean(
                [f["two"]]
                + [np.load(CACHE / str(i) / path.name)["two"] for i in (SEED + 1, SEED + 2)],
                axis=0,
            )
            ref = describe_reference(path)
            row = {}
            for method, post in [
                ("original", prior),
                ("banks", adjust(prior, paired)),
                ("players", adjust(prior, q)),
            ]:
                ev = decode_events(d, pr, post)
                perf = np.array(
                    [(e.start, e.end, e.pitch, e.part) for e in ev if e.part != PERC]
                ).reshape(-1, 4)
                notation = rendered(arrange(ev, make_grid(d["beat"], ev), d["env"]))
                row[method] = {
                    "section": counts(ref, perf).tolist(),
                    "written": counts(ref, notation, written=True).tolist(),
                }
            records[path.stem] = row
        total = {
            k: {
                m: summarize(np.sum([r[k][m] for r in records.values()], 0))
                for m in ["section", "written"]
            }
            for k in row
        }
        out[split] = {"pooled": total, "per_file": records}
        print(split, total)
    (OUT / "rerank.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
