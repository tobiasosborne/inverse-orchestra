"""Trace an actual written note through the production representations."""

import json
from dataclasses import asdict

import numpy as np

from orchestra.evidence import decode_events, posteriors
from orchestra.notation import arrange, tokens
from orchestra.parts import PARTS
from orchestra.pulse import Q, make_grid

from .bounds import OUT


def main():
    d = dict(np.load("runs/mahler/1.npz"))
    pr, post = posteriors(d, dict(np.load("weights/sections.npz")))
    ev = decode_events(d, pr, post)
    g = make_grid(d["beat"], ev)
    s = arrange(ev, g, d["env"])
    k, c, n = min(s.rows(), key=lambda z: z[2].start)
    match = np.flatnonzero(
        (d["meta"][:, 0] == n.start) & (d["meta"][:, 2] == n.pitch) & (d["meta"][:, 1] == n.end)
    )
    i = int(match[0])
    fragments = []
    for j, (a, b) in enumerate(zip(g.bars, g.bars[1:]), 1):
        if a >= c.b:
            break
        for t in tokens(s.parts[k], g, int(a), int(b), c.voice):
            if t.chord is c:
                fragments.append(
                    {
                        "bar": j,
                        "quarter_lengths": t.duration / Q,
                        "tie_in": t.tie_in,
                        "tie_out": t.tie_out,
                    }
                )
    assert sum(t["quarter_lengths"] for t in fragments) == (c.b - c.a) / Q
    trace = {
        "input": "Movement I, first retained note in the study draft",
        "candidate": {
            "index": i,
            "onset_seconds": float(d["meta"][i, 0]),
            "end_seconds": float(d["meta"][i, 1]),
            "midi_pitch": int(d["meta"][i, 2]),
            "attack_probability": float(pr[i]),
            "strongest_section_scores": {
                PARTS[h].name: float(post[i, h]) for h in post[i].argsort()[::-1][:5]
            },
        },
        "event": asdict(n),
        "score": {
            "staff": PARTS[k].name,
            "voice_index": c.voice,
            "ticks_per_quarter": Q,
            "start_tick": int(c.a),
            "end_tick": int(c.b),
            "written_onset_seconds": float(g.time(c.a)),
            "written_end_seconds": float(g.time(c.b)),
            "written_fragments": fragments,
        },
    }
    (OUT / "trace.json").write_text(json.dumps(trace, indent=2))
    print(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
