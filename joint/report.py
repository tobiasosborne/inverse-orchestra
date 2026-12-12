"""Aggregate the selected beam and count actual printed changes separately from gate-only changes."""

import json

import numpy as np

from .observations import OUT


def read(p):
    return json.loads(p.read_text())


def one(folder):
    stats = read(folder / "search.json")
    verified = read(folder / "verified.json")
    score = read(folder / "summary.json")
    post = np.load(folder / "posterior.npz")
    pre = post["before"]
    final = post["chosen"]
    r = post["rows"]
    active = (pre >= 0) & (final >= 0)
    changed = active & np.any(r[pre, :4] != r[final, :4], axis=1)
    switched = (pre >= 0) != (final >= 0)
    edits = int(sum(changed | switched))
    details = stats["changed_at_waveform"].copy()
    details.pop("symbolic")
    assert edits <= stats["accepted"]
    sampled = np.load(folder / "draws.npz")["samples"]
    presence = (sampled >= 0).mean(0)
    return {
        "notes": stats["written_notes"],
        "bars": stats["bars"],
        "pages": score["pages"],
        "unit": stats["unit"],
        "candidates": stats["alternatives"],
        "sites": stats["sites"],
        "selected": stats["selected"],
        "trials": stats["trials"],
        "accepted": stats["accepted"],
        "written_edits": edits,
        "changes": details,
        "ambiguous": int(((presence > 0.25) & (presence < 0.75)).sum()),
        "control_bytes": (folder / "performance.npz").stat().st_size,
        "pcm_before": stats["pcm_before"],
        "pcm_after": stats["pcm_after"],
        "verified": verified,
        "joint_delta": stats["joint_delta"],
    }


def main():
    moves = [one(OUT / "mahler" / str(i)) for i in range(1, 6)]
    total = {
        k: sum(m[k] for m in moves)
        for k, v in moves[0].items()
        if isinstance(v, int) and k != "unit"
    }
    total["changes"] = {k: sum(m["changes"][k] for m in moves) for k in moves[0]["changes"]}
    total["signal_samples"] = sum(m["verified"]["samples"] for m in moves)
    for k in ("pcm_before", "pcm_after"):
        total[k] = [
            sum(m[k][0] for m in moves),
            *np.average(
                [m[k][1:] for m in moves],
                axis=0,
                weights=[m["verified"]["signal_energy"] for m in moves],
            ).tolist(),
        ]
    total["joint_delta"] = sum(m["joint_delta"] for m in moves)
    total["peak_replay_error"] = max(m["verified"]["peak_replay_error"] for m in moves)
    results = {
        "pooled": total,
        "movements": moves,
        "pcm_columns": ["level_normalized_cost", "sample_nmse", "frame_fft_nmse"],
    }
    for split in ("dev", "test"):
        runs = [read(p) for p in (OUT / split).glob("*/search.json")]
        results[split] = {
            "grade": read(OUT / (split + ".json"))["pooled"],
            "wave_cost_before": sum(row["pcm_before"][0] for row in runs),
            "wave_cost_after": sum(row["pcm_after"][0] for row in runs),
            "waveform_wins": sum(row["pcm_before"][0] > row["pcm_after"][0] for row in runs),
            "recordings": len(runs),
        }
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(total, indent=2))


if __name__ == "__main__":
    main()
