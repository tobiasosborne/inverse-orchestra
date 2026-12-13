"""Count candidate vertical score barlines in local page images for human audit.

This visual aid is not a score reader: reviewer must inspect detections, resolve
page splits and repeat-bar conventions, and compare an independent source.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks


def candidates(path, band, dilation, dark, distance, prominence, height, min_x, right_margin):
    arr = np.asarray(Image.open(path).convert("L"))
    h, w = arr.shape
    lo, hi = band
    if not 0 <= lo < hi <= 1:
        raise ValueError("Invalid vertical band")
    ink = arr[int(h * lo) : int(h * hi)] < dark
    projection = maximum_filter1d(ink, size=dilation, axis=1).sum(axis=0)
    peaks, _ = find_peaks(projection, distance=distance, prominence=prominence, height=height)
    return [int(x) for x in peaks if min_x < x < w - right_margin]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", required=True, help="local glob; order is lexicographic")
    p.add_argument("--band", action="append", required=True, help="vertical fraction low:high")
    p.add_argument("--dilation", type=int, default=9)
    p.add_argument("--dark", type=int, default=160)
    p.add_argument("--distance", type=int, default=14)
    p.add_argument("--prominence", type=int, default=80)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--min-x", type=int, default=100)
    p.add_argument("--right-margin", type=int, default=15)
    p.add_argument("--skip-first", action="store_true")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    import glob

    files = sorted(glob.glob(a.images))
    if not files:
        raise ValueError("No images")
    bands = [tuple(map(float, s.split(":"))) for s in a.band]
    result = []
    for i, name in enumerate(files):
        rows = [
            candidates(
                name,
                band,
                a.dilation,
                a.dark,
                a.distance,
                a.prominence,
                a.height,
                a.min_x,
                a.right_margin,
            )
            for band in bands
        ]
        if i == 0 and a.skip_first:
            if not rows[0]:
                raise ValueError("No first candidate to exclude")
            rows[0] = rows[0][1:]
        result.append(
            {"page": Path(name).name, "candidate_x": rows, "count": sum(len(row) for row in rows)}
        )
    output = {
        "kind": "unverified image barline candidates",
        "settings": vars(a),
        "pages": result,
        "total": sum(p["count"] for p in result),
    }
    with Path(a.output).open("x") as out:
        json.dump(output, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
