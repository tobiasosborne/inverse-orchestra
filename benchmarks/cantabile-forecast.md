# First Cantabile responses

Before opening any held recording, render every combination in the
[fixed command grid](cantabile-decision.md). Each of the 21,840
synthesized signals supplied a usable spectrum. Retain the SHA-256
of each waveform and its response measurements in the sealed NPZ.

The first run started before an import test caught an error in the
separate `Line.from_score` adapter. It referenced `Written.end` where
the project uses `Written.stop`. The rendering and scoring paths use
timed notes directly. Preserve the entire first run and its exact
source inputs in the local `runs/cantabile/initial-check` snapshot.
A second run after the one-line fix reproduced both the grid and
coverage file byte for byte. Use the corrected source and its matching
seal for the held comparison. No performance condition changed.

| Record | SHA-256 |
| --- | --- |
| First seal, `runs/cantabile/first/seal.json` | `df2e6b77a52ab72fee9f313f3022795909c0d1972a6694582e8d4aa5ffce8ce8` |
| Verified seal, `runs/cantabile/challenge/seal.json` | `5a82c9ede1bd035a11d250f258775dfcd3a4dbdf8f044f0d0f0a67fa77efda03` |
| Both `grid.npz` files | `db3201faa869b4098af9d41ce58654581b998609577a70275955fad0e5171fa5` |
| Both `support.json` files | `8f39442d444b7aa63bb78c8a6cb341a00b131b49915f9b0d3ea8f1f10a784170` |
