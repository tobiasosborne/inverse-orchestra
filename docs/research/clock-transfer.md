# Testing the first count on eight new works

**The improvement did not transfer.** The new reader had raised exact
elapsed pitch-onset F1 from 24.23% to 57.74% on [previously seen wind
quintets](entrance.md). On 21 new recordings of eight works the same
change took F1 from **8.19% to 7.17%**. The work-paired difference is
−1.01 percentage points with a descriptive 95% resampling interval of
−2.54 to +0.10. Two works improved, two tied and four regressed.
The [predeclared criterion](../../benchmarks/clock-transfer.md) required
five improvements and a positive lower bound. Keep the existing default.

## Evidence

We selected all MusicNet catalogue rows matching six ensemble types.
There are 8,896 seconds of music, from a small wind ensemble through
the larger Brahms and Schubert chamber forces. The [file inventory and
credits](../../benchmarks/clock-transfer-sources.json) were derived
from metadata. We [fixed the code and weights](../../benchmarks/clock-transfer-freeze.json)
before downloading any of these waveforms. The [offline listener](../../scripts/clock_listen.py)
received one waveform in a fresh process. Neither a roster nor the
MusicNet-trained grouping model's weights were present. The pitch
transcriber's training includes solo recordings from a different
collection. Prior exposure of pretrained components cannot be ruled out.

All 105 attempted exports completed. We [pinned every output](../../benchmarks/clock-transfer-forecast.json)
in commit `782da49` before obtaining the alignment CSVs.
The [grader](../../scripts/clock_grade.py) read the actual concert MusicXML
with ties joined. No post-alignment or choice of alternative was allowed.

Each clock starts with the same 85,745 detected pitches and times. The
acoustic grade within 100 ms is 56.80% F1, and 38.89% at 50 ms. Across
the pooled recordings we found 48,464 matches against 85,590 annotated
attacks. This is a harder acoustic panel than the Cambini recordings.
There were 5,783 excess simultaneous copies at the same pitch and
quantized onset. Every reference counts. A single anonymous part cannot
recover which instruments are doubling.

| Clock | Exact onset F1 | Also named value | Also MIDI gate | Clock within ⅛ | Clock within ½ |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 8.19 | 2.06 | 1.66 | 1.92 | 3.30 |
| entrance | 7.17 | 1.65 | 1.41 | 1.00 | 1.97 |
| scale_only | 7.99 | 2.02 | 1.67 | 1.92 | 3.28 |
| origin_only | 7.37 | 1.69 | 1.40 | 1.00 | 1.99 |
| ranked | 7.93 | 2.01 | 1.62 | 1.91 | 3.33 |

Rates are percentages. Clock tolerances are in quarter notes and give
the fraction of annotated onsets within tolerance. The eight works count
equally, with equal movement weight within each. Pooled, the original
placed 85,662 events with 9,482 exact pitch-onset matches. The new reader
placed 85,652 with 7,707 matches. The biggest regression was Brahms
Op. 18 at −5.83 points.

| Work | Original onset | Revised onset |
| --- | ---: | ---: |
| Beethoven OP103 | 19.77 | 19.21 |
| Beethoven OP71 | 8.73 | 9.77 |
| Brahms OP11 | 5.56 | 4.24 |
| Brahms OP18 | 17.61 | 11.78 |
| Brahms OP36 | 1.48 | 1.48 |
| Mozart K375 | 9.94 | 8.50 |
| Mozart K581 | 0.00 | 0.01 |
| Schubert OP163 | 2.40 | 2.40 |

## Why the low absolute scores matter

The [reader](../../experiments/entrance/) compares coherence at several
subdivisions. Exact quarter pulses are also coherent at every eighth,
so a preference for a smaller unit can come entirely from the other
tempo and pulse priors. A candidate cut beyond the end of the grid can
also raise before the retained origin is tried. This did not occur on
the 105 exports here. Both issues remain in the frozen version.

The answer files use a score time axis independent of the WAV origin.
Eighteen of the 21 first annotations have a nonzero musical coordinate,
with a maximum lead-in of 14 quarter notes. The acoustic start of a
performance need not encode those silent counts. Removing the source
lead-in before scoring raises the revised onset F1 to 14.00%, compared
to 9.53% for the original clock. This diagnostic treats the two sides
asymmetrically and favors a reader that already trims its own lead-in.
Removing the lead-in from **both** sides gives 13.21% versus 13.20%.
Most of the problem remains.

Another obstacle is representability. In Mozart K. 581 alone, 11,130 of
11,161 annotated onsets are too far from the 24-tick grid under the
declared decimal convention. Overall there are 11,216 such onsets and
34,421 spans that cannot match exactly. A further diagnostic shifts
only the detected pitches. In recordings 2131 and 2147, a shift down
one semitone would raise the acoustic score from under 5% to above 55%.
No acoustic correction is applied. These discrepancies warrant checking
the recording, edition and tuning before assigning the entire error to
the reader.

Even allowing the **answer-informed** diagnostic to pick a single scale
and origin per performance locates only 29.46% of anchors within ⅛ quarter
with either clock when works receive equal weight (30.50% pooled). The
matched counts coincide for every performance because the search can
undo both changes under test. It measures the remaining headroom after
a global correction. The diagnostic tries the same eleven ratios and
eight-quarter search radius as the [live audit](chamber-live.md),
after subtracting each reference's first onset. It is the best among
those candidates, not an unrestricted estimate. Unlike the earlier
Cambini example, a global adjustment alone cannot explain this panel.

<details>
<summary>All movements and source coverage</summary>

| ID | Notes | First quarter | Off-grid onsets | Pitch 100 ms | Exact onset | Named span | Gate span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1742 | 4,113 | 12 | 0 | 62.82 | 2.40 → 2.40 | 0.20 → 0.20 | 0.07 → 0.07 |
| 1811 | 2,070 | 1.058 | 2,050 | 49.78 | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 |
| 1812 | 3,564 | 3.058 | 3,564 | 82.85 | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 |
| 1813 | 5,527 | 0.529 | 5,516 | 77.26 | 0.00 → 0.02 | 0.00 → 0.00 | 0.00 → 0.00 |
| 1817 | 2,071 | 9 | 0 | 61.57 | 9.34 → 6.36 | 2.07 → 0.82 | 0.87 → 0.43 |
| 1818 | 2,232 | 12 | 0 | 61.25 | 6.70 → 12.72 | 1.99 → 5.63 | 1.12 → 3.33 |
| 1819 | 1,321 | 11 | 0 | 79.23 | 13.77 → 6.43 | 4.84 → 0.38 | 2.50 → 0.00 |
| 2127 | 5,387 | 10 | 0 | 62.86 | 8.13 → 7.40 | 1.75 → 1.03 | 1.75 → 1.03 |
| 2131 | 6,500 | 31/4 | 4 | 4.58 | 2.99 → 1.08 | 0.34 → 0.14 | 0.34 → 0.12 |
| 2147 | 7,741 | 9 | 0 | 4.19 | 1.48 → 1.48 | 0.31 → 0.31 | 0.01 → 0.01 |
| 2154 | 8,113 | 3 | 0 | 49.03 | 21.13 → 21.13 | 7.54 → 7.54 | 3.71 → 3.71 |
| 2155 | 5,913 | 7/2 | 64 | 55.34 | 2.46 → 2.17 | 0.29 → 0.36 | 0.14 → 0.17 |
| 2156 | 3,534 | 3 | 0 | 61.05 | 4.91 → 3.79 | 0.57 → 0.19 | 0.49 → 0.14 |
| 2157 | 6,877 | 7/2 | 0 | 55.50 | 41.95 → 20.03 | 18.51 → 8.71 | 12.00 → 5.62 |
| 2415 | 1,445 | 0 | 1 | 81.44 | 2.57 → 5.70 | 0.07 → 0.78 | 0.07 → 0.71 |
| 2416 | 1,386 | 2 | 0 | 89.64 | 6.01 → 6.01 | 0.88 → 0.88 | 0.88 → 0.88 |
| 2417 | 3,517 | 0 | 17 | 83.65 | 17.60 → 17.60 | 3.74 → 3.74 | 2.02 → 2.02 |
| 2504 | 5,535 | 12 | 0 | 86.45 | 15.86 → 15.86 | 3.92 → 3.92 | 3.92 → 3.92 |
| 2505 | 2,381 | 0 | 0 | 59.03 | 49.84 → 49.84 | 10.04 → 10.04 | 17.82 → 17.82 |
| 2506 | 2,784 | 9 | 0 | 78.58 | 7.08 → 4.87 | 0.26 → 0.92 | 0.26 → 0.81 |
| 2507 | 3,579 | 14 | 0 | 80.85 | 6.29 → 6.29 | 0.43 → 0.43 | 0.29 → 0.29 |

</details>

## Reproduction

Run inside a fresh checkout prepared with the pinned acoustic models
and URMP clock weights. Use Linux with Bubblewrap and the local CUDA
environment. The [catalogue verifier](../../scripts/clock_catalogue.py)
uses object metadata only. The [trial](../../scripts/clock_transfer.py)
preserves each attempt and rehashes inputs and exports. Keep every
digest outside the experiment folder before entering the next stage.

```bash
python -m scripts.clock_catalogue
python -m scripts.clock_transfer freeze
python -m scripts.clock_transfer audio --digest "$FREEZE"
python -m scripts.clock_transfer predict --digest "$FREEZE"
python -m scripts.clock_transfer verify --digest "$PREDICTIONS"
python -m scripts.clock_transfer labels --digest "$PREDICTIONS"
python -m scripts.clock_grade "$PREDICTIONS"
```

The [diagnostic script](../../scripts/clock_origins.py) is pinned to
the original run and grades. It checks consistency of the unadjusted
counts on all recordings before publishing any alternative. These
recordings are now development material.

| Receipt | SHA-256 |
| --- | --- |
| Freeze | `3cc242e629873d0f664ac00e84742b5b166488894a011dad87ae23a1cc850729` |
| First predictions | `97dd2e9460bcf270ba19512b68fcc8fb84562426a9e8de7cba48a4988c70a768` |
| First grade | `3684c176c135b7799b8bb5353d6e6487ca094b2e098d124c7ffb01e4fe18bb62` |
| Diagnostic | `8ec502c70f8b09eb7c9498f7209f08452a757425b1c03e4a729d38008b9c38f1` |
