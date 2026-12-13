# Hearing a passage twice

The [Haydn transfer](classical.md) exposed two separate problems. A player
can return to an earlier bar, and a reader can lose count without any change
in the playing. This experiment looks for the first problem. It found two
places in the original 388-bar draft where the ensemble appears to repeat
a phrase. It preserves every written and sounding note.

**This is development.** We designed the detector after inspecting the
Haydn mistakes. A print-only review of the repeat signs provides a useful
comparison but cannot serve as a blind test. The algorithm receives a
score inferred from audio. It has no access to the print, guide, title,
ground truth or performer list. A phrase written twice can sound the same
as a phrase with a repeat sign. We expose hypotheses for a reader to check.

## Agreement within the Haydn draft

A [bar comparison](../../experiments/reprise/structure.py) uses 24 phase
bins per measure, smoothing in time within each measure, and a second
vector of the pitch counts. It considers adjacent phrases from 6 to 192
measures long. A phrase must agree with the second occurrence better than
it agrees with nearby offsets and shorter loops. This discourages treating
a recurring accompaniment as evidence for a repeat sign. Dynamic programming
selects disjoint pairs, charging a fixed cost per pair.

| First pass | Second pass | Candidate period | Paired bars | Pitch agreement | With section | With desk | With desk, exact start and duration |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–8 | 9–16 | 8 | 8/8 | 70.08% | 65.35% | 62.99% | 20.47% |
| 17–57 | 58–98 | 41 | 37/41 | 74.92% | 63.28% | 59.47% | 21.90% |

The periods agree with the spans implied by the two repeat signs in the
print-only traversal. Partial measures at the signs mean these numbers
are **performance bars** in our unfolded draft, distinct from physical
columns on the historical pages. The second pair includes two different
endings. The method withheld bars 30, 41, 48 and 57 of the first pass
and their counterparts from the agreement counts. It cannot say which
differences are deliberate. In particular it offers no license to erase
an unconfirmed ending.

For each supported bar pair, the [matcher](../../experiments/reprise/compare.py)
maximizes the number of one-to-one equal pitches within 1/24 of a bar
and then minimizes the phase difference. The same matches stay fixed
for the stricter checks. Agreement is twice the matching count divided
by all written attacks in both copies of the paired measures. Desk, timing
and duration all coincide on 26 of the first 89 matched pitches and 207
of the next 708. The performances may differ and both readings can be
wrong. This diagnostic measures consistency only.

We ran the same detector on all five DuPage drafts. It returned no
adjacent pair in those versions. Long-distance returns of themes,
transpositions, intervening episodes and partial repeats fall outside the
present search. These matter in Mahler.

## Checks with known answers

We built 240 controlled examples from ten previously used chamber
transcriptions. For each source and each phrase length, sample eight
windows with two bars of neighbouring context on either side. Use the same
window twice. For noisy examples independently drop 12% of the notes,
move onsets by roughly 1/24 bar with probability 32%, and change pitch
by an octave or semitone with probability 7% among surviving notes.
The negative control permutes the second copy's bars with no fixed point
and uses the same disturbance rules. Duration and desk play no role here.
These examples stress the symbolic detector, bypassing the audio analysis.

| Window | Exact location and period, identical copies | Exact location and period, noisy | Any suggestion, permuted |
| --- | ---: | ---: | ---: |
| 6 bars | 78/80 | 69/80 | 0/80 |
| 10 bars | 80/80 | 76/80 | 0/80 |
| 16 bars | 80/80 | 77/80 | 0/80 |

These overlapping windows are dependent. Two repeats were missed even
with an exact second copy. Noisy trials produced suggestions in 226 of the
240 examples, of which 222 had the exact start and period and two more
were within a bar. A shuffled control is easier to distinguish than a
musically deliberate variation.

## Reproduction

The command accepts one or several score ledgers. Omit `--controls` to
use your own ledgers without the historical chamber data. Each output
lists intervals, levels of agreement and acoustic event IDs for paired
and unpaired attacks.

```bash
python -m scripts.reprise \
  outputs/classical/integrated/ledger.json \
  outputs/movement/andante/predictions/integrated/ledger.json \
  outputs/symphony/reassigned-v2/{1,3,4,5}/ledger.json \
  --out outputs/reprise/first --controls
python -m pytest -q tests/test_reprise.py
```

The [runner](../../scripts/reprise.py) used seed 7461 and sealed the
reports with digest
`8d09089d5b497c688115a2f2009b50b8e72a1c24cf47bfc17751c46f40b180b1`.
