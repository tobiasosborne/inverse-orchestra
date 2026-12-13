# Mahler II, Movement III · A single-reader print sample

One AI reviewer prepared the partial answer key independently of the
predictions. The [selection rule](../../benchmarks/scherzo-print.md)
was fixed before reading the notes. That reviewer did not open the
recordings, draft scores, MIDI, inferred events or earlier grades.
There was no human or second independent transcriber. The grading
results below come from a separate comparison after the answer key
and forecasts were frozen.

The corrected sample accounts for all 84 preselected part-and-bar cells: 81 covered and three explicitly omitted. Its 176 ordinary written attacks are below the aspirational range because the predeclared selection did not change. Forty-eight covered cells have no new attack; some of these contain a note tied from an earlier cell and are not claims of acoustic silence. Most of the movement and orchestra remain outside this sample. The local sample and its omissions, provenance, source images and review notes are not versioned.

The primary source was the locally available [first-edition orchestral-score reprint](https://imslp.org/wiki/Symphony_No.2_(Mahler,_Gustav)) used in the earlier [reference study](mahler-reference-grader.md), SHA-256 `e56f9fb7f1e6507483b8cee8d806e722d95d9be8a8c265adf509dcd0e7d5d3f6`. Locally held individual violin, cello, flute, bassoon and trombone prints were compared where available; source links and hashes for most are in that earlier study. The first-bassoon part used here has SHA-256 `8d9562495992e4b28815f53489a8180d1c78a20cc611090054f2f66ffd25b63b`; an individual source URL for that local file was not established in this offline task. No separate first-horn part was available. The score and parts are related sources, not independent editorial traditions; the scan's public-domain identification follows the existing catalogue and earlier study. The local manifest identifies the exact files used.

One initial physical-bar index mistakenly counted a stem as a barline. This was caught before grading by comparing a chain of first-trombone part rest counts and rehearsal labels to the full score. The provisional draft, index, selection and their hashes remain in `runs/scherzo-print/superseded/`. The corrected index and selection apply the unchanged rule. The part-based chain checks movement-wide rehearsal anchors and the final span; it is not a second review of each individual score barline. A score/part disagreement affecting the second violin, a grace attack without a definite metrical onset, and a horn tie whose complete duration was not resolved account for the omitted cells. The omissions are fully recorded in the private reference.

The sample counts the first physical printed interval, including the initial fragment, and does not expand repeats. Its metrical values are nominal notation: the schema does not record physical bar lengths, so a covered pickup does not imply a full-length bar. Note spellings are concert-pitch spellings, including transposition of Horn in F; ties are joined. Tuplets use exact rational written durations. Divided string staves are preserved, including duplicate pitches where multiple divisions are explicitly indicated. Unmeasured tremolo is represented by one written span per pitch and division, not by a guessed number of acoustic attacks. Certain later parts print different local meter; the sample does not establish a common performance clock for their ties.

The existing `scripts/mahler_reference_grade.py` grader uses absolute ordinal bars and scores only covered cells. It does not penalize predictions outside those cells, model rests as events, or infer performance alignment. Exact-written scores require matching meter; pitch/onset scores have different requirements. Any source-to-prediction mapping and any section aggregation must be fixed separately. A section projection must have complete source coverage for every member in each projected section/bar. Compare a performed score only with explicit assumptions about pickup numbering, local meter, ties, grace notes, divisi, tremolo and performance structure; no clock shift is part of this reference.

The sample SHA-256 is `785be69a3e14733cf66d278f47ab6922f9e582dc01e01052927394083fbbb801` and the corrected selection SHA-256 is `08ca106820d26644f9ce88cb77a781e92835c0658a8b9c8aae375b5b48e858f9`. The original private manifest's SHA-256 is `29dbc87c4173fb1fb0774365cbb56421c6628ad8950f929f9df7acbf90f3c819`. The original manifest and test snapshot are preserved locally. A release manifest, SHA-256 `b803d92947205f66edbd0a251b7ee6a4e3669124891bfb6a91f66d3d8347eb4f`, updates only the test file's hash after Ruff whitespace formatting; the reference, selection, validator and source hashes are unchanged. The two test files' parsed Python syntax trees match. With the private artifacts present, verify the release manifest and complete coverage/omission partition from the repository root:

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
sha256sum --check runs/scherzo-print/SHA256SUMS-release
python -m scripts.scherzo_print_validate \
  --sample runs/scherzo-print/reference.json \
  --sample-sha256 785be69a3e14733cf66d278f47ab6922f9e582dc01e01052927394083fbbb801 \
  --selection runs/scherzo-print/selection.json \
  --selection-sha256 08ca106820d26644f9ce88cb77a781e92835c0658a8b9c8aae375b5b48e858f9
python -m pytest -q tests/test_scherzo_print_validate.py
```

The validator checks the selection formula, digest binding, complete-cell partition, rational time, and agreement between pitch and spelling. Its synthetic tests exercise the historical grader's API without using source-derived notes or predictions. Those checks cannot establish that the manually read notes, editorial lineage, physical counting, or performance conventions are correct.

## What the two sealed readers recovered

The [six first attempts](../../benchmarks/festival-receipts.json) were
fixed before this source review. The [additional study](../../benchmarks/scherzo-revision.md)
was designed after a MIDI comparison, including the choice of a shorter
unit. Its [twelve further readings](../../benchmarks/scherzo-revision-first.json)
were fixed before the new print cells were scored. They include
re-exports of the original and shorter readings. Both reproduced the
earlier counts exactly. No bar offset, part permutation or pitch shift
was fitted to the sample.

**The first score has zero exact matches.** It contains 585 physical
measures versus 582 in the corrected print index. The signature
disagrees in every covered cell. Its eight correct pitch-onsets at
the right desk, bar and offset are counted before checking the
signature. That leaves a large timing and assignment problem, even
if the meter requirement were dropped.

| Reading | Predictions in scope | Pitch in right bar and part | Also onset | Also signature | Also length | Also spelling | Exact F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First integrated | 126 | 32 | 8 | 0 | 0 | 0 | 0.00% |
| First longer unit | 129 | 32 | 7 | 0 | 0 | 0 | 0.00% |
| First shorter unit | 133 | 33 | 16 | 16 | 3 | 3 | 1.94% |
| Shorter, pickup repair and phase | 133 | 33 | 16 | 16 | 3 | 3 | 1.94% |
| Shorter, length treatment only | 133 | 33 | 16 | 16 | 14 | 14 | 9.06% |
| Shorter, phase and length | 133 | 33 | 16 | 16 | 14 | 14 | 9.06% |
| Shorter, also revised key | 133 | 33 | 16 | 16 | 14 | 14 | 9.06% |
| **Shorter, also explicit spelling** | **133** | **33** | **16** | **16** | **14** | **14** | **9.06%** |

The initial length control and all six revised native-unit readings
also scored zero. Two initial phase alternatives failed before
export on the pickup bug. Each counts as zero. The [subsequent
repair](andante-reading.md) corrected the exception. The 11 additional
strict hits on the shorter clock come from the length treatment.
Neither phase nor spelling added a single exact hit there.

The first ledger has 12,727 written notes. Of these, 5,037 belonged
to other desks and 7,564 to mapped desks outside the sample. On the
shorter clock those counts were 5,059 and 7,535. That clock had
69 correct signature cells out of 81. Trombone I is missing. In the
main follow-up, all 14 exact events are strings, with eight of
44 Violin I, four of 31 Violin II and two of 53 cello notes. The
remaining 48 reference attacks on flute, bassoon, horn and trombone
had zero exact hits.

Use the [receipts](../../benchmarks/festival-supplements.json)
to check the reported results. The [comparison](../../scripts/scherzo_grade.py)
checks the source and both prediction releases before loading the
answers. With the local original files, run the following to issue a
new grade directory.

```bash
python -m scripts.scherzo_grade \
  785be69a3e14733cf66d278f47ab6922f9e582dc01e01052927394083fbbb801 \
  08ca106820d26644f9ce88cb77a781e92835c0658a8b9c8aae375b5b48e858f9 \
  --out outputs/festival/scherzo-print-check
```

## Why three extra bars do so much damage

The final count of 585 inferred bars versus 582 in our physical index
conceals changes of direction. To diagnose them, we compared the frozen
shorter-unit revision to the full MIDI realization. This comparison
uses the answers to find translations. **It gives no new score credit.**
We collapsed exact simultaneous copies of a pitch on both sides, kept
the estimated events fixed in each consecutive 12-bar block, and tried
offsets from −16 to +16 quarters in half-quarter steps. Within each
offset window, equal pitches may match once within 1/12 quarter. The
MIDI and the printed edition need not use the same initial rests,
duration conventions or physical numbering.

| Predicted bars | Start in the recording | Best shift added to estimated quarters | Median unshifted F1 | Median fitted F1 |
| --- | ---: | ---: | ---: | ---: |
| 1–12 | 0:03.7 | +8 | 0.0% | 64.5% |
| 13–276 | 0:17.5 | +8½ | 11.2% | 80.6% |
| 277–288 | 4:48.8 | +4 | 10.5% | 13.4% |
| 289–312 | 5:02.7 | −2 | 8.5% | 34.4% |
| 313–336 | 5:31.4 | −3½ | 7.1% | 44.7% |
| 337–480 | 5:59.7 | −5 | 10.4% | 77.3% |
| 481–585 | 8:29.6 | −2 | 6.6% | 61.7% |

The displacement appears in the first block. The strongest early
offset then persists over **22 blocks**. It breaks down around 4:49.
The leading two offsets for bars 277–288 differ by just 0.14 percentage
points, so an exact transition time is unsupported. By 6:00 the
leading offset differs from the earlier plateau by 13½ quarters, or
nine 3/8 bars. A second change appears around 8:30. Since neighbouring
windows may use some of the same reference attacks, the fitted results
cannot be pooled into one movement grade.

A separate search over integer bar shifts in the print sample also
gave incompatible offsets. The first pair contained no target attacks.
The remaining five pairs favored +12, +4, −5, +5 and −3 bars for
pitch-onset matches. The first value hits the search boundary. In
bars 465–466 the best offset matched only five out of 71 source
attacks. This is weak evidence for any translation in that window.

The [diagnostic](../../scripts/scherzo_drift.py) used a preliminary
lag histogram to motivate the search, then recomputed every block
with one-to-one matching. It did not change any prediction. Run
`python -m scripts.scherzo_drift --out outputs/festival/lag-check`
with the original local grading inputs. The diagnostic seal is
`a46c49a511b2c8a3839d97ff9730507533ee12c8171094ddb98744df84747726`.

A [follow-up study](count-disputes.md) locates relative count changes
without MIDI by matching the two concert recordings. It brackets
the transitions near 4:49 and 8:30 without identifying a correct score.
