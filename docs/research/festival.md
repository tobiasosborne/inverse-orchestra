# Mahler II, Amsterdam 1951

The second complete study volume contains **300 conductor pages, 110
player parts and 58,084 written note events**. The parts occupy 618
pages. The stereo readback runs 71 minutes 36 seconds. Every movement
has an editable concert and transposed score, individual parts,
score MIDI and performance MIDI.

**The music is not ready for rehearsal.** Across the five issued scores
we matched 2,043 of 106,731 MIDI attacks to 58,082 pitched predictions
by MIDI pitch and elapsed onset measured from zero, allowing
1/12 quarter. This comparison ignores the staff, spelling, note length
and absolute bar index.
Pooled F1 was **2.48%**. When we instead aligned a different MIDI
performance to the concert in seconds and asked which pitches sounded
together, pooled F1 was **66.21%**. That comparison drops instrument
identity, multiplicity, bar number and spelling. It gives substantial
credit to long notes. Neither result is a comparison with a complete
printed score.

[Protocol](../../benchmarks/festival.md) · [Sources](../../benchmarks/festival-sources.json) ·
[First and recovery receipts](../../benchmarks/festival-receipts.json) ·
[Book and audio receipts](../../benchmarks/festival-edition.json) ·
[Listening library](study-library.md)

## What is in the volume

Open `outputs/festival/desk/index.html` in the local study bundle to
follow the score with audio, or `outputs/festival/edition/mahler-ii.pdf`
for the bookmarked book. In each movement folder the `parts` subdirectory
contains separate PDFs and MusicXML. The [assembler](../../scripts/festival_book.py)
uses the first integrated instrumental reading for I, II and III. IV
uses the earlier [single featured singer](urlicht.md). V uses the
first **completed recovery** with the independently estimated choral
lines in place of its original generic voice detections. No part of
the paired Andante revision is in this volume.

| Movement | Bars | Written events | Conductor pages | Parts | Player pages | Stereo seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| I · Allegro maestoso | 928 | 17,151 | 102 | 23 | 198 | 1,071.24 |
| II · Andante moderato | 312 | 9,500 | 38 | 21 | 74 | 568.14 |
| III · Scherzo | 585 | 12,727 | 57 | 20 | 112 | 630.06 |
| IV · Urlicht | 106 | 1,078 | 7 | 19 | 25 | 239.02 |
| V · Finale | 835 | 17,628 | 96 | 27 | 209 | 1,787.18 |

Two heard attacks in IV remain unplaced. The other four assembled
ledgers retain every selected event in writing. The two unpitched
events in I are outside the MIDI pitch test. The complete input
recordings total 4,334.36 seconds. Readback follows the inferred score
clock and its release tails. A difference in leading or trailing
silence is possible.

The [readback](../../scripts/study_performance.py) uses the written
notes and their recording-derived velocities with [measured
instruments](colours.md), a causal hall model and [wordless
voices](cantabile.md). The choir has four simulated singers per
section. Voice I and II denote soprano and alto. Low voices I and II
denote tenor and bass. The final movement's `choir.wav` and
`orchestra.wav` sum to `ensemble.wav` within one millionth after
quantization. These are separate synthesized parts. No concert
waveform is used during this rendering.

The book includes 390 suggested dynamics and 593 hairpins derived from
the shared mixture. They need review by musicians. LilyPond initially
reported compression of 1.5 staff spaces on one page of II and 0.6
on one page of IV. We [reduced the vertical margins](../../scripts/score_spacing.py)
by 2 mm on either side, retaining the score, all parts and original
layout files. All final pages compiled without warnings. The publication
audits read the MusicXML and MIDI again. PDF checks cover identity,
page size, page content streams and page counts. They cannot establish
that every glyph is legible or that the inferred notes are correct.

## Three new inputs and an interrupted attempt

We used [Liber Liber's Amsterdam catalogue](https://liberliber.it/autori/autori-m/gustav-mahler/sinfonia-n-2-in-do-minore-auferstehungssinfonie/page/2/).
Otto Klemperer conducts the Concertgebouw Orchestra with the Amsterdam
Toonkunstkoor, Kathleen Ferrier and Jo Vincent at the 1951 Holland
Festival. The digital source is listed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Keep recordings, weights, derived performances, local scores and
external references outside Git for noncommercial research.

We had already used the [Andante](andante-transfer.md) and
[Urlicht](urlicht.md), and studied the same symphony with
[another orchestra](symphony.md). Before downloading the other three
movements, we fixed the code, listener settings, weights, alternatives,
selection rule and installed environment. The source server supplied
FLAC in all three cases. The orchestral worker had readonly access to
an anonymous, untagged waveform, the declared software and weights,
and no network or other recordings. It wrote to new output and cache
directories. The four-part experiment in V receives the additional
assumption that a choir may be present.

For the first attempt at V, the host reported exit 143. Its log ended
after the 1,152-second chunk. Neither observation establishes a cause.
Those two details come from the execution record, outside the forecast
seal. **All six orchestral attempts and the separate choir reading
are failures, with zero credit.** The worker had written no notes or
acoustic cache entries. We preserved the directory, issued explicit
failure records and sealed them. A separate recovery used identical
settings and input hashes for all 175 declared inputs. It completed
without changing the original, consulting either grade or modifying a
model. It is a second attempt. We retained both sets of grades.

The original phase alternatives on III failed on the pickup bug
described in the [Andante experiment](andante-reading.md). They remain
two failures even after correcting the code. Four other readings on
III succeeded. The protocol is a new-recording test of familiar music,
with substantial prior same-work exposure.

## Original diagnostic before adding the choir

The full reference is [Junji Miki's MIDI realization](https://gustavmahler.com/midi.html).
It is a separate performance with its own count-in, gates, doubling
and possible edition differences. The [primary measure](../../scripts/festival_grade.py)
matches MIDI pitch and elapsed onset from zero with tolerance 1/12
quarter. Identical pitches remain separate events. The literal column
requires exact elapsed position and the centred columns remove the
first attack coordinate independently on both sides before comparing
the indicated fixed multiplier of the estimated timeline. All entries
are F1 percentages. The primary method is `integrated` for each
movement. A missing prediction receives zero even where the failed
record only contains a failure string.

| Movement and arm | Elapsed hits / predicted / reference | Elapsed | Literal | Centred ½ | Centred 1 | Centred 2 | Aligned frames |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| I · integrated | 334 / 17,149 / 27,273 | 1.50 | 1.37 | 2.10 | 1.38 | 1.22 | 64.87 |
| I · phase | 334 / 17,149 / 27,273 | 1.50 | 1.37 | 2.10 | 1.38 | 1.22 | 64.87 |
| I · lengths | 334 / 17,149 / 27,273 | 1.50 | 1.37 | 2.10 | 1.38 | 1.22 | 65.49 |
| I · shorter | 438 / 17,149 / 27,273 | 1.97 | 1.67 | 1.22 | 2.17 | 1.66 | 64.69 |
| I · shorter-phase | 439 / 17,149 / 27,273 | 1.98 | 1.66 | 1.22 | 2.17 | 1.66 | 64.69 |
| I · longer | 233 / 17,149 / 27,273 | 1.05 | 0.90 | 1.19 | 1.03 | 0.63 | 64.76 |
| III · integrated | 404 / 12,727 / 16,861 | 2.73 | 2.60 | 1.68 | 0.37 | 0.07 | 57.95 |
| III · phase | Failed | 0 | 0 | 0 | 0 | 0 | 0 |
| III · lengths | 404 / 12,727 / 16,861 | 2.73 | 2.60 | 1.68 | 0.37 | 0.07 | 59.26 |
| III · shorter | 1,337 / 12,727 / 16,861 | 9.04 | 8.81 | 1.39 | 0.72 | 0.11 | 58.56 |
| III · shorter-phase | Failed | 0 | 0 | 0 | 0 | 0 | 0 |
| III · longer | 169 / 12,727 / 16,861 | 1.14 | 1.12 | 0.68 | 0.05 | 0.04 | 56.88 |
| V first · all six | Failed | 0 | 0 | 0 | 0 | 0 | 0 |
| V recovery · integrated | 774 / 17,175 / 51,453 | 2.26 | 1.74 | 0.96 | 1.24 | 0.53 | 68.90 |
| V recovery · phase | 774 / 17,175 / 51,453 | 2.26 | 1.74 | 0.96 | 1.24 | 0.53 | 68.90 |
| V recovery · lengths | 774 / 17,175 / 51,453 | 2.26 | 1.74 | 0.96 | 1.24 | 0.53 | 69.53 |
| V recovery · shorter | 487 / 17,116 / 51,453 | 1.42 | 1.01 | 1.30 | 0.94 | 1.14 | 68.35 |
| V recovery · shorter-phase | 492 / 17,116 / 51,453 | 1.44 | 1.02 | 1.30 | 0.95 | 1.18 | 68.35 |
| V recovery · longer | 395 / 17,175 / 51,453 | 1.15 | 0.94 | 1.48 | 0.61 | 0.15 | 69.19 |

The first choices for I, III and recovery V produced 2,784, 1,753
and 2,505 quarters respectively. They average very nearly three
quarters per bar throughout. Even perfect matching of the available
attacks could reach only 77.21%, 86.03% and 50.05% respectively on
elapsed onset F1. Doublings and missed lines matter especially in V.
Changing only the inferred lengths leaves the onset test unchanged
by construction. The shorter reading of the finale loses 59 attacks
at placement as the available grid changes.

## Checks on the issued scores

After publication we [tested all five delivered ledgers](../../scripts/festival_checks.py),
including the revised finale with 1,017 written vocal events instead
of 564 generic vocal detections. We re-audited the concert MusicXML,
the score MIDI and the matching ledger, and checked the conductor PDF
hashes. This is post hoc development. It does not replace the first
tests above.

| Movement | Elapsed hits / predicted / reference | Elapsed F1 | Aligned frame hits / predicted / reference | Aligned F1 | Linear time | Shift 30 s | Best wrong pitch |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| I | 334 / 17,149 / 27,273 | 1.50 | 17,694 / 25,650 / 28,905 | 64.87 | 28.43 | 15.14 | 34.48 |
| II | 495 / 9,500 / 9,950 | 5.09 | 8,329 / 12,734 / 12,397 | 66.28 | 25.56 | 18.47 | 31.46 |
| III | 404 / 12,727 / 16,861 | 2.73 | 8,166 / 12,840 / 15,342 | 57.95 | 21.54 | 12.83 | 27.25 |
| IV | 29 / 1,078 / 1,194 | 2.55 | 3,631 / 4,888 / 5,642 | 68.96 | 19.77 | 14.32 | 24.58 |
| V | 781 / 17,628 / 51,453 | 2.26 | 30,844 / 42,779 / 46,236 | 69.30 | 22.02 | 17.55 | 36.97 |

Frame values sample at five times per second. The alignment is
estimated from the full reference and the original audio, without
using any of the transcribed notes. The linear control stretches the
whole movement once. The 30-second reference displacement wraps around
and preserves the pitch inventory. The last column takes the highest
aligned F1 after shifting the reference by ±1, ±6 or ±12 semitones.
These are checks of pitch presence in seconds. None awards credit for
a correct staff or tests a literal bar grid.

In V, replacing the generic voices raised the elapsed matches from
774 to 781 while adding 453 events. On the aligned measure, the
pre-replacement score had 68.90% and the issued score 69.30%. An
improvement in this proxy does not establish a correct choral score.

## Singing in the finale

The [fixed four-line reader](choir-read.md) first ran on DuPage.
Replaying the isolated transfer code there reproduced all six stored
arrays. The [supplementary evaluation](../../benchmarks/festival-voices.md)
was defined after acquisition, before the Amsterdam choir inference.
It also records the original failure as zero. The recovery received
individual mixture, left, right, pitch-raised and pitch-lowered view
files. All five contained pitched observations. The worker module
included the unused host grader's MIDI identifier, but the worker
had no binding for the MIDI or grade files.

| Amsterdam recovery | Aligned pitch-set F1 | Multi-pitch F1 | Linear | Shift 30 s |
| --- | ---: | ---: | ---: | ---: |
| Solo listener | 29.42 | 28.21 | 3.39 | 1.95 |
| Raw votes | 37.37 | 41.26 | 3.99 | 3.86 |
| Raw votes with matched frame budget | 45.16 | 52.98 | 5.42 | 5.09 |
| Four-line reader | 54.10 | 59.88 | 6.28 | 5.23 |

The matched budget is taken from the combined prediction across the
whole piece. It is a control for where notes are placed. The four-line
reader matched 2,720 out of 3,895 estimated and 6,161 expected pitch
cells. At 364 of 2,127 voiced instants the entire pitch set agreed.
It called voices in 486 of 6,828 silent instants. Pooling pitches drops
1,034 unison cells. Four slots cannot represent 536 additional distinct
pitches in this realization. Even with free unisons, the monophonic
staff limit misses at least 88, 212, 601 and 625 pitch cells in soprano,
alto, tenor and bass respectively. The two limits overlap.

Matching the vocal role as well as pitch left **1,913 hits and 34.50%
F1** against 7,195 role-pitch cells. The four role scores were 41.09%,
39.28%, 29.39% and 26.88%. In follow-up controls, assigning pitches
from highest to lowest starting with soprano gave 24.22%. Assigning
them in order to the closest of the four register centers gave 32.80%.
The mean over all 24 fixed permutations of the inferred roles was
15.35%. Only the unpermuted assignment reached the original result.
With linear timing the role score was 3.17%, and with a 30-second
displacement it was 2.72%.

The [placement step](../../symphony/chorus.py) wrote all 295 soprano,
360 alto, 239 tenor and 123 bass events. Replaying those written spans
on the inferred clock gave 54.08% pitch-set and 34.54% role-pitch F1
under the same external alignment. These figures do not measure correct
written durations, words, divisi, solo assignments or downbeats.

## Receipts and local reproduction

The [experiment record](../../benchmarks/festival-receipts.json)
lists source revisions and SHA-256 commitments. The grade entries
are hashes of the corresponding grade directory's `seal.json`.
Each seal contains the digest of the actual report. The separate
[post-publication diagnostic](../../benchmarks/festival-supplements.json) of the assembled book was sealed as
`434b48a6d7701664e64831b0f9e715b665dc2c3e738880aaf40286f957cbee1c`.
The book SHA-256 is
`3f8404194b11a3a1d6febfeb3e162d3b53ab0964be3b9d0017f2d8294b2f3e26`.

Use the [original pre-acquisition code](../../scripts/festival.py)
at the listed revision and a fresh run name for a new study. Run
`plan`, `acquire` and `read` in order. Supply the digest printed by
the preceding step, retained separately. The colour and choral models,
source archives and the installed GPU runtime are local requirements.
Only an interrupted run may use `seal-partial`. For V the complete
recovery was issued by calling `scripts.festival.read` with the same
acquisition and a separate output directory. New trials cannot restore
unheard status to these recordings.

```bash
python -m scripts.festival plan 3 --name fresh
python -m scripts.festival acquire 3 --name fresh --digest "$FREEZE"
python -m scripts.festival read 3 --name fresh --digest "$AUDIO_SEAL"
python -m scripts.festival_grade outputs/festival/fresh/3 "$FORECAST" \
  runs/festival/fresh/3/performance.wav --out outputs/festival/new-grade/3
```

To build a new local copy from the original bundles, use a separate
checkout with the registered prediction inputs. The following commands
use the fixed output paths under `outputs/festival`. The selection,
edition, readback and desk directories must be new, and generating the
book again refuses to overwrite a volume. Keep the existing release
in its original location for the [archived verification](../evaluation.md#verifying-a-result-after-the-software-changes).
The original second and fourth conductor scores also received the
margin correction described above.

```bash
for i in 1 2 3 4 5; do
  python -m scripts.festival_book part "$i" --workers 4
  python -m scripts.study_performance --festival "$i"
done
python -m scripts.festival_book book
python -m scripts.festival_book desk
```

The separate command `python -m scripts.study_library` builds an index
across releases. It requires the other [local studies](study-library.md)
and only includes Amsterdam when its ten movement files and book exist.
To check the exact registered volume with the original published PDFs
and [receipts](../../benchmarks/festival-edition.json), run
`python -m scripts.festival_checks --out outputs/festival/new-check`.
Regenerated PDF metadata can change file hashes. The original orchestra
runs reported 758.6, 418.5 and 1,071.5 seconds on one RTX 3090 for
I, III and recovery V respectively, before auxiliary choir inference,
publication or playback. The five readbacks ran independently on CPU.
