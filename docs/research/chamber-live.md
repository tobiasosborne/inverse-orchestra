# Live wind quintets on a new recording corpus

The [fixed protocol](../../benchmarks/chamber-live.md) selects nine complete MusicNet recordings. All three works are wind quintets by Giuseppe Maria Cambini. The metadata gives about 43 minutes of music, recorded by Soni Ventorum Wind Quintet. The current inventory was prepared from catalogue metadata alone. No target audio, alignment payload, MIDI or printed score has been opened.

## Results on unfamiliar performances

**Keep the original reader as the baseline.** The large improvement on
[previously examined URMP mixtures](metre-rank.md) did not transfer to
these nine complete live performances. Exact pitch and onset within 100 ms
reached **84.71% F1**. On the very same attacks, the new clock reduced
elapsed pitch-onset F1 from 24.23% to 17.71% and reduced the primary
source-MIDI gate score from **4.71% to 2.82%**. Most of the regression came
from one movement, 2077, whose pickup was replaced by a full measure
with leading rests. The pulse stayed close and the absolute count moved
by two quarters.

The new clock was fitted on all 26 URMP works. Its settings and the
[entire input declaration](../../benchmarks/chamber-live-freeze.json)
were fixed in advance. We hid MusicNet's group model from the primary
pitch-only reader. Each recording and information budget ran in its own
offline environment. All 54 attempted scores, editable MusicXML and MIDI
exports passed their internal checks. We [published the forecast
seal](../../benchmarks/chamber-live-forecast.json) in commit `184ae48`
before acquiring any performance annotations or score archive.

All F1s and accuracy rates in these tables are percentages. We average
movements equally within each work, then the three works equally. The
paired 95% resampling intervals use 20,000 draws over just three works,
so their interpretation is descriptive. All changes below are in points.

| Pitch-only reading | Original | Ranked | Change | Interval |
| --- | ---: | ---: | ---: | ---: |
| Pitch and onset within 100 ms | 84.71 | 84.71 | 0.00 | [0.00, 0.00] |
| Exact elapsed quarter onset | 24.23 | 17.71 | −6.52 | [−22.26, 2.69] |
| Also match MIDI gate | 4.71 | 2.82 | −1.89 | [−5.96, 0.32] |
| Instead match nominal note value | 11.36 | 8.29 | −3.06 | [−10.97, 1.81] |
| Clock accuracy within ⅛ quarter | 16.28 | 7.89 | −8.39 | [−24.74, 0.00] |

In pooled counts the primary reader found 20,758 correct acoustic attacks
among 23,510 proposals and 24,820 annotations. The original clock wrote
23,503 events and the ranker wrote 23,507. There were 1,297 and 911 exact
MIDI gate matches respectively. Timing choices dominate the effect of
the four-note difference. Across the reference, 1,592 events share the
same pitch and quantized onset with at least one other note beyond the
first occurrence. All copies count. A pitch-only reader has little basis
for inferring the number of unison players.

| Movement | Reference attacks | Acoustic F1 | Elapsed onset | Also gate | Instead named length | Median gate / named | Off-grid spans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2075 | 4,219 | 80.31 | 75.61 → 75.46 | 14.72 → 14.80 | 40.97 → 40.71 | 0.995 | 2,059 |
| 2076 | 1,180 | 71.54 | 4.06 → 3.30 | 0.42 → 0.17 | 1.10 → 0.59 | 0.981 | 770 |
| 2077 | 2,379 | 89.66 | 78.91 → 13.05 | 19.41 → 1.71 | 36.47 → 4.31 | 0.961 | 1,105 |
| 2078 | 3,726 | 89.64 | 22.08 → 22.08 | 4.83 → 4.83 | 12.06 → 12.06 | 0.883 | 2,088 |
| 2079 | 1,690 | 85.23 | 4.60 → 4.60 | 0.48 → 0.42 | 0.79 → 0.73 | 0.883 | 1,258 |
| 2080 | 3,037 | 89.25 | 16.86 → 16.86 | 1.40 → 1.40 | 7.38 → 7.38 | 0.883 | 2,208 |
| 2081 | 3,195 | 91.58 | 3.18 → 3.31 | 0.67 → 0.32 | 1.27 → 1.34 | 0.885 | 1,746 |
| 2082 | 2,159 | 75.85 | 5.93 → 5.97 | 0.19 → 0.24 | 1.04 → 1.04 | 0.990 | 1,584 |
| 2083 | 3,235 | 89.33 | 6.83 → 14.73 | 0.25 → 1.52 | 1.11 → 6.48 | 0.883 | 2,315 |

The source MIDI and sample annotations agree to at least 99.93% F1 on
instrument, pitch and quarter onset. The same match rate remains when
we interpret `end_beat` as a length. Treating it as a final coordinate
always scores below 0.24%. Nevertheless, 15,133 of 24,820 events have a
position or length outside the 24-tick grid even after the serialization
allowance. Only 240 have an unrepresentable onset. All remain in the
symbolic denominator. None of the median gate ratios exceeded our warning
bounds, but many individual playback lengths have no literal printed
equivalent. Another 574 events lack a recognized nominal length. The
predeclared score measures precise MIDI agreement. The nominal lengths
and onset-only results help distinguish convention from counting errors.
All sample times were usable and no malformed rows were encountered.

Only 9,687 of 24,820 gates (39.03%) can be represented exactly under
the declared test. Removing Quintet 1 changes the mean onset difference
to approximately +1.35 points, removing Quintet 2 gives −9.78 and removing
Quintet 3 gives −11.13. Movement 2077 drives the direction of the aggregate.

Only 2077, 2080 and 2083 passed complete source reconciliation for the
nominal MIDI bar check. Their aggregate nominal bar results cannot stand
for the whole panel. No independently corroborated native print bars are
available. No arm was selected by a grade.

### Instrument attribution

The [grouping network](https://huggingface.co/kobimusic/dettato-grouper#training-data)
declares MusicNet exposure. Both grouped readings are therefore
secondary. An unordered player list improves assignment in this sample.
The title, roster order, movement number and the score are unavailable.

| Information | Pitch at 100 ms | Also section | Exact section onset by clock | Also gate | Also named length |
| --- | ---: | ---: | ---: | ---: | ---: |
| Infer roster | 84.38 | 59.83 | 16.55 → 11.57 | 4.26 → 2.56 | 9.85 → 6.69 |
| Supply roster | 84.37 | 70.98 | 19.60 → 13.43 | 4.99 → 2.91 | 11.59 → 7.77 |

### Diagnostic after the first grade

We asked how many performed attacks the inferred clock locates within
⅛ quarter of their annotated positions. We then let a diagnostic use
the **answers** to adjust one global offset per recording, followed by
one global scale and offset. The [script](../../scripts/live_clock_audit.py)
tests offsets from −8 to +8 quarters at 24 steps per quarter, preferring
the smallest absolute shift in a tie. Eleven fixed scale candidates span
¼ to 4. The estimates never enter the reader.

| Access to reference timing | Original | Ranked |
| --- | ---: | ---: |
| None | 16.28 | 7.89 |
| Best single offset | 46.83 | 55.25 |
| Best single rate and offset | 86.43 | 83.88 |

This upper diagnostic reveals a simpler failure hidden by the aggregate.
On many movements the inferred rate is stable, but the written unit or
the first count is wrong. Even using the reference, 2080 and 2082 have
substantial residual drift. We should test the scale and the count from
the first sounding event separately while retaining plausible full-bar
rests and pickups for the edition. These nine recordings are now
development examples for that work.

## Sources and eligibility

| Source | Finding from the catalogue or terms | Role |
| --- | --- | --- |
| [MusicNet v1](https://zenodo.org/records/5120004) | John Thickstun, Zaid Harchaoui and Sham M. Kakade publish aligned labels, a catalogue and the source MIDI archive. The deposit declares CC BY 4.0. The official main archive is about 11.1 GB. | Primary panel and reference archive. |
| [Pinned MusicNet mirror](https://huggingface.co/datasets/DreamyWanderer/MusicNet/tree/15078b3037afe83bdcacb9cea14232e4debffd2b) | Nine individual WAVs totaling 455,459,850 bytes and nine separately addressable CSVs. The inventory pins the LFS SHA-256 for each WAV and the Git blob ID and size for each CSV. | Selective acquisition. |
| [Oliver Seely's catalogue](https://www2.csudh.edu/oliver/clarmusi/clarmusi.htm) | Lists a full score and separate movement MIDI links for all three works. The MusicNet catalogue credits Seely as its MIDI transcriber for these rows. | Independent metadata support. Exact file, repeat and edition correspondence require grade-side checks. |
| [International Double Reed Society score catalogue](https://www.idrs.org/scores/Lehrer2/Cambini/Introduction_Cambini.html) | Charles-David Lehrer's digital edition is made from early sources. Its public catalogue lists source scores and parts. The catalogued digital engraving format is Finale. | Potential native-bar witness after seal and rights review. A verified MusicXML equivalent is still needed for automatic native grading. |
| [TRIOS](https://zenodo.org/records/6797837) | Public score-aligned real-instrument trio data under an attribution, noncommercial and share-alike licence. The 2012 release is a small excerpt corpus. | Excluded from the complete-movement panel. |
| [SOLID](https://huggingface.co/datasets/solid-audio/orchestral-stems-score-aligned) | Provides aligned chamber MusicXML and audio on its evaluation subset. Access requires a form and acceptance of a time-limited evaluation licence. | Excluded under the public, no-acceptance requirement. |

MusicNet also catalogs the four movements of Beethoven's Wind Octet and movements from Mozart's Clarinet Quintet. They are possible separately planned reserves, with the same grouper-exposure concern. Beethoven's octet shares the credited ensemble. They do not enter this panel or substitute for failures. The MusicNet release notes that recording sources have their own rights and credits. The study keeps WAVs, annotations and scores local and uses source links and aggregate results in public reports. [MusicNet release and credits](https://zenodo.org/records/5120004)

## Exposure audit

The earlier [MusicNet violin/piano transfer](../../benchmarks/external-duet.md) uses Beethoven accompanied violin works. The [solo violin study](../../benchmarks/phrase.md) uses three Bach works. The [piano transfer](../../benchmarks/hammer-transfer.md) and [piano tuning study](../../benchmarks/piano-tuning.md) select solo piano. The [adaptation study](../../benchmarks/adaptation.md) uses string quartet material and MusicNet reference labels only where canonically associated with quartet audio. The [quartet clock study](../../benchmarks/quartet_clock.md) selects other scores, and the [denominator study](../../benchmarks/denomination.md) uses OpenScore Lieder and string quartets. The current three works are outside those selection pools. The cached OpenScore catalogue trees and the [URMP catalogue](../../benchmarks/urmp.json) contain no Cambini entry. The local ranker has used the [URMP chamber panel](chamber-transfer.md), which has different works and recordings. This establishes project-level work separation.

The Dettato transcriber card describes synthetic training recordings with solo instrument audio from URMP. Its repairer card describes internal synthetic training. Neither lists MusicNet. Beat This describes its corpus list, which does not name MusicNet as a corpus. No complete verification of every original recording or duplicate in upstream training is available. The Dettato grouper does name MusicNet. Because the nine Cambini recordings are in MusicNet's standard training archive, corpus-level grouper exposure is known. The ungrouped primary uses only the repaired notes before the grouper and does not use group embeddings, probabilities, track output or a supplied roster. The grouped arms remain informative as a comparison of clocks conditional on exposed acoustic grouping. [Dettato transcriber](https://huggingface.co/kobimusic/dettato/raw/main/README.md) · [Dettato repairer](https://huggingface.co/kobimusic/dettato-evidence#training-data) · [Dettato grouper](https://huggingface.co/kobimusic/dettato-grouper#training-data) · [Beat This training release](https://zenodo.org/records/13922116)

## What the archive can verify

The top-level MusicNet MIDI archive is 2,601,302 bytes and has a publisher MD5 in the inventory. Zenodo's preview reports that it cannot display this archive's members. The movement-level paths, presence of time signatures and correspondence to the nine aligned labels remain to be checked after reference release. Public score listings establish that a native-bar witness exists in principle. They do not establish that its engraving, repeat order or sound-continuing ties match the aligned performance. No bar, key or notation information has entered inference or this preparation report. [Publisher archive listing](https://zenodo.org/records/5120004) · [Score catalogue](https://www.idrs.org/scores/Lehrer2/Cambini/Introduction_Cambini.html)

The grader distinguishes raw symbolic MIDI gate lengths from nominal written duration names. It checks the source MIDI independently for agreement with the declared note-on quarter and each interpretation of `end_beat`. It preserves ambiguous MIDI releases as missing spans, unique tick origins and explicitly declared meters. Fully reconciled metadata can support a nominal MIDI grid. A separately reviewed, fully reconciled MusicXML score can support literal written bars. Printed values remain unavailable wherever that check fails or the independent score is missing. This does not reduce the primary CSV denominator.

## Reproducing the trial

Run the catalogue verification from the repository root. It requests metadata only. The round runner freezes the exact source, model and settings files for a fresh ignored run inside the checkout. The listening worker receives one private audio snapshot and a roster value. The ungrouped worker uses the detector and repairer and has no grouping weights in its workspace. [Round runner](../../scripts/live_round.py) · [Isolated listening worker](../../scripts/live_listen.py)

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN=outputs/chamber-live/first
python -m scripts.live_catalogue
python -m scripts.live_round freeze --out "$RUN" --device cuda
```

After the study owner releases audio, use the digest printed by `freeze` as `FREEZE_DIGEST`. The acquisition command verifies and names the WAVs by SHA-256. It writes one anonymous input map per mode. Withheld and ungrouped maps have null roster values. The `read` command runs the original and ranked clocks for each input and preserves the first attempts. Save the printed `Forecast seal` as `PREDICTION_DIGEST` outside the prediction tree.

```bash
python -m scripts.live_round acquire --out "$RUN" --digest "$FREEZE_DIGEST"
python -m scripts.live_round read --out "$RUN" --digest "$FREEZE_DIGEST"
python -m scripts.live_round verify --out "$RUN" --digest "$PREDICTION_DIGEST"
```

For each input SHA, the worker writes `predictions/<sha>/<mode>/attacks.json`, `original.json` and `ranked.json`. The shared attacks file contains an array of serialized `symphony.score.Attack` values or an object with an `attacks` array. Use the fixed dummy chair for the ungrouped arm. A successful clock record has `attacks_sha256`, a relative `musicxml` path inside its mode directory, and `part_map` mapping the MusicXML IDs to section and desk. It may include a `clock` from `Clock.as_dict()`. A failed attempt carries the same attack hash and `failure`. The runner seals the first exports together. Keep the forecast digest outside the prediction tree.

After the study owner releases the references, verify the prediction seal again at acquisition and grading. The default report uses the aligned CSV. The independent reviewer can supply a map of identified recording IDs to MIDI archive members with `--midi-members`. The `--native-scores` JSON maps an ID to a local `path`, explicit `part_map` and optional `concert_pitch` flag. Unavailable score files reduce only the optional bar coverage. Keep the report, reference files and acquisition hashes local.

```bash
python -m scripts.live_acquire references "$RUN" --digest "$PREDICTION_DIGEST"
python -m scripts.live_grade "$RUN" "$RUN/grading/results.json" --digest "$PREDICTION_DIGEST"
python -m pytest -q tests/test_live_acquire.py tests/test_live_grader.py
```

The historical run uses CUDA. Replace `--device cuda` with `--device cpu`
at freeze time for a separate CPU trial. The installed models, package
versions, hardware and floating point paths can affect predictions.
The runner also archives the verified catalogue statistics during the
freeze. On a failed preflight the first prediction has not begun. After
a hard interruption, `python -m scripts.live_round seal-partial --out "$RUN" --digest "$FREEZE_DIGEST"`
only records missing arms as failures and seals what the worker produced.
It refuses a live, unstarted or previously sealed run. No retry or model
selection takes place.

For the published run we supplied `--midi-members "$RUN/grading/members.json"`
to the grader, mapping each ID to the unique file with the same leading ID
under `musicnet_midis/Cambini/` in the archive. We then ran
`python -m scripts.live_clock_audit` for the diagnostic. The original
report has SHA-256
`ff9aea7d7f7c177e40f01cdaf9e0ee871f61fa466e94c17475f247e809f34aae`.
The clock diagnostic seal is
`c8b9a1c05146f7418b830924bbaaebbd778635aeb7324b901e9eb5116afcf9a9`.
