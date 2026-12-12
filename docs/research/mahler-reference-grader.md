# Mahler II · Independent written-note grader

The [grader](../../scripts/mahler_reference_grade.py) compares a saved concert-pitch prediction with a local, manually checked sample. The historical DuPage draft and its MIDI crosscheck were already open when the sample was constructed. All work on that recording is development. Preserve the digest of each new prediction before consulting the answers.

## What the sample can tell us

The sample covers **complete part-and-measure cells**, including silent cells and some divided lines. It covers selected string, wind and low-brass passages. Coverage is uneven. The longer fast passage covers only the lower-string line, and many wind and brass cells are silent. Neither missed notes nor false positives outside the selected cells enter the counts. Never treat these results as whole-movement accuracy.

We checked the [first-edition reprint, IMSLP 415748](https://imslp.org/wiki/Symphony_No.2_(Mahler,_Gustav)) alongside separate early instrumental parts. The [Mahler catalogue](https://www.mahlercat.org.uk/Pages/Symph2/Symph2prints.htm) identifies the first edition. The [publisher history](https://www.universaledition.com/en/2.-Symphonie/P0001938) describes later critical corrections. Editions and performances can differ.

Junji Miki’s [MIDI realization](https://gustavmahler.com/midi.html) helped locate and cross-check pitches. It can merge coincident unisons and carries performance durations. The printed material governs the written sample. Reference events, page locations, the verification record, scans and MIDI stay local. Keep every reference file out of inference.

## What to supply

Run `python -m scripts.mahler_reference_grade --help` for the file and digest arguments. Supply independently recorded SHA-256 values for the prediction, reference and any mapping file. The grader checks those values and requires a fresh output path. Its Python entry points are `read_musicxml(path, part_map)`, `project_reference(reference, section_map)` and `score(events, meters, reference)`.

- The optional `prediction_part_map` maps XML part IDs or unique names to reference labels. Specify it in the local reference or a separate mapping file. Establish identities before comparing pitches. Multiple predicted parts may map to one section. Check the report for unmapped parts, which are excluded from precision.
- The `coverage` list names every complete cell by `part`, physical `bar` ordinal and `meter` pair (beats, beat type). A cell with zero events explicitly denotes silence. Count onsets inside coverage, including when a tie leaves the sample.
- The `events` list includes the source part, ordinal, rational quarter-note `offset` and `duration` strings, concert MIDI `pitch` and concert `step`, `alter`, `octave`. Join sound-continuing ties. Keep repeated attacks and simultaneous doublings separate. Express double bass at sounding pitch.

Count from one at the first physical measure, including a pickup. Ignore printed measure numbers. Both editions must begin at that point and use the same repeat convention. The grader makes no timing adjustment. A missing bar can displace an entire later passage.

For a strict comparison, map each prediction to the corresponding reference part. Credit desk identity only where the reference distinguishes desks. For a section comparison, `reference_section_map` projects the source parts onto sections. Every covered measure in a merged section requires entries for all its mapped parts, including silent ones. The [mapping utility](../../scripts/mahler_reference_mapping.py) understands numbered desk labels.

## Checks and limits

Use uncompressed, unnamespaced, partwise MusicXML at concert pitch. The reader handles ordinary divisions, backups, forwards, voices, chords and contiguous ties. It excludes grace and unpitched notes. Missing meter, ambiguous ties and nonzero transposition declarations are errors. Supply a separately checked concert edition for transposing instruments.

`pitch_onset` requires the assigned part or section, absolute measure ordinal, rational onset and sounding pitch. `exact_written` also requires the duration, spelling and meter. Both preserve multiplicity. Music in the wrong meter contributes false positives to the strict score. The result gives precision, recall and F1, meter agreement, counts and breakdowns by part and measure. A zero denominator yields `null`. These rules differ from the historical Beethoven benchmark. Assess layout, articulation, dynamics and playback separately.

## Source digests

Keep sources and verification notes under `runs/mahler-reference/`. The [full score](https://s9.imslp.org/files/imglnks/usimg/e/e2/IMSLP415748-PMLP49406-GMahler_Symphony_No.2_fe_UE_reprint_RSL1.pdf) has SHA-256 `e56f9fb7f1e6507483b8cee8d806e722d95d9be8a8c265adf509dcd0e7d5d3f6`. The table identifies the part scans used in cross-checking. These editions are correlated.

| Part | Source | SHA-256 |
| --- | --- | --- |
| Violin I | [IMSLP](https://s9.imslp.org/files/imglnks/usimg/3/3e/IMSLP43282-PMLP49406-Mahler-Sym2.Violin1.pdf) | `76506fc48481f4adaed96785321dcafc917353b9c9e3f182307089b51cc5f231` |
| Violin II | [IMSLP](https://s9.imslp.org/files/imglnks/usimg/b/b0/IMSLP43283-PMLP49406-Mahler-Sym2.Violin2.pdf) | `3e1dbc932ceaa9373d5b558680cb05438dc8dddec240bdfb99523c93044723ba` |
| Viola | [IMSLP](https://s9.imslp.org/files/imglnks/usimg/9/95/IMSLP43284-PMLP49406-Mahler-Sym2.Viola.pdf) | `5be8125e803907b7d24f5a8ea23adcff43112f2a25eed7d2dc1fb5c436184756` |
| Cello | [IMSLP scan hosted by a cellist](https://github.com/pauldougan/mahler2/blob/main/sheetmusic/imslp/IMSLP26423-PMLP49406-Mahler_-_Symphony_No2_in_C_minor_(cello-part)a.pdf) | `e80b99321084e0aba37fd166ca0ae7073e82693b5aebf4c6988e8390a0d7084a` |
| Bass | [IMSLP](https://s9.imslp.org/files/imglnks/usimg/5/5b/IMSLP43285-PMLP49406-Mahler-Sym2.Bass.pdf) | `8e25978c654c5187a43a2cf85bde032bd6b424b44c18e80a4d1aa03bb865d3d2` |
| Flute I | [IMSLP](https://s9.imslp.org/files/imglnks/usimg/b/b2/IMSLP960454-PMLP49406-Mahler-Sym2.Flute1-Piccolo3.pdf) | `9ec9bf9a012ebfb35b53f320923c64c36ca4682f6f4b500685b0d2582b142c59` |
| Flute II | [IMSLP](https://s9.imslp.org/files/imglnks/usimg/5/5e/IMSLP960455-PMLP49406-Mahler-Sym2.Flute2-Piccolo4.pdf) | `7f4bbad8ee27f711cab66f03efc504c7648a6d730d36d88c775d4e642158ba9e` |
| Trombone I | [IMSLP](https://s9.imslp.org/files/imglnks/usimg/d/db/IMSLP960491-PMLP49406-Mahler-Sym2.Trombone1.pdf) | `3d1fe57ad3d1f84c4342df5855331987345b02bb5bed909ed078a30180a62ba2` |
| Trombone II | [IMSLP](https://s9.imslp.org/files/imglnks/usimg/d/d3/IMSLP960492-PMLP49406-Mahler-Sym2.Trombone2.pdf) | `0e6482282728b84832a79ee5555272a17a6d5017585fb19c39932ae6220ec997` |
| Trombone III | [IMSLP](https://s9.imslp.org/files/imglnks/usimg/3/34/IMSLP960493-PMLP49406-Mahler-Sym2.Trombone3.pdf) | `7c1755a264e38286e21f42a674240d59c2b54735819e6ae90266a00692d47bef` |
| Trombone IV | [IMSLP](https://s9.imslp.org/files/imglnks/usimg/6/6a/IMSLP960494-PMLP49406-Mahler-Sym2.Trombone4.pdf) | `5bf56b400bf6825f375e2b6277034405e841bccf90540624785abb111035dd89` |

The [optional MIDI proxy](../../scripts/mahler_reference_proxy.py) reproduces the earlier full-recording pitch-frame comparison with separately hashed audio, MIDI and predicted events. The MIDI SHA-256 is `6657af3fca1c9d129566d4f149ee99db8f1dad25790d33a30085618dc962c612`. It reuses the [historical spectral alignment](mahler.md) and includes linear-time and circular-shift controls. This check can assess pitch activity over the full recording. It cannot certify the written parts.
