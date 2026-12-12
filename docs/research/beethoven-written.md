# Beethoven written-score benchmark

BSED is development material. The 20 [Beethoven Symphony Excerpt Dataset](https://zenodo.org/records/20344500) passages and their 80 real realizations have already been exposed. The score reference below is independent of audio inference. Four performances repeat each written excerpt, so results over recordings represent 20 independent passages. The historical test represents eight.

## Scoring contract

The answer key is BSED 1.0 `01_ScoreData/MusicXML_sounding_pitch`. The reader uses the pitches declared by MusicXML and applies the remaining octave transpositions in that edition. For a literal concert-pitch export use `concert_pitch=True`, the default. For a conventionally transposed score use `concert_pitch=False` to apply the declared chromatic and octave transposition. Do not infer this setting from a part name, a clef or a key signature.

Each attack keeps its concert pitch, section, staff identity, written time signature, ordinal bar, rational in-bar onset and rational duration in quarter notes. The ordinal starts at zero at the first included measure element. Printed labels, including `0`, alternate numbering and repeated numbers, have no effect on a predicted score’s bar indices. An implicit opening fragment occupies the rightmost portion of its written meter. For an export that omits an opening fragment’s leading positions and the implicit mark, a caller can provide `first_bar_offset` in quarter notes. This offset must come from the prediction, independently of the answer key. With an explicitly written leading rest the reader uses the complete measure and records the rest’s elapsed time. The grader fits neither a bar shift nor a progression of bar shifts.

All metrics use one-to-one counts with multiplicity. A note shared by two staves gives two reference attacks. Ties are joined through exactly contiguous same-pitch intervals within the part and voice. Grace and unpitched events are counted in diagnostics and excluded from pitched scoring. The comparison covers pitch height, staff membership and rhythm. It omits enharmonic spelling, intervening rest notation, articulation, dynamics, repeats performed in playback and editorial layout.

| Report field | Note requirements |
| --- | --- |
| `section_local` | Pitch, section, literal time signature, rational position within the bar and rational duration. |
| `section_absolute` | All section-local requirements plus the same ordinal bar. This is the primary note metric. |
| `desk_absolute` | All section-absolute requirements plus the same published staff in the section. |
| `multi_desk_absolute` | Desk-absolute counts restricted to sections with multiple source staves. |
| `bar_grid` | Each same-ordinal measure must have the same meter, elapsed written start, length and leading offset. |

Part mappings use the index in `orchestra.parts.PARTS` and a desk number starting at 1. For example, `{"S08D01": [8, 1], "S08D02": [8, 2]}` identifies separate violin staves. BSED bassoon and trombone subtypes retain the historical common section definitions and receive different desk numbers where they occupy different staves. When source names repeat without a number, desks follow their published part order. A section-only prediction can use a null desk. It then receives desk credit only if that section has one published staff, including when a second staff would otherwise be silent. Staff and desk identify the published lines, including divided cello and violin sections. The data do not establish which individual musicians played each line.

```python
from scripts.beethoven_grade import grade_written, load_reference, read_musicxml

prediction = read_musicxml("prediction.musicxml", {"S08D01": (8, 1), "S08D02": (8, 2)})
report = grade_written(prediction, load_reference(14))
```

## Reference reconciliation

The written XML contains 6,803 pitched segments. Joining 461 tie continuations leaves 6,342 pitched attacks. All ties have both ends. The source score CSV contains 6,369 rows and the score MIDI contains 6,378 attacks. The CSV audit uses its `start_meas` and `end_meas` fields, whose bar coordinates are rounded to three decimal places. It accounts for the one-decimal-tick clipping of releases at the excerpt’s last barline. The `duration_quarter` column uses whole-note scaling and can be floored for short notes. Every MIDI file declares 4/4 and has one initial tempo. MIDI starts and ends are playback times derived from ticks at that fixed tempo. The MIDI comparison uses section, pitch and elapsed onset or release, with a tolerance of 1.5 ticks.

| One-to-one reconciliation | Matches | Source totals |
| --- | ---: | --- |
| Sounding XML vs score CSV, pitch, section, meter and written position | 6,333 | 6,342 XML and 6,369 CSV |
| Also written end and matching staff name | 6,324 | 6,342 XML and 6,369 CSV |
| Those same notes corroborated by the score MIDI onset | 6,324 | 6,342 XML and 6,378 MIDI |
| Score CSV vs score MIDI, section, pitch and elapsed onset | 6,369 | 6,369 CSV and 6,378 MIDI |
| Also elapsed release | 6,345 | 6,369 CSV and 6,378 MIDI |
| Surplus XML vs surplus MIDI, pitch, section and a simultaneous onset present in the score CSV | 9 | 18 XML outside the exact CSV match and 9 MIDI outside the CSV onset match |

The 18 XML attacks with no exact CSV counterpart are concentrated in six passages.

- **BSED-05 and BSED-06.** The XML has six additional simultaneous notes in separate voices on the same violin or viola staff. The score MIDI has the same six excess attacks.
- **BSED-07.** Two two-quarter written trills in the cello and bass are rendered as 32 attacks in CSV and MIDI. The CSV omits three same-pitch horn attacks that remain in XML and MIDI. Three horn staves have the same printed name and remain separate in the written benchmark.
- **BSED-11 and BSED-14.** The CSV splits six long tied attacks at internal barlines. The XML has explicit tie starts and continuations. The exact score joins these durations.
- **BSED-19.** One first-violin note is one quarter in the sounding XML and ends an eighth of a bar later in the CSV. The primary metric uses the XML duration.

The separate transposed XML files also differ in score content. For example, BSED-17 has 769 sounding XML attacks in 19 measures and 671 transposed XML attacks. The audit reports its per-excerpt comparison without merging alternate editions. Audio metadata lists original measure numbers where available, including 30–35 for BSED-18, whose local XML and score CSV use 1–6. BSED-03 has a genuine pickup of 1/8 quarter in 3/4, so its written onset is 23/8 quarters within its opening measure. BSED-11 starts with a written half-quarter rest before its first attack. The score CSV’s elapsed score coordinates rebase that first attack to zero. The primary metric keeps the written position.

## Historical baseline under both definitions

The replay uses the original 80 acoustic caches, section weights and default thresholds. The inference command reads no reference score, annotations or audio metadata. It saves and hashes MusicXML and numeric engraved timing before grading. Each MusicXML file was re-read and matched the original engraved ledger exactly. The historical elapsed-time and rounded local-position metric reproduced the saved per-recording counts for all eight development and all 32 historical test recordings. The old reports remain unchanged. The scores below use pooled note counts.

| Grading rule | All 80 F1 | Historical test F1 | Historical test correct / predicted / reference |
| --- | ---: | ---: | --- |
| Historical local bar position and elapsed onset within 100 ms | 12.29% | 11.30% | 1,163 / 8,332 / 12,260 |
| Historical rule with absolute bar | 10.37% | 7.81% | 804 / 8,332 / 12,260 |
| Exact written section and local bar position | 15.56% | 15.19% | 1,563 / 8,332 / 12,248 |
| Exact written section and absolute bar | 11.64% | 9.94% | 1,023 / 8,332 / 12,248 |
| Exact written desk and absolute bar | 4.12% | 4.04% | 416 / 8,332 / 12,248 |
| Exact written section, absolute bar and elapsed onset within 100 ms | 10.42% | 7.82% | 804 / 8,332 / 12,232 |

In the final row, aligned reference coverage is 25,296 of 25,368 written attacks across all performances and 12,232 of 12,248 on the historical test. The omitted attacks lack exact matching alignment rows. The score-wide exact metric includes all written attacks. The desk result receives credit from sections with one source staff. The decoder writes an unnumbered part per section and earns zero multi-desk matches.

The original grid produces 2/4, 3/4 and 4/4 in this replay. For BSED-14 it writes 3/4 twice and 4/4 twice, so there are no section matches under the literal 6/8 requirement. Its historical length-based numeric convention also cannot take a three-quarter measure length and an eighth-note denominator as a direct encoding of 6/8. The grader keeps the literal pair `(6, 8)` from the MusicXML meter.

Reproduce the baseline and grade from the repository root with the BSED score archive and original acoustic caches installed. The baseline command requires a fresh output directory so a second run cannot replace the original prediction.

```bash
python -m scripts.beethoven_baseline --workers 3
python -m scripts.beethoven_audit
python -m scripts.beethoven_compare
```

The seal and engraved predictions live in `runs/beethoven/baseline/`. The audit and comparison reports live in `outputs/beethoven/`, with reference file hashes, all per-passage counts and details about unmatched reference events.
