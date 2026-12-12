# URMP performance and written-score references

This grading study uses only the ten development recordings declared in the [chamber transfer protocol](../../benchmarks/chamber-transfer.md). The development audit checks the local note annotations and score MIDI against the pinned file digests. Grading imports the ordered roster and reference files. Inference receives the unordered roster through its own input. The hold-out references are reserved for use after all predictions and failures are signed.

## Performed attacks

Each annotation line gives onset in audio-file seconds, frequency in hertz and duration in seconds. Frequencies are converted to the nearest MIDI pitch with A4 at 440 Hz. The numbered file specifies a player in the roster. Repeated instruments receive desk numbers in that order. The scoreboard keeps every pitched attack, including coincident doubles and attacks absent from the engraved score. Desk agreement measures the recording's track order. Audio may provide little basis for recovering that numbering.

The primary metric is `section100`. It requires equal pitch and section with starts within 100 ms. `section50` tightens the window. `pitch100` and `pitch50` ignore instrument, and `desk100` and `desk50` require the same numbered desk. Matching consumes each estimate and reference once. It uses the delivered onset times without applying a delay, drift correction, octave shift or desk permutation. Both predictions and references contribute their complete attack counts even when a section or desk is missing from the estimate. The per-section and per-desk breakdowns include declared roster members with zero counts.

## Written MusicXML

The grader reads the concert-pitch MusicXML and rejects transposing parts. It accepts a part map from XML IDs to `(section, desk)`. The default IDs are `Chair.code` values such as `S08D02`. The parser uses exact rational note offsets and durations, joining explicitly tied segments. Grace and unpitched XML notes are logged as diagnostics and excluded from pitched scoring.

| Metric family | Required equality |
| --- | --- |
| `elapsed_section_onset` | Pitch, section and the exact elapsed quarter-note position from the MIDI's tick-zero origin. |
| `elapsed_section_span` | Elapsed onset equality plus exact MIDI duration in quarters. |
| `nominal_absolute_section_onset` | Pitch, section, literal time signature, ordinal bar and exact quarter-note position within that bar. |
| `nominal_absolute_section_span` | Nominal absolute onset equality plus exact MIDI duration. |
| `corroborated_absolute_section_onset` and `corroborated_absolute_section_span` | The same nominal rules within the independently corroborated bar grid. |

Each family also has a `desk` metric. Written matches preserve unisons with multiplicity. There is no onset or duration tolerance, beat scaling, bar relocation or predicted-note alignment. The written metrics use MIDI ticks and do not compare the predicted tempo to the played timings. Missing or multiply assignable MIDI stop events reduce the span coverage and leave the onset available. MIDI carries playback duration, which can differ from the original printed duration. All positive, unambiguous raw durations enter the exact span metric. Written spelling, expressions, repeat signs and musical grace symbols are unavailable from these MIDI files.

When the MIDI declares a meter at tick zero, the nominal grid starts there and applies subsequent meter changes at their ticks. A change inside a nominal measure is recorded. Any terminal MIDI release is kept at its original time. The nominal grid extends through the final affected measure, whose printed length remains unknown. A later change of meter at a complete-measure boundary corroborates a consistent count from zero if every intervening signature span also closes a full measure. Initial meter by itself leaves pickup phase unverified. MIDI has no pickup or printed measure-number field. The `written_coverage` result reports the supported denominators. An ambiguous MIDI player-track layout leaves the performed reference usable and records the unavailable written coverage.

## Development reconciliation

The ten recordings span nine works and 33 player tracks. All ten score files are synchronous, type-1 MIDI at 960 ticks per quarter. Their active note tracks and MIDI channel numbers follow the ordered roster. Several program codes refer to piano or a generic string ensemble. The reader accepts these non-specific patches. It rejects a program that explicitly names a different instrument from the twelve supported classes. It also checks the channel against track position. Where present, titles such as a clarinet or horn's transposed name do not change MIDI pitch interpretation.

Comparing the ordered, unshifted pitch sequences within each fixed chair gave 5,593 matches among 5,684 performed annotations and 5,713 MIDI attacks. Among maximum-length sequence correspondences, 5,494 pairs were forced and 99 were ambiguous. Zero transposition produced the unique best match count in all 33 tracks among every integer offset from −12 to +12 semitones. Before the transfer study we expanded this check from nine shifts to 25, with identical coverage on development. If zero fails to win uniquely on a nonempty track, or if the channel or instrument checks fail, exclude the entire recording from written scoring and retain its full acoustic grade. No shifts or permutations are applied. The audit also records timing discrepancies between forced pairs using the raw MIDI tempo map. It estimates no timing map from those pairs. The 277 annotations whose frequencies were at least 35 cents from the rounded pitch remain in the acoustic denominator.

| Development score check | Notes |
| --- | ---: |
| Positive, unambiguous MIDI spans | 5,713 |
| MIDI onsets outside a 96-tick-per-quarter diagnostic grid | 78 |
| MIDI durations outside that diagnostic grid | 1,596 |
| MIDI spans with both onset and duration representable on the 24-tick-per-quarter export grid | 4,115 |
| Timed MIDI notes shorter than one eighth of a quarter | 38 |
| MIDI attacks with a nominal bar | 5,713 |
| MIDI attacks with independently corroborated bar phase | 686 |

The diagnostic grid contains common straight and triplet note values. A duration outside that grid can reflect playback articulation, an ornament or a rhythmic subdivision the grid does not represent. The 38 very short notes are candidates for ornament review and remain scored. MIDI does not identify which are grace notes. Development recordings 17 and 18 contain explicit changes from 3/4 to 7/8 at quarter 78 and back to 3/4 at quarter 81½. Both changes agree with the grid beginning at tick zero. The other eight recordings contain only an initial signature. Recordings 01, 17 and 18 enter after two MIDI quarters of leading silence. Recording 01 also has a redundant tempo event at that entrance. Silence and a tempo event alone do not establish the underlying pickup.

Onset misalignment and inconsistent note counts remain visible. For example, development recording 31 has 987 MIDI attacks and 982 annotations. The ordered pitch comparison matches 917. The largest disagreement is in the trombone track, where 173 notes match out of 223 MIDI attacks and 219 annotations. It receives no special transposition or hand correction. Playback order is taken from the MIDI events. The files provide no way to recover printed repeat marks or distinguish a replayed passage from an explicitly written repeat of its notes.

## Running the grader

```python
from scripts.chamber_metrics import grade_attacks, grade_musicxml, summarize_panel
from scripts.chamber_reference import load_reference

reference = load_reference(row, local_reference_root)
attacks = grade_attacks(predicted_score_or_attacks, reference)
written = grade_musicxml(predicted_concert_musicxml, reference)
report_for_recording = attacks | written
```

Pass `None` for each output that failed. Failure grades retain the covered reference count and have zero correct and zero predicted notes. Pass a dictionary keyed by recording ID and the selected rows to `summarize_panel`. It gives pooled note counts, equal-weight means of each work's recording F1 scores, and 95% work bootstrap intervals with 20,000 draws and seed 6251. Paired comparisons can supply `control` scored against the same references. They resample the per-work F1 differences. Written metrics with unavailable reference coverage omit that recording from the corresponding work average and report the count of supported works and recordings. This does not omit failures on supported material.

The reproducible audit command reads the designated development references from `runs/chamber/development/` and writes diagnostics under `outputs/chamber-grader/`.

```bash
python -m scripts.chamber_reference
python -m pytest -q tests/test_chamber_reference.py
```

## Post-seal metadata correction

The [test predictions](../../benchmarks/chamber-seal.json) were archived in `8258c15` before any of the test note annotations or MIDI answers were fetched. The first grading attempt stopped on URMP recording 15. The third note, pitch-track and separated-audio filenames repeat the trumpet suffix. The published ensemble directory, mixture and score filenames list two trumpets and a trombone. The predeclared anonymous roster included a trombone. The third MIDI track is titled Tenor Trombone, uses channel 2 counting from zero and specifies General MIDI program 57. Its 65 events have 63 ordered pitch matches to the 65 numbered annotations without transposition.

The grader interprets that one numbered annotation as trombone. It checks the exact catalogue blob and SHA-256 of the file before allowing the conflicting suffix. Its pitches, times, player number and all other reference data stay unchanged. All predictions remain at their original digests. The main result follows the roster and MIDI evidence. The literal filename is a useful sensitivity check because the instrument actually played is not independently certified by a filename.
