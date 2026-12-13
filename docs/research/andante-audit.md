# Andante metric-time audit

The three sealed DuPage predictions still score **zero exact written-note F1** on the expanded local sample. Every covered cell has a different declared meter from the reference. Scaling their elapsed musical coordinates by one half produces substantially more timing and pitch agreement, but it does not change the delivered notation and is not a strict grade. All figures below are **development diagnostics**, not a fresh blind evaluation or a complete movement-wide score.

## Reference and scope

The independently held source is the [Hofmeister first-edition reprint](https://imslp.org/wiki/Symphony_No.2_(Mahler,_Gustav)) and the individual orchestral parts catalogued there. IMSLP marks the early scans public domain. The full-score scan has SHA-256 `e56f9fb7f1e6507483b8cee8d806e722d95d9be8a8c265adf509dcd0e7d5d3f6`. The parts share an editorial lineage with the score; they are not independent performances, and a later performing edition can differ.

The new local written sample extends the preceding frozen sample without modifying it. It has **342 attacks in 148 part-and-bar cells across 36 distinct measures**, including consecutive opening strings, divided inner parts, a late multi-staff string and flute passage, a faster bass passage, active trombones, and silent cells. The sample is uneven: much of the lower-string coverage is a repeated figure, and most orchestral measures and instrument cells remain unchecked. Scope and page-level checking are recorded locally; the note answers stay outside Git. Selection is post hoc and the results are conditional on these cells.

The movement-wide timing proxy is Junji Miki's [separate MIDI realization](https://gustavmahler.com/midi.html), SHA-256 `6657af3fca1c9d129566d4f149ee99db8f1dad25790d33a30085618dc962c612`. The site offers a download but does not state an open license, so the file stays local. Its notes and performance gates are **not a verified written answer key**: it merges some same-pitch unisons, uses combined instrument tracks, includes ornaments, omits spelling, and may reflect a different edition. Its nominal grid covers the complete MIDI movement. Widely spaced printed-score landmarks, including the opening, contrasting central material and the ending, agree with that grid; the intervening bars and every part have not been independently transcribed and checked. On the local written sample, 332 of 342 attacks have a same-section, same-pitch MIDI attack at the corresponding position within the stated tolerance. The ten unmatched attacks are same-pitch cello unisons visible in the print but collapsed in the MIDI. The earlier sample used the MIDI to locate and check passages, and the added cells were also compared with it before freezing; the sources and selection are therefore not statistically independent. This is a useful selective cross-check, not proof that the rest of the MIDI is correct.

## Three different measurements

1. **Strict written grade.** The existing independent grader requires part, absolute bar, written offset, duration, spelling and declared meter, after joining ties. It compares only the explicitly covered cells and preserves doublings. All three predictions have no exact matches under that rule. A strict individual-part view and a separately projected section view are both saved; some predicted individual parts are absent. A section projection cannot establish desk identity.
2. **Fixed-factor sample diagnostic.** Scaling the prediction's elapsed musical coordinates by one half and comparing pitch, onset, duration and spelling against the partial written sample while *ignoring declared meter* gives F1 of 19.3%, 19.1% and 19.1% for single, desks and joint under the part mapping. The section-projected figures are 20.0%, 20.5% and 20.5%. These are post hoc development measurements. The transformation is applied in the grader only; it is not an edit or a valid replacement for the strict written grade.
3. **Movement-wide MIDI proxy.** A one-to-one maximum-cardinality onset match uses an allowance of 1/12 quarter note. It counts section and pitch, retains represented simultaneous attacks, and separately reports a unique-pitch view. MIDI events shorter than five ticks are removed in the primary view to reduce grace-note effects; the report also keeps all MIDI events. Factors are evaluated from a fixed candidate list and the best is chosen on the same material, which makes the best result exploratory.

| Prediction | Raw section onset F1 | Half-scale section onset F1 | Half-scale unique-pitch onset F1 | Half-scale unique-pitch frame F1 |
| --- | ---: | ---: | ---: | ---: |
| single | 2.1% | 31.0% | 50.3% | 56.0% |
| desks | 2.4% | 17.9% | 30.1% | 36.4% |
| joint | 2.5% | 18.0% | 30.1% | 36.4% |

The MIDI frame comparison uses sampled active pitches and the realization's note-off times; it is sensitive to articulation and cannot verify written durations. It collapses a shared pitch within a section, so it cannot establish doubled-player recovery. Pitch-only and section-aware scores answer different questions; neither proves instrument identity. Unlike the earlier audio-to-MIDI warp, this diagnostic compares symbolic coordinates directly and does not fit an alignment to the recording.

After the half-scale conversion, all common-index measure boundaries coincide geometrically with the proposed MIDI grid. The predictions contain extra trailing bars. This check compares bar geometry, not musical content. Separate local block searches optimize a shift against the same MIDI events: the earliest blocks prefer zero shift, several middle blocks prefer positive shifts, and the final block has weak agreement. A positive shift moves the predicted events later on the reference axis. Repeated figures and near-tied candidates make some shifts ambiguous. These fitted offsets are explanatory upper bounds on those same blocks; they are not an independent alignment, a corrected score or evidence that each measure was recovered.

The local reports include per-section onset counts, per-bar missed and unmatched attacks, raw versus normalized repeat statistics, frame-presence comparisons, every tested global factor, and all block shifts. These are proxy measurements. Counts of repeated attacks are descriptive rather than recall: a wrong or duplicate prediction can increase them.

## Event stability

Pairwise score comparison uses the sealed predictions and no reference notes. Desks and joint agree on section-aware onset F1 of 99.5% and desk-aware pitch/onset/duration F1 of 98.7%. Among shared source-and-pitch identifiers that are unique on both sides, most retain the same desk; ambiguous shared identifiers are excluded. This assumes the shared source IDs refer to the same candidate stream. The single prediction does not expose usable source IDs for this check, and its section-aware onset agreement with the other variants is about 33%. Agreement between related predictions measures stability, not correctness.

## Reproduction and safeguards

Reference and prediction hashes are verified before each command. The first sample, its prior grades, the initial three predictions, and the early source files were left untouched. The local bundle contains the extended JSON, MIDI proxy, explicit mappings, printed-page verification notes, immutable hash manifest, commands, and generated reports under `runs/andante-audit/` and `outputs/andante-audit/`. Neither the score nor numeric note answers are checked in.

The generic programs are [proxy preparation](../../scripts/andante_audit.py), [movement-wide comparison](../../scripts/andante_audit_compare.py), [fixed-factor sample diagnostic](../../scripts/andante_audit_sample.py), and [prediction stability](../../scripts/andante_audit_stability.py). The Python entry points deliberately take local data paths and digests; no Mahler reference notes are embedded in their code. Run `ANDANTE_AUDIT_OUTPUT=outputs/andante-audit/reproduced-new bash runs/andante-audit/reproduce.sh` from the repository root with the documented local inputs present. Choose a fresh output directory for each run. It refuses to overwrite an existing report. Validate the scoped synthetic checks with `python -m pytest -q tests/test_andante_audit.py`.

## Sealed long-form clocks

After the preceding target was fixed, the separately sealed long-form primary and single-control clocks were applied to the same saved joint and single acoustic attack arrays. Their clock SHA-256 values are `87a12aa310997048741b33b58a3eb8cbf428eab12d50af9e152b47a97c2c3424` and `c73dc0633dc48c18e1b8b5e365ed5e9106dcb0cf57f56464d33bd86cc6199e51`. The re-engraver checks that attack times, pitches, section identities and other acoustic fields remain identical. It reassigns desks and re-quantizes note spans, however, so this is not an invariant of the clock alone: 83 joint and 14 single desk assignments changed, and the number of written notes changed slightly. Both MIDI and concert MusicXML passed the existing round-trip audits. The joint export was reproduced byte for byte, and exact commands are in the local audit bundle. The new editions and input hashes are held locally under `outputs/andante-audit/` and `runs/andante-audit/`.

| Fixed input | Section onset F1, raw coordinates | Section onset F1, half-scale | Unique-pitch frame F1, half-scale |
| --- | ---: | ---: | ---: |
| Earlier joint clock | 2.45% | 18.01% | 36.41% |
| Long-form joint clock | 2.64% | 32.07% | 53.26% |
| Earlier single clock | 2.07% | 31.02% | 56.04% |
| Long-form single clock | 2.34% | 30.77% | 54.09% |

These are the same full-movement MIDI proxy and tolerance as above; the normalization is selected from the fixed factor list on this development material. The primary clock improves the pooled normalized onset proxy substantially, while the single control does not improve the pooled figure. Section-specific results differ, and the MIDI remains unverified outside the spot checks. The expanded sample's exact written F1 remains zero for both because its meter requirement is unmet. On the fixed-factor part-level diagnostic ignoring meter, the joint value changes from 19.1% to 20.0% and the single value from 19.3% to 19.7%. The joint comparison matches the same number of reference attacks in both runs; its F1 rises because fewer predicted attacks fall inside the covered cells. The sample is too narrow and concentrated for a movement-wide conclusion.

The equal-index, half-scale boundary comparison remains geometrically aligned across the common grid, with extra predicted trailing bars. In the fitted local content search, the long-form joint clock moves several middle blocks from a positive shift to zero; later blocks favor a negative shift. Those block optima use the same MIDI and are not an independent measurement of true bar correspondence. No scoring-driven changes were made to the sealed clocks or their selection.

## A new full-movement reading

The DuPage performance remains development material. We froze ten
interpretations before re-reading the exported MusicXML. The independent
sample and the whole-movement MIDI proxy are unchanged. The automatic
choice still chooses the wrong printed note values, with zero literal
matches. The **3/8 alternative was selected for inspection after grading**.
Both readings below have the same 303 physical bars and pulse times.
The proxy has 300 bars. Halving written values also changes the
quantization grid in seconds, so the two editions need not contain
exactly the same attacks.

| Reading | Signature | Written / proposed | Correct desk, pitch, bar and offset | Also meter, spelling and duration | Exact by section |
| --- | --- | ---: | ---: | ---: | ---: |
| Integrated, automatic | 3/4 | 8,812 / 8,812 | 15.71% | 0% | 0% |
| Shorter, post hoc | 3/8 | 8,798 / 8,812 | 38.21% | 20.36% | 21.07% |

The desk scores include 218 predictions in cells with 342 source attacks.
The 3/8 reading gives 107 matches before checking meter, spelling and
length, then 57 after all checks. The bar and meter count is 104 of
148 cells, including failures from missing parts. The exact matches
include 23 of 31 in Violin I, 16 of 43 in Violin II, 5 of 46 in viola,
12 of 71 in cello and just 1 of 108 in double bass. Neither the sampled
flutes nor the trombones have an exact match. These are counts of
recovered reference events in an uneven sample. The score is far from
ready for players.

The same editions reach 2.63% and 31.77% section onset F1 on the
whole-movement MIDI proxy, and 5.73% and 50.62% unique pitch onset F1.
These diagnostic values compare the submitted quarter coordinates, with
no fitted time warp or change of scale. Frame scores include the longer
of the two submitted and reference timelines, so predictions beyond the
last reference tick remain false positives.

With the ignored bundle, this command verifies the first prediction
seal and the sample and proxy digests before comparison. The
[grader](../../scripts/andante_reading_grade.py) retains every arm, checks
the MusicXML mappings against the desks and reports out-of-scope parts,
placement omissions and failure records. Repeated desks count in the
section metrics. The ten initial exports from the pilot have identical
concert XML digests to this sealed study.

```bash
python -m scripts.andante_reading_grade outputs/movement/andante \
  f927e8b15cb743ce77f6daa4d70bdf2572af2511b49b15c5eea76d676c013605 \
  --out outputs/movement/andante-verified
```

The grade seal is
`ffe3bf38e0d8b74996b5a55a4546b9ec5b6dff620b9b8161ee474c7aeaa44369`.
