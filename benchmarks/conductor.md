# Conductor clock development panel

This is a post-opening comparison on three previously graded panels. The [study](../docs/research/conductor.md) reports results and reproductions. All candidate designs, settings and subsequent comparisons are development. Existing first predictions and their seals remain in their original locations.

## Information boundary

- Use the existing acoustic passes only. Pass anonymous beat and downbeat logits at 50 Hz, the amplitude envelope and a list of attacks to the [reader](../experiments/conductor/__init__.py). Each attack has onset and release in seconds, MIDI pitch and a player index. The index need not identify a named instrument. Do not pass clip identifiers, room, ensemble, score, duration in bars, catalogue metadata, timing labels or other takes.
- The [data harness](../scripts/conductor_data.py) derives attacks separately for each acoustic pipeline. Use the same frozen KRAISLER Fusion rows and native entrance rescue as the earlier meter study, repaired QuartSet detections with one anonymous player label, and the original BSED section classifier with its original thresholds. This compares timing given the established front ends. It does not evaluate detection quality.
- Build a pool once per distinct waveform. Verify original KRAISLER and QuartSet held-out acoustic hashes and the KRAISLER event seals. Save input, source and candidate digests. The [ranker fit](../scripts/conductor_study.py) may use training and development labels only. Save up to eight distinct ranked grids in each arm, hash predictions, then grade. For duets, regenerate MusicXML and playback MIDI, check the ledger, and hash the exports before opening the notation references for that comparison. Identical clocks for the same recording share an export.
- A candidate is one continuous performance-to-quarter map with a sequence of signatures, written bar edges and a possible partial first bar. Group hypotheses with identical meter sequences and pickup lengths before taking the first eight. Score the top one. Count any correct grid in the first eight only as a coverage diagnostic.

## Fixed historical partitions

| Panel | Historical training and development | Evaluation for this study |
| --- | --- | --- |
| [QuartSet](quartet_clock.md) | 232 excerpts from 13 catalogue works, 225 distinct WAVs | 82 excerpts from eight other works, 79 distinct WAVs |
| [BSED](../docs/research/mahler.md#independent-benchmark) | 48 real recordings of passages 01–12, symphonies 1–5 | 32 real recordings of passages 13–20, symphonies 6–9 |
| [KRAISLER](duet-notation.md) | 12 mixes of four development performances | 24 mixes of eight other performances |

The fit uses only clips admitting paths with complete bar boundaries at the recording cuts. A training clip contributes if at least one of these paths matches all reference bar edges. Of 285 distinct eligible training and development inputs, 215 quartet clips and 48 orchestral recordings supplied targets. No duet fit targets qualified. The grouped evaluation split is fixed. Each work appears on only one side of the fit boundary. KRAISLER grouping uses performance ID, and the three room mixes always stay together. The same performers may recur across works. Earlier acoustic model training and manual exposure to these evaluation examples limit generalization claims.

## Measurements

- Report initial signature, number of measures, full sequence of bar lengths and exact grid including all signatures. For BSED take every measure touched by the labeled excerpt, from the floor of its minimum start measure through the ceiling of its maximum end measure. A partial boundary measure counts as one touched bar. This grid diagnostic assumes nominal full measure lengths on BSED. The duet and quartet readers use actual written lengths.
- For BSED compute the fraction of labeled attacks whose estimated position lies within 0.125 quarter of the supplied measure coordinate. Convert that coordinate with `(start_meas - floor(min(start_meas))) * 4 * numerator / denominator`. This preserves initial silence within the opening measure. Check the second half of attacks by time separately. Also compare against `start_quarter` directly to expose disagreements between fields. Never fit an offset, rescale a take, or align to the prediction. This tests the map at supplied attack times, without requiring the audio detector to have found those notes.
- For KRAISLER follow the [written protocol](duet-notation.md). Join ties, match player, MIDI pitch, file-relative measure index, exact rational onset and written duration one-to-one. Count any failed or unsupported export as zero. Check beat and downbeat times with a 70 ms tolerance. The map uses dotted beats in compound time. The previous meter reader provides the historical comparison.
- Use the linked specialist as the historical quartet comparator and the original orchestral grid as the BSED comparator. Average recordings within catalogue work, symphony or duet performance and then weight groups equally. Keep duplicate quartet entries for grading against their respective editions. Resample entire groups for descriptive paired 95% intervals with 20,000 draws and seed 6251.

The [independent grader](../scripts/conductor_grade.py) handles references. Neither the inference code nor the fit's scoring function should inspect a target work's annotations. Any future claim on unfamiliar music needs a new, frozen evaluation.
