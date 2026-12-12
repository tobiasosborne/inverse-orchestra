# Editorial dynamics from a frozen orchestral draft

The expression layer proposes relative dynamics and hairpins from the sealed `symphony.score.Score`. It stores every proposed mark in a separate, versioned JSON plan bound to the score's SHA-256. The baseline edition remains the default. The opt-in edition identifies the added markings as editorial and keeps both MIDI exports byte-identical.

## What contributes evidence

The detector samples one **mixed-ensemble** envelope for simultaneous attacks. A unison, a chord, and a doubling can therefore repeat the same loudness observation. The expression layer pools attacks in 40 ms frames, takes the median within each frame, and takes the median of those samples within each written pulse. It tests confidence, section affinity, and agreement with the score clock before admitting an attack. It derives pulses from each bar's meter, including the clipped pickup and compound or irregular meters. It also tracks sounding chairs, attack density, and the share of detached attacks. [Ensemble envelope implementation](../../experiments/sections/detect.py)

A hairpin needs four to eight sampled pulses covering at least two quarters and 0.8 seconds. The median change between its ends must reach 13 detector-velocity units. It must survive tests for a single dominant step, a reversal, texture change, or a change in attack density or articulation. There must be activity in at least two of the same sections near both ends, with a single-section exception for a single-section score. These section overlaps confirm continuity and participation within the ensemble envelope. Each marked chair must contribute attacks near both ends, in most of the covered pulses, and in one local phrase. A gap longer than one quarter starts a new phrase.

The level detector needs a stable three-pulse plateau and at least 13 units of contrast across the score's velocity profile. It uses the score's 10th and 90th velocity percentiles to choose among `p`, `mp`, `mf`, and `f`. Each subsequent level must differ from the previously accepted plateau by at least 13 units and have a different label. Values are relative to one recording's profile. The method retains existing detached annotations and leaves accents, slurs, and single-note swells to separate evidence.

The plan records accepted pulse velocities, sample counts, supported sections, texture and density measures, articulation differences, exact written anchors, and counts of rejected windows by reason. The sidecar validator checks the source hash, anchors, staff identities and collisions. A full replay checks that the rationale and decisions reproduce from the same score and configuration.

## Export and audit

```bash
python -m scripts.expression_review infer runs/example/score.json runs/example/expression.json
python -m scripts.expression_review verify runs/example/score.json runs/example/expression.json
python -m scripts.expression_review publish runs/example/score.json runs/example/expression.json \
  outputs/example-expressive --title "Study draft" --workers 2
python -m scripts.expression_review audit runs/example/score.json outputs/example-expressive
```

`publish(score, directory, expression=plan)` writes a version-2 publication with an `expression.json` sidecar. PDFs show parenthesized dynamics and conventional hairpins. MusicXML encloses the dynamic symbols and records the wedges at their exact rational positions. The XML audit independently reads dynamic marks, pairs wedge starts and stops, and verifies the recovered timeline against the plan. It also performs the existing note and timing audit. [MusicXML dynamic directions](https://www.w3.org/2021/06/musicxml40/musicxml-reference/elements/dynamics/) · [LilyPond editorial dynamics](https://lilypond.org/doc/v2.25/Documentation/notation-big-page.html#New-dynamic-marks)

For a manifest checksum held separately, use `audit_publication(score, directory, expected_audit_sha256=digest)` or pass `--audit-sha256` to the audit command. The reader verifies that digest before parsing the manifest. It then verifies the exact file set, file digests, reproduced numeric reports, and per-part PDF page counts. It also accepts version-1 baseline volumes.

`playback_contours(score, plan)` offers bounded, linear gain changes inside held notes that overlap a supported wedge. A renderer can call `gain_change(start_tick, stop_tick)` on the relevant chair's contour. The default scale is 0.06 dB per detector-velocity unit, capped at 3 dB of total change per contour. This is an editorial playback control. The original attack velocities and playback exports retain the detector's measurements.

## Development controls

The control run used all four sealed joint predictions of each of BSED development passages 11 and 12. It used the predicted ledgers and the existing input manifest to identify those eight recordings. No written dynamics or hairpin references informed the method or the comparison.

Controls held the note ledger fixed while flattening velocity, permuting temporal-frame velocity medians, or adding up to three velocity units of jitter per temporal frame. Shuffle and jitter each used 12 deterministic repetitions per score. The footprint is the set of occupied chair × quarter × direction combinations. The overlap score is the ratio of intersection to union, calculated where an original or perturbed footprint exists.

| Condition | Pooled wedge contours | Pooled dynamic plateaus |
| --- | ---: | ---: |
| Original eight ledgers | 8 | 3 |
| Constant velocity | 0 | 0 |
| Shuffle, median and range | 4 (1–6) | 1.5 (0–4) |
| Small jitter, median and range | 8 (7–9) | 3 (2–7) |

Five of eight original ledgers received at least one mark. The eight wedge contours and three plateaus yielded 29 player hairpins and 20 player dynamics. Among the 48 jitter comparisons on scores with an original wedge, mean directional footprint overlap was 0.85 and the median was 1.00. Shuffled velocities still produced some admissible shapes, and the number of printed levels was sensitive to jitter. This measures selectivity and repeatability on exposed material. It provides no written-mark accuracy estimate.

## Full movement proof

The optional edition of the existing audio-derived Movement II draft reproduced all 8,746 written attacks, with 14 accepted plateaus and 25 ensemble contours producing 68 printed dynamics and 89 hairpins. The conductor and parts compiled without LilyPond warnings. Visual checks covered the opening strings, a dense passage, and a sparse clarinet part with numbered multimeasure rests. All 23 MusicXML files passed the official 4.0 schema. Both MIDI hashes match the baseline edition. All artifacts and the score-bound plan stay local.
