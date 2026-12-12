# Key release and written length are different decisions

A pianist can let go of a key early or keep it sounding with the pedal. A violinist can lift the bow for an articulation. These decisions affect the sound, even when the editor would write the same duration. We tested the effect of using the [new acoustic releases](reattack.md) as direct input to [written rhythm inference](metre.md).

## One file to an editable score

After [installing the research tools](../getting-started.md), run one of these commands. Give the [reader](../../scripts/duet_draft.py) a local violin–piano WAV. Each new destination must be empty.

```bash
python -m scripts.duet_draft local/duet.wav --out outputs/draft
python -m scripts.duet_draft local/duet.wav --out outputs/specialist --detector fusion
```

Native grouping is the default for new material. It led the [blind transfer test](external-duet.md) and needs no locally fitted classifiers. Fusion requires the KRAISLER models and release fit. It uses the original Fusion event array for notation and the second estimate of note ends for performance. The reader does not add the extra violin attacks. Review both the time signature and the first pickup before editing individual notes. The older `scripts.duet_transcribe` remains available to reproduce its original analysis and stem extraction.

The output includes an editable MusicXML file, an engraved PDF, score playback with a local tempo curve, and a separate performance MIDI. The two event arrays in `events.npz` record onset seconds, offset seconds, MIDI pitch and instrument (0 piano, 1 violin). `audit.json` includes the audio digest, detector, bar grid, pulse times, page count, warnings and hashes. The reader checks MusicXML against the schema, reassembles tied notes, and compares MIDI and engraved attacks with the score ledger. The first use retrieves the MusicXML schema. The program does not infer a source license from an anonymous recording.

## Audition the recovered music

With the [player fits](phrase.md#reproduce) available, the [readback renderer](../../scripts/duet_readback.py) performs a score from its `playback.mid` alone. It never opens the input recording, raw detector events, the source score or a reference edition. This makes the consequences of missing notes, missing dynamics and quantization audible.

```bash
python -m scripts.duet_readback outputs/draft/playback.mid --out outputs/draft/reperformed
```

The renderer integrates the conductor's tempo changes, including changes inside sustained notes. It expects synchronous MIDI tracks named `Violin`, `Piano RH` and `Piano LH`. It keeps each written attack, adds 350 ms of lead-in, releases the bow slightly early and lets each piano note ring for up to 230 ms after its written end, damping repeated keys. The new sound comes from a learned neural violin, fitted piano, and a fresh room simulation. Context is the default bow model. Select `--player phrase` for variation. The score MIDI currently uses uniform velocity, so an expressive performance can lose much of its dynamic contour.

We checked the [Night Ferry](phrase.md) Fusion reading of the Phrase take and the dry KRAISLER 20 draft independently against the MusicXML and merged MIDI. All 285 and 697 written attacks respectively agreed in pitch, staff and count. The scheduled MIDI attacks agreed with the independent MIDI clock to within 10 nanoseconds. Both 24-bit stereo renders peak at 0.89. This checks faithful playback of the recovered drafts. It cannot certify which notes were initially correct.

| Score input | SHA-256 of first readback |
| --- | --- |
| `outputs/phrase/roundtrip/fusion/phrase/playback.mid` | `53a124e36d5f1a9a873062c791a8be69ab21cc6e0dfc79c246be0612c6cde3ab` |
| `outputs/duet/cross/test/20/dry/metre/playback.mid` | `35d81453d8e1c64f9478f66e7f1b8df83868910b6b1352292947edb9d2d3d8f2` |

## What reached the page

This is development on the previously opened [KRAISLER](duet.md) panel. Each of 12 performances has dry, studio and hall mixes. The following F1 percentages average mixes within each performance, then performances equally. Onset here requires exact pitch, player, bar and rational position. Written also requires exact duration after collapsing ties. Hands includes the piano staff, and spelling adds the written note name, alteration and octave.

| Pulse reader and acoustic notes | Four dev works, written | Eight previously graded works, onset | Written | Hands | Spelling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, Fusion | 49.16 | 8.54 | 2.80 | 2.28 | 2.27 |
| Original, improved ends | 48.92 | 8.54 | 2.55 | 2.06 | 2.06 |
| **New, Fusion** | **54.45** | **59.69** | **39.92** | **36.27** | **34.70** |
| New, improved ends | 54.45 | 59.58 | 39.63 | 35.94 | 34.41 |
| New, improved ends and extra violin attacks | 52.39 | 57.79 | 38.28 | 34.69 | 33.21 |

Even when changing note ends leaves every raw attack intact, the notation reader may reconsider the pulse or pickup. Passing inferred key releases through the same duration heuristic lost 0.28 percentage points on the eight performances. The independent physical timing metric gained 6.93 points. The resulting separation of decisions is provisional. The reader still uses a single meter and one sequence of chord lengths per staff. It cannot represent every overlapping voice or meter change.

Run `python -m scripts.duet_cross` after the [release study](reattack.md). The [runner](../../scripts/duet_cross.py) verified the frozen Fusion and boundary digests and recovered the original notation byte for byte. All 180 exported scores passed schema, ledger and score MIDI checks. We engraved the two new-clock conditions with and without release changes for all 36 mixes. All 72 PDFs (141 pages) passed the printed attack checks without engraver warnings. Automated checks cover internal consistency. A visually legible score can still have wrong music.

The local `outputs/duet/cross/<role>/<id>/<room>/metre` directory pairs the new reading with the improved performance MIDI. Its `combined` sibling also feeds the refined ends to the notation engine. The export manifest SHA-256 is `759b1ceaf0013b4bc9196c1e97b8fe60baceb04e76ec6b7ca87bcbb04fbb4c0a`. The report SHA-256 is `5c4337ea4421fba5ed40a3072fa9e80a032a83fff26184c555b11f85bac765bf`.
