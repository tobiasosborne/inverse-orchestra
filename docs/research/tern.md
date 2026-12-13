# The Tern, from MIDI to sound and back to the page

**A listener trained on other synthetic scores found many more harp notes. It also lost most of the cellos and horns.** Across four renderings of one new piece, section and pitch F1 within 100 ms rose from 52.26% to 60.09%. Both listeners recovered 18 measures every time. Only one rendering produced the source's 6/8 signature. The other three came back in 3/4.

[Play the source MIDI](play-midi.md) · [Earlier teaching study](selfplay.md) · [Design](../../benchmarks/tern.md) · [First forecasts](../../benchmarks/tern-first.json)

## Listen to two drafts

Open `outputs/tern/study/desk/index.html` or use the link under *The Tern* in the [listening library](study-library.md). The **Hearing study** track in this comparison is the original neutral rendering. Switch to **Score readback** to hear a new performance following the inferred written notes. There is one page for each recovered conductor score, with 13 and 12 individual parts respectively. Both scores here have the wrong time signature.

The two readbacks use the general orchestral renderer, which has procedural fallbacks including harp. It can change the instrumental color and phrasing. Compare the attacks and the printed lines as well as the sound. The neutral input has 104 harp commands on two staves. The original listener matched eight, the student 91. In the same take, the cello fell from 18 to two matching attacks and the horn from nine to zero.

## What was withheld

The [MIDI example](../../symphony/midi_performance/example.py) came after the student model was trained. The authors know its music. This is a synthetic development test within a familiar family of renderers. The neutral, Amsterdam and DuPage settings use the same instrument banks, and the fourth setting uses analytic instruments. All four performances have the same supplied notes, timing and dynamics. They do not constitute independent evidence from four compositions.

The [host](../../scripts/cycle_run.py) verifies the four WAVs by digest and runs [one listener](../../scripts/cycle_listen.py) in a new Linux sandbox per performance. The reader receives a fixed-name waveform, an empty observation cache, the existing listener models and a source allowlist. It has no access to the MIDI, playback program, profile label, catalog, earlier take, or roster. All five methods in a take share the measured beat and envelope signals. The integrated listener and the earlier selfplay baseline had to agree on their attack inventories. The worker saved all twenty ledgers and checked their XML and MIDI files before the [grader](../../scripts/cycle_grade.py) could use the original MIDI. All twenty completed with zero unplaced attacks.

## Written results

The primary test asks for the right section, pitch, ordinal measure, signature and exact offset. The MIDI contains 243 commands. **225 of 243 onsets (92.6%) and 207 complete gates (85.2%) fit the 24-tick-per-quarter export grid.** All attacks stay in every denominator. The upper limit is a recall limit. The horn enters slightly after a nominal beat, for example. MIDI gates are performance instructions, and the source supplies no enharmonic spelling.

The first two columns score scheduled attacks in seconds. The next measures exact section, pitch, physical bar and offset before testing the meter. The final two require the signature, then also the exact gate. Each cell averages the four per-take F1 values.

| Reader | Pitch 100 ms | Section 100 ms | Section and bar onset | Primary onset | With gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Orchestral | 73.52% | 52.26% | 47.64% | 9.62% | 6.21% |
| Change threshold only | 74.44% | 52.90% | 48.10% | 9.17% | 5.96% |
| Change labels only | 73.52% | 49.50% | 47.59% | 12.63% | 9.12% |
| Student, orchestral clock | 86.23% | 60.09% | 58.78% | 14.58% | 10.42% |
| **Student, own clock selection** | **86.23%** | **60.09%** | **58.89%** | **14.58%** | **10.42%** |

The 4.96-point primary gain comes entirely from the DuPage setting. The two main methods matched 96 and 133 of its 243 commands at the specified onset, with 256 and 213 predictions. Both used the same signature in every comparison within a recording. Reusing the baseline clock with student attacks produced exactly the same primary scores. The result gives no evidence that synthetic teaching solved meter.

| Rendering | Baseline hits / predictions | Student hits / predictions | Baseline section F1 | Student section F1 | Both meters |
| --- | ---: | ---: | ---: | ---: | --- |
| Neutral | 111 / 195 | 142 / 205 | 50.68% | 63.39% | 3/4 |
| Amsterdam profile | 127 / 232 | 132 / 175 | 53.47% | 63.16% | 3/4 |
| DuPage profile | 101 / 256 | 137 / 213 | 40.48% | 60.09% | 6/8 |
| Procedural | 162 / 260 | 126 / 226 | 64.41% | 53.73% | 3/4 |

This second table uses section and pitch hits in seconds at 100 ms. Across the four takes the two harp staves rose from 80 of 416 to 326 of 416 hits. All other sections together fell from 421 of 556 to 211 of 556. A useful next test would compare a specialist restricted to the harp with the unmodified reader on a new set of pieces. Keep the original orchestral listener as the default. Neither this single composition nor its four renderings can validate a general selection rule.

## Reproduce

With the released MIDI and WAVs under `outputs/play-midi/the-tern`, the fixed local models, CUDA, Bubblewrap and the engraving toolchain present, use a fresh directory at each stage. Retain the forecast digest from the first command and substitute it for `SEAL`.

```bash
python -m scripts.cycle_run --out outputs/tern/repeat
python -m scripts.cycle_grade SEAL --forecast outputs/tern/repeat --out outputs/tern/repeat-grade
python -m scripts.cycle_publish SEAL --forecast outputs/tern/repeat --out outputs/tern/repeat-study
```

The first grade seal is `b6d5c10738eb56ee3c788ed5d6454d1f68bfd34579124fd43bf263f8dc05720d`. The neutral publication's `release.json` digest is `ff1eba6d6249625628bfe6f3628d0712d3b34f20facad0a4b53be27fbabb6d71`. That record includes run times. Fresh reports and PDF metadata can change its digest.
