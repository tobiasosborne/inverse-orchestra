# Mahler II from audio

> Historical run · [Study index](README.md) · Files under `outputs/`, `weights/` and `runs/` are local artifacts.

**An automatic, editable orchestral draft. The correctness problem remains open.** On a separate test of 32 Beethoven recordings, 1,163 of 12,260 reference notes matched the generated score in pitch, section, onset within 100 ms, meter, position within the bar and written length. The corresponding F1 is 11.3%. The system can produce plausible-looking pages while losing most of the information needed to play the work correctly.

## Reading the local outputs

- Open the 137-page study score (`outputs/Mahler-2-draft.pdf`). Its contents page links to each movement. Blue time marks refer to the audio track of that movement.
- Listen to the five openings (`outputs/listen.html`). Open the downloaded file locally in a browser with Web Audio enabled. Choose a movement and press Play. A and B switch between the concert and a synthesized reading of the written notes without moving the playhead. Each excerpt lasts 45 seconds. Both channels are mono and level matched. The first page is static.
- Each numbered output directory contains an editable MusicXML file, a multitrack MIDI, a PDF, LilyPond sources, a CSV of attacks and their timing, the inferred pulse map, and summary and grading data. The MIDI includes tempo changes at every quarter note. MusicXML uses per-bar average tempos. Printed tempo indications are sparser.

| Movement | Duration | Draft bars | Written attacks | Editable score | Playback | Pitch-frame F1 |
|---|---:|---:|---:|---|---|---:|
| I. Allegro maestoso | 22:10 | 545 | 12,144 | `outputs/1/score.musicxml` | `outputs/1/score.mid` | 67.8% |
| II. Andante moderato | 10:22 | 293 | 6,383 | `outputs/2/score.musicxml` | `outputs/2/score.mid` | 64.3% |
| III. In ruhig fließender Bewegung | 11:29 | 547 | 9,711 | `outputs/3/score.musicxml` | `outputs/3/score.mid` | 62.8% |
| IV. Urlicht | 4:59 | 106 | 760 | `outputs/4/score.musicxml` | `outputs/4/score.mid` | 71.8% |
| V. Im Tempo des Scherzos | 35:27 | 942 | 11,642 | `outputs/5/score.musicxml` | `outputs/5/score.mid` | 72.5% |

### What the Mahler comparison means

The input was the [DuPage Symphony Orchestra performance](https://archive.org/details/dupageso-2004-05-22), conducted by Barbara Schubert with vocal soloists and chorus at Edman Memorial Chapel, Wheaton, on 22 May 2004. Recording by Eric Pancer. The archive metadata does not name the soloists. Total decoded audio was 5,067 seconds. Movement boundaries come from the five files. Titles and performance credits were supplied for display. Inference received no score, meter, tempo, key, instrumentation list specific to the work, or reference MIDI. No notes were corrected by hand.

For a **secondary check only**, [scripts/mahler_check.py](../../scripts/mahler_check.py) compares the saved score to [a separate MIDI realization](https://gustavmahler.com/midi.html). It estimates the timing correspondence from the original waveform spectrum and the reference MIDI using dynamic time warping. It does this before reading the predicted notes. It samples active MIDI pitches at 5 Hz, counts a doubled pitch once, excludes unpitched drums, and pools true positives, reference positives and predicted positives across time. The pooled F1 is **69.1%**. Each crosscheck file also contains a linear-time baseline and a 30-second circular shift control.

The MIDI realization is another interpretation with its own timing and potential errors. The warp is approximate and can favor pitch agreement. Short events can fall between samples. Sustains contribute at many instants. This test cannot establish correct instrumentation, entrances, written durations, barlines or playability. The MIDI data is only used by the grader. It is never passed to the transcriber.

### Where it fails

Listen to the first low-string figure around 0:08 in movement I. The draft gets the opening C in octaves, then loses rapid intervening pitches. The same movement contains 63 spurious vocal attacks. In Urlicht the singer and bowed strings can land on the same vocal staff. In the finale the organ is absent from the draft. These are musically important errors.

Staves are concert-pitch sections with at most two rhythmic voices per staff. The score folds violin desks together. It does not distinguish all transposing instruments or separate vocal soloists, SATB parts and lyrics. Unpitched percussion uses a generic staff. Meter decoding currently represents two, three or four quarter notes per bar, with local triplets. It cannot write a literal 3/8 or 6/8 signature. The decoder uses one global key per movement. Ensemble dynamics are rough level estimates and note confidence is a model score, without calibration guarantees.

## Independent benchmark

[Beethoven Symphony Excerpt Dataset](https://zenodo.org/records/20344500), version 1.0, by Hans-Ulrich Berendes, Abhirup Saha, Ben Maman, Vlora Arifi-Müller and Meinard Müller. The data portal lists CC BY-NC-SA 4.0. Use the supplied tuning-corrected audio and note-level alignment tables. The [authors' companion repository](https://github.com/groupmm/bsd-code) describes the annotations. They are score alignments with uncertainty in performance timing.

The 80 real versions are split by symphony. BSED 01–10 are 40 training recordings, 11–12 are eight development recordings, and 13–20 are 32 held-out recordings from symphonies 6–9. No synthetic versions are used. This is a custom within-corpus split. Different performances of a score passage stay together. The public pretrained front ends have their own training histories. No guarantee is made about prior exposure by third-party models.

**Pooled test F1** from the complete results (`outputs/test.json`). Development results (`outputs/dev.json`) are separate.

| Requirement | Dettato pitched baseline | Orchestral decoder | After engraving |
|---|---:|---:|---:|
| Exact pitch and onset within 50 ms | 56.9% | 59.9% | 59.5% |
| Exact pitch and onset within 100 ms | 63.8% | 66.2% | 65.8% |
| Also correct section | 21.5% | 49.6% | 49.3% |
| Also correct section and release | 12.0% | 26.9% | 31.1% |
| Pitch, 100 ms onset, section, meter, bar position and written duration | — | — | 11.3% |

[The scorer](../../orchestra/grade.py) uses maximum-cardinality bipartite matching. Each attack can receive credit once. Reference doublings count separately. The section labels combine players of one instrument, trombone types and the bassoon family. A generic string-ensemble classification gets no exact-section credit. The Dettato baseline uses its own repaired notes and track grouping, before the new decoder and the separate percussion pass. These figures are local measurements under these rules. They are not the published Dettato benchmark.

For release credit the allowance is the greater of 50 ms and 20% of the reference duration. The written test uses meter plus start position and duration in fractions of a measure, with tolerance 0.002 for rounded annotations. It does not require the absolute bar number or release match. It also omits enharmonic spelling, dynamics, expression, voice identity and page layout. Post-engraving times are recovered from the predicted beat grid. The scorer does no time alignment on Beethoven. Pooled written precision is 14.0% and recall 9.5%. There were 8,332 predicted pitched attacks. Four versions of one excerpt are related observations, so the 32 recordings represent only eight independent passages.

## How it works

1. [listen.py](../../orchestra/listen.py) runs [Nathan Mills' Dettato](https://github.com/kobimusic/dettato) and [Beat This!](https://github.com/CPJKU/beat_this). A 144-second core with 12 seconds of context on each side bounds the pitched network's memory. An attack belongs to just one core. The full waveform, beat analysis and output still use memory proportional to duration.
2. Keep the repaired events along with secondary onset peaks above 0.075. Gather attack, sustain and release probabilities, hidden features and instrument evidence before the track merger discards alternatives.
3. [evidence.py](../../orchestra/evidence.py) builds two sparse neighborhood descriptions. One connects likely successive events using release gaps, register and timbre. The other records simultaneous intervals and chord position. [train.py](../../orchestra/train.py) fits six small classifiers, 190,734 parameters in total, on 11,492 candidates. One head predicts whether the attack is real and the others allow multiple instruments to share it. The decoder mixes these scores with acoustic evidence, applies register limits and suppresses duplicate attacks. The learned weights are in sections.npz (`weights/sections.npz`).
4. [pulse.py](../../orchestra/pulse.py) searches over time and tempo with a cost for abrupt accelerations. A second dynamic program chooses bar boundaries. [notation.py](../../orchestra/notation.py) groups simultaneous attacks, selects binary or triplet subdivisions, assigns chords and voices, and splits spans into tied conventional durations. [engrave.py](../../orchestra/engrave.py) and [export.py](../../orchestra/export.py) share the same rhythmic tokens.
5. The PDF comes from LilyPond. For long movements, the renderer finds cuts with few held notes. Continuation signs mark ties across independently engraved blocks. PDF header page numbers are local to a block. The contents page uses the combined PDF page index.

This run used one RTX 3090 with 24 GB and a Threadripper 3970X. The six small classifiers trained locally on CPU. The sum of elapsed acoustic-pass times for the five tracks was about 14 minutes, including overlap with benchmark processing. All inference was local. The project reuses pretrained networks.

See [getting started](../getting-started.md) for reproduction and the [resource list](../resources.md) for source credits.
