# Offline orchestral study desk

The study desk opens the printed conductor draft alongside its rendered readback. It uses local files, system fonts, and browser media controls. The five-movement index shows the actual first page of each draft. Each movement links to its conductor PDF, editable scores, MIDI, and available parts. The executable score and its published files remain the inputs to the desk.

## Build and open

Use the project Python environment and Poppler's `pdftotext` and `pdftocairo`. Run these commands from the repository root.

```bash
python -m scripts.study_desk series --workers 3
```

Open `outputs/study-desk/index.html` in a browser. Select Movement II or append `#movement=2&bar=58` to open its study desk at measure 58. The builder reads the known sealed ledgers through `scripts.symphony_editions.ledgers()`, binds the five review PDFs to their publication receipts and uses the existing local readback WAVs. It writes to a new or empty directory. The audio and PDF links are relative to the generated index. Keep their source directories in the same relative locations when moving the desk.

Build a separate desk for any `symphony.score.Score` JSON with a conductor PDF and WAV.

```bash
python -m scripts.study_desk single runs/example/ledger.json outputs/example/conductor.pdf \
  outputs/example/mix.wav --title "Study movement" --out outputs/study-desk/example
```

`--edition-audit` attaches a separate publication receipt and editable files. By default the builder uses an `audit.json` alongside the PDF when present. Optionally pin this receipt with `--edition-audit-sha256`. Use `--hearing` to add a second WAV and `--original` to link an authorized local recording. For a manually aligned WAV, `--readback-origin` and `--hearing-origin` give the draft-clock seconds represented by WAV time zero. A saved renderer receipt supplies that origin when available. `--hearing-root` on a series adds one hearing WAV per movement from numbered subdirectories.

## Navigate and review

- Press **Space** to play or pause, **Left/Right** to seek by measure and **Page Up/Page Down** to turn pages. The numbered fields and printed navigation points take pointer input.
- **Follow** turns the score pages during playback. **Width** and **Fit page** switch between a larger reading view and the whole printed page.
- **Set A** and **Set B** include both indicated measures in the loop. Press **Loop** to repeat the selected measure or range. The keyboard equivalents are **[**, **]**, and **L**.
- Read the evidence for the selected bar alongside the notation. Note support and part affinity are median detector scores on a 0–1 scale. Onset drift shows the 90th percentile of the absolute difference between assigned attacks and their positions on the draft clock, with a separate count above 100 ms. These are measurements of the draft and its input evidence.

## Page and audio alignment

Page images come directly from the conductor PDF. The builder extracts the bounding boxes of printed numbers, finds a consistent left-margin column in page and system order, and checks those numbers against the draft's numbered bars. A bound publication also supplies the expected rehearsal interval. Rehearsal numbers must occur near a compatible system and have the expected typographic scale. A printed navigation point can be clicked in the score. Unmarked bars between proven page starts use the corresponding page range. When evidence ends, the desk leaves the page location unverified and keeps manual browsing available. A separately supplied PDF without a receipt keeps its pairing unverified.

The readback path checks the WAV and manifest hashes, score identity, declared render configuration, sample rate and audio window. It reconstructs the renderer's shared conductor clock, including the inherited version-1 manifests. Workspace timing follows this bar clock and separately reports the largest barline shift from the score clock. Humanized attacks and room sound can arrive at slightly different times. Hearing-mode or unreceipted WAVs use the supplied or assumed audio origin with the draft clock. Track switching retains the fraction through the current measure. Browser loops seek at playback update intervals, so their boundaries are suitable for measure study.

## Local study run

The five DuPage drafts supplied 288 conductor pages. The desk found starting bar cues for all of them and had page locations for all 2,636 draft measures. The original source WAVs and edition outputs stayed in their existing directories.

| Movement | Draft measures | PDF pages | Printed system numbers | Rehearsal numbers | Readback barline shift, max |
| --- | ---: | ---: | ---: | ---: | ---: |
| I | 744 | 86 | 110 | 31 | 64.1 ms |
| II | 302 | 35 | 51 | 16 | 47.4 ms |
| III | 587 | 64 | 84 | 33 | 31.0 ms |
| IV | 226 | 11 | 23 | 14 | 36.1 ms |
| V | 777 | 92 | 115 | 48 | 75.9 ms |

The full build took about 43 seconds using three CPU workers and approximately 34 MiB for the desk and page images. The separate Movement II entry point is `outputs/study-desk/andante/index.html`. The tests cover pickup numbering, stripped PDF music glyphs, absent page cues, source fingerprints, relative paths, partial audio coverage, and loop and seek logic. The optional browser test opens the generated file directly in an installed Chromium, checks audio-track switching and loops, and checks that all requested assets are local.
