# Inverse Orchestra listening library

Run from the checkout with the released study outputs present.

```sh
.venv/bin/python -m scripts.study_library
```

Open `outputs/library-desk/index.html` in Chromium as a local file. Keep the release and library directories in the same relative locations. The page has a shared player for the linked WAVs. Select a track to play from its beginning. Click the time rail to seek or tab to it and use the arrow keys. Away from the page controls, Space pauses or resumes, the left and right arrows skip five seconds, and M toggles mute. The score and listening desk links open in separate tabs.

## What's in the library

With both concert drafts present, [Follow both concerts](count-disputes.md)
compares the two recording and playback clocks across all five movements.
The link appears when `outputs/count-disputes/index.html` exists.

The [MIDI example](play-midi.md) appears under **New compositions**
when the four local performances of *The Tern* and their receipts
are present. Switching between these takes keeps your current playback
position. The library checks for the same source MIDI, expected
profiles, equal durations and WAV hashes before offering the comparison.
The [two neutral transcriptions](tern.md) appear beside the MIDI
when `outputs/tern/study/desk/index.html` is available.

| Entry | Material |
| --- | --- |
| **A Lantern in the Reeds** | Original nocturne for wordless alto and chamber orchestra. Hear neutral synthesis and two renderings that apply controls estimated from the Amsterdam and DuPage Mahler recordings. The teaching study compares the synthetic performance with notes and parts recovered from that audio. The conductor book, 18 written parts, and MusicXML are linked directly. |
| **Mahler, Symphony No. 2** | Automatic transcription drafts from two concerts, DuPage in 2004 and Amsterdam in 1951, with synthesized score readbacks and conductor PDFs. The Amsterdam readbacks use ensemble and wordless models, with estimated solo and choir assignments in movements IV and V. Its finale is a separately preserved recovery from the same audio and code after the initial attempt failed. |
| **Andante and Urlicht** | The Andante desks compare two concerts and provide the revised readings. The Urlicht mixer offers each concert, recording-fitted wordless performance, and written readback. |
| **Choir excerpt** | Four synthesized SATB lines inferred from the DuPage chorus, independently playable alongside the synthesized ensemble. |
| **Haydn, Symphony No. 100** | The Echo desk aligns hypothesized repeats for listening and review. The library player also includes the automatic draft readback. |
| **Still Water, First Light** and **The Turning Stair** | Original miniatures by Inverse Orchestra, with their listening desks and an editable score for Still Water. |

The score drafts and choir assignments are automatic estimates. The comparative desks describe the limits of their alignment, inferred parts, and performance controls.

## Refreshing the page

Rerun the same command after a release. The generator updates its own HTML atomically after checking the required local links and audio frames. It compares all five draft readback paths and durations to the existing study desk manifest and checks Lantern's linked score and part files against the edition's digests. The single HTML file embeds the CSS, player, and media index. Audio, score pages, PDFs, and MusicXML remain in the release tree.

The Amsterdam Festival edition appears when all five `outputs/festival/edition/{1,2,3,4,5}/conductor.pdf` files, the combined `outputs/festival/edition/mahler-ii.pdf`, and the five `outputs/festival/readback/{1,2,3,4,5}/ensemble.wav` files are present. The main and per-movement desk links appear when `outputs/festival/desk/index.html` contains all five movement keys. The refined Andante and Lantern teaching studies appear when `outputs/andante-desk/index.html` and `outputs/selfplay/audition/listen.html` are available, respectively.

For a separate HTML location in the checkout, pass `--out path/to/index.html`. Links are generated relative to the selected destination. The source-only checkout has the generator and tests. The library page depends on the named local releases.

Run the fixture suite with `.venv/bin/python -m pytest -q tests/test_study_library.py`. If Playwright and its local Chromium are already available, it also exercises the real audio transport at desktop and mobile widths with the browser offline.

## Credits and usage

The page is for local noncommercial research listening. AGPL-3.0-only applies to the repository code. Concert recordings, source materials, and learned assets follow the terms of their respective sources.

- DuPage Symphony Orchestra with soloists and chorus, Barbara Schubert conducting, 22 May 2004, recorded by Eric Pancer. [Internet Archive](https://archive.org/details/dupageso-2004-05-22)
- Concertgebouw Orchestra, conducted by Otto Klemperer at the 1951 Holland Festival. Kathleen Ferrier sings *Urlicht* in the source concert. The recording comes from the FLAC published by Liber Liber. [Liber Liber](https://liberliber.it/autori/autori-m/gustav-mahler/sinfonia-n-2-in-do-minore-auferstehungssinfonie/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- Das Orchester Tsumugi, Takashi Inoue, Fukuoka Symphony Hall, 10 March 2024. IMSLP file 907152. [IMSLP](https://imslp.org/wiki/Symphony_No.100_%28Haydn%2C_Joseph%29) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- VocalSet v1.1 by Julia Wilkins, Prem Seetharaman, Alison Wahl, and Bryan Pardo, Northwestern University, for pooled vocal synthesis parameters. [VocalSet v1.1](https://zenodo.org/records/1203819) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Lawrence Fritts’ University of Iowa Musical Instrument Samples for instrument parameters used in *The Turning Stair*. [University of Iowa](https://theremin.music.uiowa.edu/MIS.html)
