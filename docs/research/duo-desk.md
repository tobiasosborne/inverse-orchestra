# Paired Andante listening desk

The desk places the released DuPage and Klemperer drafts of Mahler II, Andante moderato, side by side. Switch between their original recordings at the estimated corresponding moment, or compare the stereo readbacks of the two written drafts. Both editions use the preselected secondary 3/8 reading after an initial 3/4 reading.

## Open and use

Run from the repository root in the project Python environment with Poppler's `pdftotext` available.

```bash
python -m scripts.duo_desk --out outputs/duo-desk
```

Open `outputs/duo-desk/index.html` directly from disk. The builder writes to a new or empty directory. The audio and page images stay in the released studies. The desk uses relative paths, including its links to the full desks, conductor PDFs and editable MusicXML.

- Use **A** or **B** to switch takes. The scrubber and chart use DuPage recording time and show the corresponding Klemperer time. A fragment such as `#t=240` opens at 4:00 on the DuPage axis.
- **Set in** and **Set out** mark a shared interval. **Loop** repeats it on the active take. **Loop measure** uses the boundaries of that draft's current measure. The keyboard equivalents for the transport are **Space**, **A**, **B**, **←**, **→**, **[**, **]**, and **L**.
- Enter a measure number on either card to seek using its own clock. Open its full desk for a larger page or player parts. A printed navigation label confirms a local position within the page. A page range locates the measure at page resolution.
- Choose **Score readbacks** to audition the two recovered scores. The mode uses the shared written interval, from approximately 0:00.96 to 10:16.90 on the DuPage axis. The original waveform alignment extends to 10:22.44.

## Read the disagreement

The plot subtracts A's written measure position from B's for each corresponding moment in the waveform map. Each position consists of the measure ordinal and its fractional progress. A positive value means the Klemperer draft clock has advanced farther through its written measures. At A 4:00.00 the waveform map points to B 3:45.38, while the two drafts show measures 120 and 132. The shaded intervals come from the earlier synchronization report. The line and live comparison are recomputed from the released 3/8 ledgers.

The support ribbon summarizes waveform-feature similarity and gain over the fixed-offset baseline using roughly four-second time averages. The desk calls support stronger at similarity at least 0.70 and improvement at least 0.10. It calls support weaker below similarity 0.58 or improvement 0.025. Intermediate points show mixed support. These are display thresholds for the alignment evidence. The two score clocks and measure previews remain visible for inspection.

The builder checks the sealed synchronization outputs, the two release receipts, and both saved readback manifests. It verifies page cues directly from the published PDFs and reuses their existing 66 preview images. The original review WAVs use the released time-zero convention. The desk applies the supplied waveform mapping and each readback's saved conductor clock. It introduces no additional playback offsets or tempo stretching. Humanized attacks and browser seeks can shift what lies immediately around a boundary.

Offline Chromium played all four WAVs and checked matched seeks, looping, and the desktop and mobile layouts with zero remote requests. The generated HTML, CSS and JavaScript occupy about 0.44 MiB. The source recordings, PDFs and preview images remain local.

## Recording credits

DuPage Symphony Orchestra with soloists and chorus, conducted by Barbara Schubert and recorded by Eric Pancer on 22 May 2004. [Internet Archive](https://archive.org/details/dupageso-2004-05-22)

Amsterdam Concertgebouw Orchestra, conducted by Otto Klemperer at the 1951 Holland Festival. The desk uses the local 24 kHz excerpt from the published FLAC via Liber Liber. [Liber Liber catalogue](https://liberliber.it/autori/autori-m/gustav-mahler/sinfonia-n-2-in-do-minore-auferstehungssinfonie/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Transcriptions and renders by Inverse Orchestra.
