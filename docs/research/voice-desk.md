# Urlicht vocal listening desk

The local desk lets the listener hear the synthetic contralto, the synthetic orchestra, or their released gain-matched mix. The Amsterdam and DuPage recordings are independent sessions. Within each one, the concert, measured-time performance and written readback share a playback coordinate in recording seconds.

## Open and mix

Run from the repository root with the project's Python environment and the released local Urlicht artifacts.

```bash
python -m scripts.voice_desk --out outputs/voice-desk
```

Open `outputs/voice-desk/index.html` directly in a browser. Use a new or empty destination. Play prepares the selected take's audio locally. Switching between takes stops playback and resets the mixer. Keep the score folders in their relative locations to preserve the PDF and conductor-desk links.

- Use the source buttons to select the original concert, measured performance, or written readback. **A/B** returns to the previous source at the current time. Use **Space** to play or pause and **Left/Right** to seek five seconds.
- With a synthesis selected, choose **Both**, **Voice**, or **Orchestra**. The two faders apply independent attenuation from the released gains. **Restore matched gains** returns both faders to 0 dB and enables both stems. The original concert plays as a single stereo track.
- Click the vocal contour to seek, or use the note arrows to inspect recovered pitches one at a time. Zoom to a short passage or the full take. The pan arrows let you inspect a different time window, and **Follow** brings the playhead back into view.
- **Cue opening note** takes you to the Amsterdam D♭4 at 0:00.52–0:02.24. It is present in the measured performance and absent from the written timing. The written voice enters with its first assigned note at approximately 0:02.18. This is a difference between the two drafts.

## Audio and timing

The builder checks the sealed render outputs and the score and PDF receipts. In these releases the two stems sum to the ensemble within two least-significant PCM24 sample units, and their frame counts agree. It packages the five inputs per take as lossless FLAC in local script files. A file-based page can decode these inputs locally. A single Web Audio timeline schedules the stems and source modes together, with short crossfades on switching. Faders attenuate from the verified gains.

The pitch chart shows the machine's recovered attacks in concert pitch. The solo line can contain pitch, onset and duration errors. The same-time A/B buttons use the shared recording origin, with rough alignment between measured and written notes. Each source retains its released playback level. The measured render uses inferred vowel colours. The written render uses a fixed vowel colour. The contralto is synthetic and wordless, using a pooled voice model. The listening desk is for private research use.

The generated site occupies about 229 MiB and retains the original WAVs in their release directories. Offline Chromium played both released takes with zero network requests. At the early Amsterdam cue the measured voice produced signal, and the written solo stayed silent at the corresponding time. The synthetic browser control measures the actual output of the Web Audio graph while changing stem selection, faders, source and take.

## Credits

Kathleen Ferrier, contralto, with the Concertgebouw Orchestra conducted by Otto Klemperer. Holland Festival 1951, Amsterdam. Digital source from Liber Liber. [Liber Liber catalogue](https://liberliber.it/autori/autori-m/gustav-mahler/sinfonia-n-2-in-do-minore-auferstehungssinfonie/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

DuPage Symphony Orchestra with soloists and chorus, conducted by Barbara Schubert and recorded by Eric Pancer on 22 May 2004. [Internet Archive](https://archive.org/details/dupageso-2004-05-22)

Pooled vocal parameters from VocalSet v1.1 by Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo, Northwestern University. [VocalSet v1.1](https://zenodo.org/records/1203819) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Transcriptions and renders by Inverse Orchestra.
