# Urlicht: print-derived solo reference

A complete solo-voice reference was transcribed from the public-domain orchestral print for Movement IV. It is an independent grading artifact, not an input to the transcriber. The original source-only reference was hashed before the existing MIDI proxy was opened. The recording-only predictions had already been sealed. No model predictions or performance audio were read for this review.

The reference covers the full printed movement, including its initial fragment, changes of meter, sounding notes and silence. Note onsets and durations use rational quarter-note units; sounding ties are joined, and adjacent rests are represented as silence spans rather than individual rest glyphs. Each note has concert MIDI pitch and printed step, alteration and octave. The local validator checks contiguous physical bars, meter and extent, spelling against MIDI pitch, and complete monophonic coverage without overlaps or gaps. Fermatas and expressive delivery do not imply fixed performed durations. The JSON reference and generated reports contain no lyric text; the private source images retain the lyrics printed on the scans.

This is **one agent's review, without a human check**. The second print is a separately engraved, transposed vocal/piano edition; the two historical editions are related and cannot be treated as independent witnesses to every editorial decision. The manually read voices were compared after a fixed transposition and the primary orchestral spelling was retained. A shared error in the original readings was later found, so agreement between the two agent readings must not be mistaken for an independent human audit. The secondary bar grid was entered from the primary reading and visually compared, not reconstructed blindly by another reviewer.

## Sources and frozen artifacts

- Primary: Hofmeister's 1897 full-score edition, reprinted by Universal Edition, [IMSLP 415748](https://s9.imslp.org/files/imglnks/usimg/e/e2/IMSLP415748-PMLP49406-GMahler_Symphony_No.2_fe_UE_reprint_RSL1.pdf), catalogued as public domain. SHA-256 `e56f9fb7f1e6507483b8cee8d806e722d95d9be8a8c265adf509dcd0e7d5d3f6`.
- Comparison: undated Universal Edition vocal/piano print, [IMSLP 20458](https://s9.imslp.org/files/imglnks/usimg/f/f8/IMSLP20458-PMLP47568-Mahler_-_Des_Knaben_Wunderhorn_-_Urlicht.pdf), catalogued as public domain on the [collection page](https://imslp.org/wiki/Des_Knaben_Wunderhorn_(Mahler,_Gustav)). SHA-256 `3a08b38b3764975dc0935a4a156b6ab78cd782de932542cf8be32e538ac7b4c8`. The extracted scan does not establish a precise issue date. The [Mahler catalogue](https://www.mahlercat.org.uk/Pages/Symph2/Symph2prints.htm) documents reuse and revision of historical vocal-score plates, so shared ancestry is a material limitation.
- The first, print-only reference SHA-256 is `0e1d0db98005e362bf66b4a370b5e43895f0fc51df8d91797a158dd2e2cc0ef7`. Its contemporaneous source-comparison record is `2802a978d8e1617b6c6c2800e5a4c05a22568ddfde861b8a55645686cf603ffd`. Both remain unchanged.
- The MIDI comparison exposed one accidental-persistence error shared by both initial manual readings. The two scans were reinspected, and a **separate proxy-informed development correction** changed one pitched event. Its reference SHA-256 is `4b5f2872a95823fb0994722cfa43a542756760a12628625fdf663c5b27d0647d`; the local correction record is `87bef2872950dedd3b8acbc63b4eeeaee6764055a635d0b912138ccbba91c3a4`. The original key and any results against it must remain identifiable. The correction is not independent confirmation from the proxy, because the proxy prompted the reinspection.

The local ignored bundle contains both reference files, the source scans, the separate manually read secondary transcription, the source comparison and correction records. No score, pitch/time answer, lyric text, MIDI or recording is committed. A checksum manifest for the local artifacts has SHA-256 `ad22f788d1727ecc48b276e51302f570559a2d5af88c9d0244849f74bfe37e5a`.

## MIDI proxy audit

The existing [Junji Miki MIDI](https://gustavmahler.com/midi.html) was opened only after the print-only reference was frozen. The audit selected the uniquely named solo track from MIDI metadata rather than choosing a track by score agreement. Its local file SHA-256 is `c052b61bb24f76fd87664b1a00d6869d2eb975075948f631c7acf37dbaf68d42`. MIDI lyric and other text events are ignored, and no new recording was acquired or analyzed.

Against the **original** print key, raw absolute-coordinate comparison matched 6 of 129 attacks by pitch and onset, and 3 of 129 when duration also had to match. A separate diagnostic translated the MIDI by the difference between the two first vocal attacks; that offset was chosen after MIDI track metadata showed leading material and is **not** a blind primary metric. After that translation, 128 of 129 attacks matched by pitch and onset, while 74 of 129 also had the same duration. By attack order, every onset agreed after that translation; 55 MIDI notes had shorter durations, and none had longer durations. Across the print bars, the MIDI meter label agreed literally in all but one, where the signatures describe the same nominal span; no additional MIDI meter declaration fell inside a printed bar.

The separately corrected reference gives 129 of 129 pitch/onset matches and still 74 of 129 exact spans under the same translation. The corrected pitch agreement is not an independent metric: the only changed note was selected for source reinspection by this MIDI comparison. Both original and corrected results are retained. The MIDI encodes its own tempo changes and gated note lengths, supplies no reliable printed spelling, and has not been aligned to either performance. It can help establish a score-time correspondence in post-hoc development, but it does not certify performance timing, vocal releases, an orchestral score, or an audio-only prediction. Reference-informed analysis must not be presented as a fresh blind evaluation.

The first audit, the later expanded audit and the corrected variants have distinct local outputs. The final original-reference audit SHA-256 is `ef615deb5e9a0a882fa0f6b0ca0422f2727424f134a2281ce9b9057b5904e963`; the corrected-reference audit SHA-256 is `59356e7b68c69d1252dd2b7ca451b942aa2cbe57175463d0ecef98763371d4c0`.

## Local verification

With the ignored reference and source scans present, from the repository root:

```bash
export PATH="$PWD/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
sha256sum --check runs/urlicht-print/private/manifest.sha256
python -m scripts.urlicht_print \
  --reference runs/urlicht-print/private/print-reference.json \
  --reference-sha256 0e1d0db98005e362bf66b4a370b5e43895f0fc51df8d91797a158dd2e2cc0ef7 \
  --source primary=runs/urlicht-print/private/first-edition.pdf \
  --source secondary=runs/urlicht-print/private/vocal-score-ue.pdf
python -m pytest -q tests/test_urlicht_print*.py
```

A fresh original-reference proxy audit can be reproduced without audio or predictions. The output must be a new local path:

```bash
python -m scripts.urlicht_check \
  --reference runs/urlicht-print/private/print-reference.json \
  --reference-sha256 0e1d0db98005e362bf66b4a370b5e43895f0fc51df8d91797a158dd2e2cc0ef7 \
  --midi data/grading/4.mid \
  --midi-sha256 c052b61bb24f76fd87664b1a00d6869d2eb975075948f631c7acf37dbaf68d42 \
  --track-name ALTO \
  --output outputs/urlicht-print/proxy-audit-replay-next.json
```

`scripts.urlicht_print.load` verifies the reference digest before parsing; `validate` exposes exact bar starts and note/silence spans, and `verify_sources` checks the pinned scan bytes. `scripts.urlicht_check` verifies the MIDI digest, requires an unambiguous track name, pairs note-on/off events, and reports raw and first-attack-offset diagnostics separately. The synthetic tests cover pickup and meter changes, cross-bar spans, missing or overlapping coverage, spelling errors, source digest failures, MIDI track ambiguity and timing-offset controls.
