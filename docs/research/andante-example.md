# Amsterdam Andante triplet example

Run from the checkout with the released Amsterdam Andante ledgers, orchestral readbacks, and local concert source present.

```sh
.venv/bin/python -m scripts.andante_example
```

Open `outputs/andante-example/index.html` in Chromium as a local file. The page embeds five excerpts for offline listening. The two conductor PDFs are relative links into the released proof directories. The generated page contains a licensed concert excerpt and is intended for local noncommercial research listening.

## Comparison

Press Play. A selects the concert, B the base readback on the alternative clock, and C the revised readback. Switching during playback preserves the current position. Loop repeats the excerpt. Select a bar, click a bass row, or use the position slider to seek. S toggles the two synthetic double-bass auditions. Space plays or pauses and the left and right arrows seek by half a second away from the focused controls.

Both scores have the same bar boundaries and [alternative 3/8 clock](andante-reading.md), including a count correction from DuPage. The first automatic edition chose 3/4. The excerpt is bars 54–59, from 1:41.348 to 1:51.643 on that clock. The 192 kHz concert excerpt is resampled to 24 kHz. The sealed ensemble WAVs are at 24 kHz, with time zero at sample zero according to their freeze receipts. The three stereo excerpts use the same sample window and carry separate broadband RMS gains for level matching. A 14 ms boundary fade avoids abrupt crop edges. Playback switches use a short crossfade. The written score clock approximates the placement of acoustic attacks in the concert.

The synthetic bass pair uses the written pitch, onset, and duration with one fixed harmonic timbre. The display uses sounding pitch names. Both readings contain 54 double-bass attacks at MIDI pitch 39. In the first eighth-note pulse, the original ledger places the attacks at ticks 0, 6, and 9 of a 12-tick pulse. The revised ledger uses ticks 0, 4, and 8. Most original durations are three ticks and most revised durations are four. The revised timing is audible in the synthetic comparison. E♭2 and D♯2 have the same frequency in the synthesis and the labels alone leave the audio unchanged.

## Selection after grading

The script ranks every continuous six-bar window with published strict written desk counts in both readings by the increase in the sum of those counts. Ties are reported and the earliest tied window is used. Twelve windows qualify. Bars 54–59 are the unique maximum, with 0 to 43 exact written desk matches over the sampled material. The next best window starts at bar 50 and gains 42. Selection deliberately favors the clearest published gain and makes this an illustration of the revision.

The generator uses the released aggregate to choose a window. It verifies the readback receipt digests against the corresponding ledger and WAV, and the proof audit against each conductor PDF. Run the synthetic fixtures with `.venv/bin/python -m pytest -q tests/test_andante_example.py`. With Playwright and local Chromium available, the fixtures also exercise playback, seeking, and source switching offline.

## Source credit

Concertgebouw Orchestra, Otto Klemperer conducting, Holland Festival, Amsterdam, July 1951. The source FLAC is published by Liber Liber. Editing for this page consists of excerpting, resampling, short fades, and broadband gain matching. The transcriptions and synthetic auditions are by Inverse Orchestra. [Liber Liber catalogue](https://liberliber.it/autori/autori-m/gustav-mahler/sinfonia-n-2-in-do-minore-auferstehungssinfonie/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
