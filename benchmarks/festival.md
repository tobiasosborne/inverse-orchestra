# Completing the Amsterdam concert

Freeze one input, one primary reading and all controls before acquiring
each of the three remaining movements of Mahler’s Second Symphony in
the 1951 Holland Festival recording. Movements II and IV have already
been used. Keep their [Andante](andante-transfer.md) and
[Urlicht](urlicht-transfer.md) trials intact.

**This is transfer to unheard recordings of familiar music.** The
composition, digital collection and much of the performing and recording
context are known. Prior experiments used a different orchestra for all
five movements, and prior inspection of those results influenced the
algorithms. No claim of transfer to a new work, independence of the
three movements or complete notation accuracy follows.

## Sources

[Liber Liber](https://liberliber.it/autori/autori-m/gustav-mahler/sinfonia-n-2-in-do-minore-auferstehungssinfonie/page/2/)
credits the Concertgebouw Orchestra, Amsterdam Toonkunstkoor, Kathleen
Ferrier and Jo Vincent under Otto Klemperer. The catalogue lists
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Keep recordings, fitted assets and all study materials local for
noncommercial research. The public repository carries code and
aggregate results. Retain the first complete source and decode it to
an untagged float WAV with the same sample rate and channels.

The [catalogue](festival-sources.json) fixes FLAC before MP3 and broad
duration sanity limits, in seconds, for movements I, III and V. These
limits protect against an unrelated response or a partial file.
Acquisition has no access to any prior acoustic estimates or reference
data. See [the runner](../scripts/festival.py).

## Readings

1. Use one fresh cache per movement. Limit the [isolated worker](../scripts/festival_listen.py)
   to a single anonymous recording, its predeclared code and weights.
   No network, titles, target list, supplied instruments, composer, key,
   meter, bar count or preliminary time maps. Use the same fixed seed and
   settings as in the Andante. The primary is the existing `integrated`
   orchestral reading. Save the acoustic inventory and all placement losses.
2. On the primary clock try a local phase correction for subdivision
   selection, then separately remove the last duration pass. In the
   phase experiment a sequence of small ensemble delays competes
   under smoothness and timing priors. At each pulse integrate over
   candidate straight and ternary grids. Retain the resulting supported
   attacks under the original timing tolerance. The temporary clock
   is discarded. Also issue the `shorter` and `longer` alternatives at
   half and twice the printed values, plus phase on `shorter`.
   No choice between them may use the answer.
3. For V only, run the predeclared [four-part listener](../docs/research/choir-read.md)
   as a separate experiment on that same recording and its five new
   acoustic views. The assumption of a four-part chorus applies here
   only. Use the existing `fused` decision at 0.30 and compare solo,
   raw and equal-pitch-budget controls. No part of this output
   enters the primary orchestral worker.
4. Save all attempts and hash every forecast before consulting the
   corresponding reference. A new attempt cannot replace the first.
   Seal interruptions with missing arms counted as failures. Keep a
   record of any evaluation repair and rerun it on the frozen forecasts.

## Measures

The only full reference available here is [Junji Miki’s different
MIDI realization](https://gustavmahler.com/midi.html). Its encoding is
not a definitive score. Parts can merge, timing can be adjusted for
playback, and repeat structure and lead-in may differ.

- The main orchestral [diagnostic](../scripts/festival_grade.py) is
  identical MIDI pitch and elapsed onset within 1/12 of a quarter
  from zero. Match repeated and doubled events one-to-one, ignore
  staff identity and count all pitched events. Exclude the generic
  unpitched staff and MIDI tracks with DRUM in their name. Keep the
  existing bar positions. Audit MusicXML and score MIDI against the
  ledger before reading its timing. Report per movement, including
  proposals, losses, bars and failed editions.
- Also report literal elapsed onsets and tests with the initial time
  removed from **both** sides, at fixed scale factors ½, 1 and 2.
  These secondary scores do not change the submission.
- Independently align the MIDI realization to the waveform with the
  original 5 Hz spectral path. Compare concert-pitch presence from
  each written score played on its own inferred clock, ignoring
  multiplicity and instrument. Compare with linear timing and a
  circular 30-second reference displacement. The primary choral
  diagnostic uses that same time-aligned pitch-set F1 for the vocal
  pitches only. Check false alarms and role confusion separately.
- A failure counts as zero. The procedure offers no claim about
  enharmonic spelling, printed lengths, score completeness or
  readiness for performers. Preserve the alternative readings even
  if they lose.
