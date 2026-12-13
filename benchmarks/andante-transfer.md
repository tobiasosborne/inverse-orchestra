# Another recording of the Andante

This is the recording reserved in the [first symphonic
study](symphony-first.md). Use the complete [Liber Liber
file](https://liberliber.it/autori/autori-m/gustav-mahler/sinfonia-n-2-in-do-minore-auferstehungssinfonie/)
for the Concertgebouw Orchestra conducted by Otto Klemperer, Amsterdam,
Holland Festival 1951. The [discography](https://charm.kcl.ac.uk/pubs/DeccaH.pdf)
also lists these performers. The precise day differs across catalogues.
The [manifest](andante-source.json) lists the sources in preference order.
Take the lossless recording if it can be obtained, otherwise the MP3 of
the same recording. Store the transport choice, original and decoded
file digests, sample count, channels and rate. No listening-based choice
between encodings is allowed. The catalogue gives [CC BY-NC-SA
4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Keep the
recording, derived parameters and editions for local research.

## What this tests

We have studied the music, seen the earlier DuPage recording's grade,
and inspected the spelling, timing, meter and structural errors it made.
The independent variable here is **a different performance and recording
of the same work**. We cannot exclude exposure by third-party pretrained
models. A new performance does not make the repertoire or the design
blind. There is one recording in the comparison. Do not assign a
population-level confidence interval.

Keep performer names, date, work, reference counts, the earlier
performance, other estimates and all answers outside the listener. It
gets one complete anonymous PCM file, without tags, sample cropping,
time normalization or supplied roster. It may estimate tuning, duration
and channels from the signal. No overrides for meter, pickup, tempo,
key, expected note counts or orchestration.

## Decisions before obtaining audio

1. Publish code, settings and a hash of the exact acquisition plan,
   including the complete inference file set, model weights, hardware
   and installed Python runtime. Run fresh isolated rehearsals with
   synthetic material first.
2. Acquire the first available source and decode it once with libsndfile.
   Verify the declared input manifest. Hash the transport and PCM before
   forecasting. Preserve every failed worker or export, including
   interrupted runs. Use an empty cache. On Linux, launch one offline
   Bubblewrap worker exposing the declared inference files, a read-only
   waveform and new writable cache and output directories. No musical
   metadata or grade is mounted.
3. Retain the ten original [movement readings](classical-reader.md).
   The unaltered **integrated** choice remains primary regardless of all
   results. The `shorter` choice halves all lengths and changes the
   corresponding printed denominator. It was promising on DuPage after
   inspecting its grade. Treat it as a prespecified secondary test of
   that convention. It can never become the automatic primary here.
4. Add five secondary timing readings. Keep the integrated attack and desk
   assignments fixed. Use the first [URMP ranker](../docs/research/metre-rank.md)
   estimate with the original clock as a candidate, also its half-unit
   version, then the [count repair](../docs/research/time-repair.md).
   Evaluate separately the conservative whole-bar correction with pickup
   rounding, and its half-unit version. Freeze all choices. No oracle
   selection, take-specific threshold, or cross-performance comparison
   may influence these fifteen scores.
5. Seal the entire first panel including measured events, clocks, notation,
   MIDI, MusicXML, caches and any failure records. Publish the seal
   before invoking the sample or proxy grader. No attempt is replaced.
   Full-symphony consensus or human edits are later development work.

## Scoring

Use the [existing grading sample](../docs/research/andante-audit.md)
with exactly 342 reference attacks in 148 part-and-bar cells across
36 measures. Use the [same score parser and pinned
inputs](../scripts/andante_reading_grade.py) as the current DuPage
re-evaluation. Its **literal desk F1** for the *integrated* reading is
the primary. Require the exact pitch, spelling, desk, physical bar,
meter, rational within-bar offset and written duration after joining
ties. Only reviewed cells count. Keep missing desks as misses. Preserve
each secondary result separately, no post-hoc scale, shift or time warp.
A failed primary scores zero. Report coverage, errors outside the scope,
unplaced attacks, and exact section projection retaining multiplicity.

The continuous-time diagnostics use the existing MIDI realization at its
native quarter positions, filtering gate lengths shorter than five MIDI
ticks. Count exact pitch and section with one-to-one matching within 1/12
quarter. Also show unique pitch, frame agreement and bar count. These
are debugging signals. The score sample remains the only source for
the strict grade.
