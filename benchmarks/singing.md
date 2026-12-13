# Singing pitch in instrumental mixtures

Can the reader detect a held-out alto without confusing an instrument with a singer? This is a local research experiment. Keep every waveform, pitch contour and fitted model outside Git. No lyrics or singer identity condition the reader.

## Split and input

- [Vocadito v3](https://zenodo.org/records/5578807), Rachel Bittner, Katherine Pasalo, Juan José Bosch, Gabriel Meseguer Brocal and David Rubinstein. Use the pitch contours supplied with this release. Keep all takes by a given singer in one group. S1–S15 train, S16–19 and S21 calibrate, and S20 and S22–29 test.
- [Cantoría](https://zenodo.org/records/5878677), Helena Cuesta and Emilia Gómez. See Helena Cuesta, [Data-driven Pitch Content Description of Choral Singing Recordings](https://zenodo.org/records/6389642), PhD thesis, Universitat Pompeu Fabra, Barcelona, 2022. Use for noncommercial research only. Train on soprano, tenor and bass from CEA, EJB, HCB, LBM and LJT, including both halves of multipart pieces. Tune on the same voices in LNG and RRC. Test only the unseen alto on the four remaining works, SSS, THM, VBP and YSM. These are automatically estimated CREPE contours. Count confidence below 0.20 as silence and leave frames from 0.20 up to 0.60 unscored. Vocal estimates on this set cannot establish exact note or lyric accuracy.
- Back each singer with a different recording drawn from the [BSED](https://zenodo.org/records/20344500) real-instrument excerpts, with passages 01–10 for training, 11–12 for calibration and 13–20 for testing. BSED has been used in earlier orchestral work. The foreground and background are musically unrelated. This is a controlled collision test, with no claim about natural accompaniment.

Use 8-second windows. In training, vary the source pitch and speed, a stochastic impulse response and mixing gain. In evaluation, place five windows evenly across each Cantoría track and two across each Vocadito take. Repeat the same foreground with no backing, 0 dB and −6 dB relative to the backing. Normalize by the 85th percentile of short-time RMS with a floor at 15% of peak RMS. Include one purely instrumental window per background recording.

## Assessment

At 25 Hz compare voiced frames within 50 cents at fixed times with no octave forgiveness. Count a wrong pitch as both a false positive and a missed frame. Report voicing, pitch-only and instrumental false alarms. Primary result is mean pitch F1 over the four unseen alto works at 0 dB. Report quieter and solo controls separately. Average multiple Vocadito clips first by singer. Test labels stay outside the model and are opened for scoring only after predictions are sealed. The pre-existing partial corpus design by an earlier worker is a development resource. The new reader and all numerical comparisons start here.

For real music, report development diagnostics separately. Estimate voice presence in all five DuPage recordings without using the movement identity or a performance-specific roster to change the decision. There is no verified vocal contour for this concert. Keep these diagnostics separate from the test above.
