# Hearing an attack in several recordings

This is a development study on **previously graded BSED excerpts**.
Only use audio, the excerpt groups and learned acoustic models at
inference. The single-recording benchmark remains separate.

Use excerpts 01–10 to fit. Omit two adjacent excerpts and all eight
renditions from both layers of the acoustic classifier in each of five
outer folds. Train the second layer within each fold on predictions
with a further two excerpts withheld from the first layer. Use the
outer-fold scores to train two pairs of logistic adjustments. Fix
the two [models](../experiments/corroboration/model.py) before issuing
any later forecasts.

- Training observations `3ec44c663ad65a32b8c854fd2ad389d73955cde75657ecb02a031819e7f91641`
- Recording paths `0b62a2ea0d4691fde0f5c206ead25ab57cdc2c55ad3609473c26b5a9248a6c3a`
- Combined fit `2d7e341b3ee44a1ee481a1b4452856eef95a1e140f67eaf7a2ca9e0390c42c43`
- One peer `9c034f35f378d16254031d653cb6a97808d7c662f0d35bac58268df58e481ea6`
- Three peers `a2aee464f0dcad4bf13f9683ebaa57de1abb59db4d5098e6fadf83da422cac40`

The forecast covers all four renditions each of 11–20. Keep the two
historical calibration excerpts 11–12 separate in reporting. **Primary**
is `three`, borrowing support from the other three performances, against
`single` and `self_three` on mean excerpt-level section, pitch and attack
F1 within 100 ms on 13–20. Average over takes within an excerpt before
averaging excerpts. Also report paired intervals from 20,000 draws over
the eight excerpts with seed 1843, pooled counts, per-section results,
pitch-only F1, 50 ms sensitivity and the release diagnostic. Multiple
excerpts share symphonies. No interval accounts for design selection.

Keep the endpoint, detected proposals, acoustic onset and release times,
one-copy policy and score threshold fixed. Require a local observation for
every accepted attack. Peers have no power to create a note at a new time.
No vote on that pitch is informative only where an alignment is trusted.
Detect physical correspondence from the waveforms before examining the note
estimates. Each attack can vote once per partner. Never borrow a score,
tempo map, part name or reference onset.

Check one fixed pairing per take (1–2 and 3–4), local terms with
identical alignment weights but no peer note evidence, local terms at
full weight, a 5 s displaced partner, cyclically permuted instrument
probabilities, a partner without local gating, a copy of the input,
a different excerpt and a deliberately forced different excerpt.
Compare one-to-one **net** hit changes to avoid counting the same
reference for several proposed edits. Do not select any of the twelve
outputs by their performance against the labels.

If the three-peer reader beats both specified controls and the paired
one-peer reader improves on the original on average, try a separate
two-performance diagnostic on the already exposed Mahler Andante.
Preserve the two native readings and use a fixed clock per target.
Even a successful result would only support a secondary multi-recording
mode. An ensemble of takes has more information and uses more compute
than the audio-only submission.
