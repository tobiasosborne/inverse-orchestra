# Written unit experiment

Can anonymous event timing and pitches help choose a printed unit when all bar times and the number of counts per bar are fixed? Decide on the average negative log probability of the source denominator. Compare with smoothed training frequency conditional on numerator and with evidence shuffled among different works sharing that numerator. Require improvement over both on jittered held-out songs and on jittered quartet transfer before recommending the model as evidence for another ensemble. Report uncertainty, top choice, singleton precision, coverage of the proposed set and rare-label failures. Score each work equally within a panel. A correct denominator on a supplied bar map measures only one decision in transcription.

## Frozen population

Use OpenScore CC0 transcriptions from the [Lieder](https://github.com/OpenScore/Lieder/tree/38c5db510224d9facdc4b08d741fc788cfb58ea8) and [StringQuartets](https://github.com/OpenScore/StringQuartets/tree/2614b0b2958dd1ce3f52e172a43e5f4d0e29570f) repositories. The [fetch script](../scripts/denomination_fetch.py) pins Git commits, SHA256 over selected paths and blob IDs, and verifies each MusicXML blob. Skip the parser pilot (Abbott), the target composer and seven composers reserved for earlier project studies. Exclude every remaining song composer from the quartet panel. No external files are redistributed.

Use the case-folded surname before the first comma in the OpenScore directory for assignment only. Interpret SHA256 over its UTF-8 bytes as a big-endian integer modulo five. Values zero through two enter training, three enters calibration and four enters the test. This keeps song cycles together. There are 822 training, 175 calibration and 223 test files, with 57 additional quartet files for transfer. Use the first eligible span in each song and every eligible span in each quartet. A span is a run of at least eight consecutive full measures where all parts agree on a single numeric meter. Keep the first 24 measures at most. Ignore repeats, omit unmeasured grace attacks, join ties and crop sustained sounds at the edges. Record files without an eligible span. Tabulate unsupported numerators or denominators separately from the supported conditional task.

## Input and controls

For each span remove the denominator, normalize each measure to its numerator in counts, sample 0.35–0.85 seconds per count independently of the answer and vary each count by a lognormal factor with log SD 0.06. The two conditions share the same count times.

- Clean events follow that clock exactly.
- Jitter shifts starts by Gaussian noise of SD 0.035 counts, scales lengths uniformly by 0.65–1.08 and adds Gaussian length noise of SD 0.045 counts. Delete 10% and insert delayed octave errors with 4% probability. Perturb intermediate clock knots by Gaussian noise of SD 0.035 nominal counts. This tests a synthetic perturbation, with the correct grouping and a good time map.

Use only start, release and MIDI pitch with the count path. Exclude recording identity, titles, composer, tempo directions, conductor scores, voices and written columns. Verify identical probabilities and choices when each input is deliberately relabeled in every supported unit. In a separate ambiguity control treat each of these four equivalent spellings as equally likely. The simulations do not measure tempo selection or accuracy on real recordings.

## Protocol

1. Inspect training scores only. Compare residual multinomial logistic models against smoothed prevalence by fivefold grouped cross-validation on training composers. Require at least ten minority works and positive held-out log gain to activate a residual. Calibrate per numerator using the lower tenth percentile of true-class probability across calibration songs, taking the worse of the two conditions per song.
2. Run inference on anonymous held-out simulations. Save predictions for clean and jittered inputs and seal the source, model and event hashes before reading test labels. Distinct scores from the same quartet remain one work for aggregation.
3. Grade the sealed predictions. Average the log score of every possible same-numerator donor section in another work as the shuffled control, with prevalence as fallback when no donor exists. Compute paired 95% intervals by resampling composer clusters with replacement 5,000 times. Report rare spellings separately. Calibration applies to these simulated conditions only and is descriptive under composer and ensemble shift.
