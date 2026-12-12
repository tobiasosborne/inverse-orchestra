# Paired checks after the section study

These follow the [frozen section experiment](resonance-decision.md) on the
same exposed eight Beethoven passages. They measure recording-condition
sensitivity and changes to written events. Neither introduces fresh works.
Keep the original section predictions and grades unchanged.

1. Repeat projection on `wav_44100`, the versions without the dataset's
   440 Hz correction. Leave the detected pitches, times, attack probabilities
   and detector priors from `wav_44100_440Hz` unchanged. The combination
   therefore uses two versions of the same recording. The waveform-only
   classifier still receives just the original waveform and the proposed
   concert pitches and times. Keep all previously fitted models fixed.
   Compare shared, correct and mismatched profiles at the original .44
   threshold. Also apply the estimated tuning alone and all calibration
   components except tuning. Check all 32 takes, the disjoint later halves
   and paired first-choice accuracy.
2. Use original 440 Hz predictions at .44 from the prior seal. Engrave the
   original, matched detector-only control and shared waveform fusion with
   the same existing pulse and notation code. Preserve and verify the
   resulting MusicXML and MIDI before opening the written score references.
   Compare section and desk F1 under the
   [exact written scoring rule](../docs/research/beethoven-written.md).
   Include absolute bars, literal time signatures and written durations.
   A change in doubling can change the pulse chosen for the entire passage.
