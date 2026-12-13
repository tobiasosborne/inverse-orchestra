# Written values with the attacks fixed

## Decision before transfer grading

Keep every score clock, bar, key, attack, desk, pitch, written onset and written event count fixed. Only select a duration, infer a detached articulation and reallocate overlapping voices as needed. [Write and audit](../../scripts/gatescore_predict.py) every edition as concert MusicXML and score MIDI. Compare exact rational spans after joining ties. Report the proportion of correct onsets with correct lengths separately from unconditional F1.

This is development on previously exposed material. We explored the URMP errors and selected features and rules on that collection. Withhold all arrangements of each composition together when fitting the numerical coefficients. Use the resulting models on the 34 original audio-only URMP ledgers. The main URMP comparison is elapsed pitch, section, onset and literal MIDI gate. Also inspect desk and nominal bar agreement. URMP supplies no independent printed note-value field.

For the nine earlier Cambini [pitch-only readings](chamber-live.md), keep the original clocks and apply the one common checkpoint fitted on all URMP works with a simulated notation prior. **Named value at the exact elapsed pitch onset** is the primary transfer comparison. Check raw MIDI timing and the original MusicNet decimal gate convention separately. For a simulation check, withhold 24 of the 57 [OpenScore quartet files](denomination.md) by credited composer and test the version without a waveform, with both assigned and collapsed staves.

Compare `full` with `original`, preserving all controls. The model combines 80% of a conditional logit fitted on URMP with 20% of the fit on disturbed performances of printed quartets. The controls include nearest acoustic contact, extending to the next attack, fixed rules, each fit in isolation, a single pass without repetition voting, a refit without the new waveform evidence and shuffled waveform profiles. The simulation has no audio and omits the last two controls. No reference alignment or clock correction enters an edition.

All 814 editions passed the ledger, MusicXML and MIDI checks before grading. The prediction base was `804b118f37886e6fe273b2e9c918129ffd8036d8` plus the study sources recorded by hash.

| First record | SHA-256 |
| --- | --- |
| Common checkpoint | `979134416dc433bf9b645400eac82b34d1b03d0cd6cee2caa245771eae6cb9ee` |
| Fitted models | `f15ef1fc0c97f1dc3dbe1113674714776ec75d83058295b48ddce26bc0bafc09` |
| URMP predictions | `48021dfa0e29bc5d7f8a05f8bb91163f1b2de7a54c1ce4d3c83830632377414c` |
| Cambini predictions | `52e74f23dafe4c27be5f853e670d733da800f4079a45b133069501e45707cff6` |
| Simulated quartet predictions | `8d65ebf0e43dc794fc2ab36919fa2caa3579e2abf86aa9c6a1c4965bafa4ccad` |
