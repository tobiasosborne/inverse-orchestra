# Quartet 01 · audio to concert score

> Historical run · [Study index](README.md) · Files under `outputs/`, `weights/` and `runs/` are local artifacts.

The first exported prediction of *Ich steh’ an deiner Krippe hier* passed the [original checker](../../scripts/chorale_check.py). **214 exact written attacks, zero extras, matching parts and measure grid.** Repeating inference from a renamed WAV in a fresh directory with only the required modules and pretrained models produced byte-identical MusicXML. The SHA-256 digest is `999e5ec30f05318c9664f0be6aefcb0593e2f8a2cb467e55a61580455aaa6c03`. Every MIDI note agreed in pitch, part, written start and duration after accounting for initial silence.

This was a development target. The published arrangement and baseline errors were known during design. The transcriber got one mono waveform. It used no piece-specific roster, reference, isolated tracks or hand corrections. The acoustic front end combines [Dettato](https://github.com/kobimusic/dettato) and [Beat This!](https://github.com/CPJKU/beat_this). The first pass predates the optional spectral classifier. Waveform optimization and an LLM were both absent from this pass.

## Why this worked

The decoder in [chorale.py](../../orchestra/chorale.py) is specialized for steady, homophonic music. It estimates the typical number of sounding pitches, assumes ordered monophonic lines and follows their movements jointly. A Viterbi search weighs note continuity, melodic leaps, weak acoustic candidates and possible unisons. It distinguishes a continuing note from a reattack using the candidate identity. The same peak can support two performers. The acoustic classifier votes over each complete line and a one-to-one assignment names the instruments.

All five additions to the 209-attack baseline were B3. Three had a second candidate, one needed two players on a single peak, and one was a weak candidate at 23.031 seconds. The 214 attacks include 55 oboe and 53 each for clarinet, horn and trombone. The audio supports the pitches more directly than the number of players on the shared peak.

A common pulse quantizes attacks to eighths. The decoder scores possible regular meters and pickup lengths using downbeat logits. The winning reading was 4/4 with a one-quarter pickup. A performed final chord of about three pulses triggered an editorial rule. It writes a fermata and reserves a pickup-length silence when it fits. This matched the edition. The waveform alone permits other endings. The exact test covers pitch spelling, octave, staff, bar, offset, written duration, fermatas, key signature, time signature and measure lengths. Dynamics, page layout, exact acoustic releases and waveform fidelity are outside it.

## Other music and instrument lists

The [optional model](../../orchestra/chorale_timbre.py) compares harmonics that competing notes leave exposed. It measures amplitudes in the original mono mix and matches them against 673 isolated examples of 13 wind instruments from two separate chorales. It combines cosine similarity with a penalty for labels receiving less than one tenth of the strongest acoustic vote on a line. These scores are heuristic. Some lines expose very few usable notes. Zero usable notes triggers a fallback to acoustic votes.

Detailed results (`outputs/chorale/results.json`) cover six mixes of three other pieces. Each has an oboe, clarinet, horn and trombone version. In the alternate versions Crüger has trombone and tuba on the two lower lines, Drese has flute on the top line, and Gesius has trumpet on top. The list supplies only instrument names in arbitrary order. All 24 permutations produced identical XML in each list condition on Bach and the six other mixes.

| Method | Correct line labels | Matched attacks with instrument | F1 |
|---|---:|---:|---:|
| Network pooled over lines | 14/24 | 650 | 56.0% |
| Network and list | 18/24 | 851 | 73.3% |
| Network and timbre | 23/24 | 1,071 | 92.2% |
| Network, timbre and list | 24/24 | 1,124 | 96.8% |

One-to-one matches require the same instrument, nearest-semitone performed pitch and an onset within 100 ms. There are 1,160 reference attacks and 1,162 predictions. Labeling a line correctly gives no credit for individual missed notes. The audio-only timbre model confused the tenor trombone with a horn in the alternate Crüger mix. The transfer data share performers and recording conditions with the training material. The fusion rule was developed after inspecting the first mixes, and one alternate mix motivated more flexible handling of early entries and short releases. Treat the results as exploratory. The six mixes reuse musical material and carry no claim about new performers.

**None of the six transfer scores matched both the meter sequence and measure count.** The pilot decoder allowed one regular meter, with two through six quarters per bar. Crüger changes meter. In Drese the model wrote six beats where three were expected. In Gesius the first mix got 4/4 but produced 20 measures instead of 17. Separate stress tests of the Bach recording at half gain, with 257 ms of leading silence, and with added white noise at 30 dB SNR each passed the full written score check.

The next experiment should compare half, normal and double pulse rates, alternate barlines and meter changes. The `notation_evidence` field in the decision record exposes timings, downbeat logits, regular-meter candidates and the treatment of the ending. A score editor or LLM could rank readings against phrase boundaries and cadences. Preserve attack identities and grade pitch, player and meter separately. The current model assumes one to six distinct instrumental lines and sustained ensemble texture. It has no model for extended individual rests or crossing parts.

## Attribution

Source material by Stefan Balke, Axel Berndt and Meinard Müller, [ChoraleBricks](https://www.audiolabs-erlangen.de/resources/MIR/2025-ChoraleBricks), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Table 2 of the paper](https://www.audiolabs-erlangen.de/content/05_fau/assistant/00_balke/01_publications/2025_BalkeBM_ChoraleBricks_TISMIR_ePrint.pdf#page=9) describes the instrument codes. The mixes, acoustic templates, instrument assignments, transcriptions, perturbations and evaluation summaries are local derivatives. See the challenge specification (`outputs/candidate/README.md`) for recording and grading details.
Reproduction is documented in the [evaluation protocol](../evaluation.md).
