# What makes a quartet sound computer generated?

Part of [the differentiable chain](../../chain/README.md). Recorded on 15 December 2026.

The additive model was fitted to a 12-second mixture of trumpet, clarinet, baritone horn and bass clarinet, given their notes. Its reconstruction is easy to tell from the recording. These clips ask why, by changing one ingredient of the real recording, or of ours, at a time.

One listener, the maintainer, compared labelled clips. The measurements use the isolated recordings from ChoraleBricks.

## What was heard

| Clip | Verdict |
| --- | --- |
| Real quartet with every harmonic's average strength disturbed by 3 dB | Better than our reconstruction. The upper harmonics carry "reality" even when distorted |
| Our reconstruction | Worst of all. It sounds computer generated |
| 1. Real quartet, harmonics of each note forced to move together | Not as bad as our reconstruction |
| 2. **Our reconstruction with the real movement of each harmonic copied in** | **Much better** than without it |
| 3. Real quartet without breath and attacks | Not as bad as our reconstruction |

## What was measured

Movement is the average departure of a harmonic from a fixed ratio to its note's level, inside held notes.

| Player | Harmonics | Real | Ours |
| --- | --- | --- | --- |
| Trumpet | 1–4 | 1.0 dB | 1.0 dB |
| Trumpet | 5–10 | **3.8 dB** | 1.3 dB |
| Clarinet | 1–4 | 0.9 dB | 0.6 dB |
| Clarinet | 5–10 | **2.6 dB** | 1.0 dB |
| Clarinet | 11–25 | **3.6 dB** | 1.1 dB |
| Baritone horn | 1–4 | 1.6 dB | 0.9 dB |
| Baritone horn | 5–10 | 3.8 dB | 3.1 dB |
| Bass clarinet | 1–4 | 1.1 dB | 1.1 dB |
| Bass clarinet | 5–10 | 2.0 dB | 1.8 dB |
| Bass clarinet | 11–25 | 2.8 dB | 2.3 dB |

Two more differences stand out, both in the bass clarinet. The first 60 ms of its notes are 4.4 dB out in level, against 1.5 to 1.8 dB for the other players. Between its harmonics our version is 12 dB too quiet.

## What follows

1. **Movement is a large missing ingredient.** Adding it made our version much better.
2. **It is not the only one.** The real recording survives losing its movement, and survives losing its breath and attacks. Our version still lacks something both of those clips keep. Both retain each real note's own balance of harmonics, which our model replaces with one smooth rule for pitch and level. Removing several ingredients from the real recording at once is the next listening test.
3. **Average harmonic error does not measure realism.** Counting loud harmonics more, our version matches the 3 dB clip, 26% against 27%. It sounds clearly worse.
4. **Fitting to the average removes movement.** A model trained to give the single closest answer settles on none. The movement has to be generated.

Clip 2 copies everything in a harmonic that a fixed ratio to the note's level leaves out, up to about 25 changes a second. That includes the way upper harmonics arrive after lower ones at the start of a note.

## How large an error can be heard

[Horner, Beauchamp and So (2004)](https://cmp.ischool.illinois.edu/beaucham/papers/JASA.09.04.pdf) disturbed the harmonics of single notes from eight instruments and asked listeners to tell them from the original. The same loudness-weighted error was computed for our disturbed quartets.

| Our scale | Their scale | Listeners correct, 50% is guessing |
| --- | --- | --- |
| 1 dB | 9% | 50–60%, measured at 8% |
| 2 dB | 18% | 60–85%, measured at 16% |
| 3 dB | 27% | 80–95%, measured at 24% |
| 4.6 dB | 42% | 88–100%, measured at 32% and 48% |

About 1 dB of harmonic error is therefore the target for tone. The finish line for realism is a blind test at 50%.

## Local files

Clips and the scripts that made them are in `outputs/chain/hearing`: `make.py` for the disturbed quartets and `life.py` for movement, breath and attacks.
