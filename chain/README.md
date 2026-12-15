# The differentiable chain

**Branch `explore/differentiable-chain`. Start here if you are new.**

The goal is a set of instrument models that can be trained, then adapted to one recording in minutes. Everything from the written note to the microphone is differentiable, so an error in the sound can correct any earlier decision: the room, the player, the loudness curve, or the time of a note.

```
notes ─▶ performer ─▶ curves ─▶ voice ─▶ room ─▶ microphone ─▶ sum of players ─▶ error
          player   performance  shared   recording  recording
                                + player
```

The words underneath are **scopes**. Every parameter has one. Adapting to a recording means fitting some scopes and freezing the others.

| Scope | Holds | Learned from |
| --- | --- | --- |
| `shared` | a network common to all players | many players, once |
| `player` | what makes this player this player | about 16 seconds |
| `recording` | room, microphone, mix | the recording |
| `performance` | pitch and loudness curves of one take | the recording |

## Status on 15 December 2026

**Built:** the chain, its exchangeable parts, the corpus, the benchmark, the tests and the baselines.
**Not started:** the approaches below. No neural network has been trained on this branch.

Four players are kept out of all training: the ChoraleBricks trumpeter (with their flugelhorn) and clarinettist, and the Aalto oboe and violin. Each model gets 16 seconds of one piece and then plays passages from other pieces.

| Model | Given | Harmonic error | Mel error | Level error | Adapting |
| --- | --- | --- | --- | --- | --- |
| Iowa bank, untouched (`bank-raw`) | measured curves | 6.67 dB | 2.88 dB | 0.30 dB | none |
| Iowa bank, adapted (`bank`) | measured curves | **5.70 dB** | 2.68 dB | 2.22 dB | 21 s |
| Fitted from scratch (`additive`) | measured curves | 5.93 dB | **2.64 dB** | 1.95 dB | 36 s |
| `additive`, fitted on the test passage | measured curves | 3.42 dB | 1.67 dB | 0.62 dB | per passage |
| Iowa bank, adapted | notes only | 6.82 dB | 2.92 dB | 3.60 dB | 21 s |

Harmonic error compares the relative strength of the first 16 harmonics with the real player's, frame by frame.

Recovering each player from a mixture, knowing the notes but not their levels:

| Mixture | Level error | Harmonic error | Fitting |
| --- | --- | --- | --- |
| Trumpet and clarinet | 0.62 dB | 3.32 dB | 76 s |
| Wind quartet | 1.76 dB | 4.60 dB | 109 s |
| Ten players of Mozart | 5.71 dB | 7.74 dB | 248 s |

The notes in these mixtures were measured on the isolated parts. Full numbers: [chain-baselines.json](../benchmarks/chain-baselines.json).

### What this taught us

1. **The gap to close is generalisation.** The additive model can reach 3.4 dB on these passages, but gets 5.9 dB from 16 seconds of another piece. Pretraining on many players competes for that 2.5 dB. A richer sound model has to lower the 3.4.
2. **Adaptation needs varied notes.** Sixteen seconds of one repeated high B♭ taught the violin model nothing. The benchmark now picks passages with many pitches.
3. **Unheard regions need a prior.** Without one, the microphone curve ran away at frequencies missing from the clip. Every stage now has a `prior()`.
4. **The room absorbs the player.** Adapting raises the level error from 0.3 to about 2 dB, because measured loudness already contains the room. A voice should learn a dry level, or the room should conserve level.
5. **Small mixtures already work, ten players do not.** In the Mozart the second horn is 12.7 dB out and the bassoon loses its pitch. Parts that double each other need help from pretraining.
6. **Ours sounds computer generated because its harmonics move together.** In a real trumpet or clarinet the upper harmonics each wander by 3 to 4 dB inside a held note. Ours wander by about 1. Copying the real movement into our quartet made it much better to the maintainer's ear. Something else is missing too. [The listening test](../docs/research/quartet-by-ear.md) has the clips and measurements.
7. **The scores above do not measure realism.** A recording disturbed to the same loudness-weighted harmonic error as our reconstruction sounds better. Judge every model by ear as well.

## The four approaches to try next

Each is one new file in `voices/` and one recipe in `recipes/`. They can be built in parallel, because none needs to change the core. Every one reports the same table.

| | Approach | Build | Source | The question it answers |
| --- | --- | --- | --- | --- |
| A | **Pulse shapes** | `voice/pulsetable`: a few learned waveform periods, mixed by a small network from pitch and level, plus filtered noise | [paper](https://audiolabs-erlangen.de/resources/MIR/2026-ICASSP-DiffPulse), [code, MIT](https://github.com/groupmm/libdamp) | Does a better sound model beat 3.4 dB on the test passage, and still generalise? |
| B | **Shared network and player code** | `voice/neural`: harmonics and noise from a recurrent network that reads `Signal.code`. Pretrain on the 34 training players, then fit only code, room and microphone. Add `unmix` with the network frozen and a learned prior on the curves | [cloning](https://dafx2020.mdw.ac.at/Proceedings/papers/DAFx20in22_paper_10.pdf), [mixtures](https://arxiv.org/abs/2609.14427) | How much of the 2.5 dB does pretraining win? Does it rescue the ten-player mixture? |
| C | **Curves to neural renderer** | `voice/flow`: a flow-matching network that turns pitch and loudness curves into a spectrogram or codec latent, then audio | [paper](https://arxiv.org/abs/2610.36786) | Is the sound more real than harmonics and noise, with the curves still editable? |
| D | **Timbre from a prompt** | a recipe around released weights: give it the 16 seconds, get the instrument with no fitting | [Point-and-Play](https://arxiv.org/abs/2610.19445), code and weights MIT. [AnySynth](https://arxiv.org/abs/2607.11143) has a demo only | What does a very large model get right without any adaptation? |

The listening test adds a proposal:

| | Approach | Build | The question it answers |
| --- | --- | --- | --- |
| E | **Generated movement** | `voice/living`: the editable harmonics of A or B, plus a small flow-matching network that supplies only the movement of each harmonic, given player, pitch and level | Can a small, editable model sound alive? |

A and B predict one best answer, which averages movement away. C, D and E generate it.

Two additions to the benchmark belong before the models: a score for movement, attacks and breath, and a blind listening page where 50% means nobody can tell.

Limits for a first smoke test: 30 minutes per training run, and the default quarter of the GPU per process (`CHAIN_GPU_FRACTION`). Four processes sharing a card distort each other's timings, so rerun those one at a time at the end.

Then compare strengths and weaknesses in one table, listen to the files side by side, and choose what to combine. Ideas already on the list:

- The shared network predicts a correction to the additive model instead of replacing it.
- Pulse shapes with a player code, so approach A gains pretraining.
- The neural renderer of C placed after any voice, as a finishing stage.
- Measured concert halls as the starting point for `space/room`.

## Use it

```bash
python -m chain.corpus build              # from local archives, 5 minutes
python -m chain.corpus list
python -m chain.bench run additive        # the four unseen players
python -m chain.bench run additive --notes
python -m chain.bench run additive --oracle
python -m chain.bench mix additive        # duo, quartet, ten players
python -m chain.bench table
python -m pytest -q tests/test_chain.py   # no recordings needed
```

Audio goes to `outputs/chain/`, next to the true recordings in `outputs/chain/bench/recording/`.

```python
from chain import Chain, build
from chain.fit import fit

chain = Chain({"voice": "voice/additive", "room": "space/room", "mic": "space/mic"})
fit(chain, signal, recording, scopes=("player", "recording"))
other = chain.swap(voice=build("voice/bank", instrument="oboe"))  # same room, another instrument
```

## Add a part

Drop a file in `voices/`. It is found automatically and the contract tests run on it.

```python
@register("voice", "mine")
class Mine(Stage):
    needs = ("f0", "loudness")  # what must already be in the Signal
    gives = ("audio",)  # what it adds
    scope = "shared"  # default scope of its parameters
    scopes = {"tone": "player"}  # exceptions, by parameter name

    def forward(self, s: Signal) -> Signal:
        return s.with_(audio=...)  # (batch, channels, samples)
```

A recipe needs only `adapt(signal, audio, about) -> play`, so an approach that does not fit the chain can still be compared. [baselines.py](recipes/baselines.py) is a complete example.

| File | Contents |
| --- | --- |
| [signal.py](signal.py) | `Signal` and `Notes`, what travels down the chain. 24 kHz audio, 250 control frames per second |
| [stage.py](stage.py) | `Stage`, the registry, `Chain`, `Ensemble`, scopes, save and load |
| [dsp.py](dsp.py) | oscillators, shaped noise, convolution, smooth filters |
| [performer.py](performer.py) | notes to curves by rule, and free curves for one take |
| [player.py](player.py) | the table of player codes |
| [voices/](voices) | `voice/additive` and `voice/bank` |
| [space.py](space.py) | `space/room` and `space/mic` |
| [analysis.py](analysis.py) | pitch, level, harmonics and notes from audio |
| [losses.py](losses.py), [fit.py](fit.py) | the error and the gradient descent |
| [corpus.py](corpus.py), [bench.py](bench.py) | data and the shared test |

## Data

The corpus holds 332 recordings with 6.3 hours of sounding music. Training may use 4.9 hours of it, from 34 pairs of player and instrument. Archives live outside Git, in any folder listed in `CHAIN_SOURCE`.

| Source | Contents | Licence | State |
| --- | --- | --- | --- |
| [ChoraleBricks](https://zenodo.org/records/15463260) | 11 wind players, 10 chorales, every part isolated | CC BY 4.0 | in the corpus |
| [PHENICX-Anechoic](https://zenodo.org/records/1289821) | full orchestra with no room, 4 pieces | CC BY-NC-SA | in the corpus |
| [TinySOL](https://zenodo.org/records/3685367) | single notes, 13 instruments used | CC BY 4.0 | in the corpus |
| [Bach Violin](https://zenodo.org/records/6050245) | 9 violinists | per recording | downloaded, needs a reader |
| [Detmold rooms](https://zenodo.org/records/4116247) | measured halls, including a 600-seat concert hall | CC BY 4.0 | downloaded, needs a reader |
| [Medley-solos-DB](https://zenodo.org/records/3464194) | 3-second solos from 128 flute, clarinet, trumpet and violin tracks | CC BY 4.0 on the record | 4.9 of 7.9 GB, resume with `curl -C -` |
| [TU Berlin Beethoven 8](https://doi.org/10.14279/depositonce-6729.2) | **full orchestra with no room**, 61 parts, three excerpts | CC BY 4.0 | fetch next, 2.0 GB |
| [URMP](https://zenodo.org/records/5034983) | **22 players in a booth**, 4.6 hours of parts with pitch and notes | CC0 | fetch next, 12.1 GB |
| [The Spheres](https://zenodo.org/records/17347681) | full orchestra, one section at a time | CC BY-SA 4.0 | `CloseSpot` folders only, about 1 GB |
| [KRAISLER](https://zenodo.org/records/21082251) | dry solo violin, 25 minutes | CC BY 4.0, research use | 102 MB subset |

URMP matters most for approach B: 22 more people, dry sound and exact notes.

**Keep tests clean.** The repository also uses URMP, PHENICX-Anechoic and MusicNet to grade transcription. An instrument model trained on one of them stays out of any transcription result reported on it.
