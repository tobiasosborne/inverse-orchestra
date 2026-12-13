# Benchmark inputs

Keep evaluation material separate from inference. The [QuartSet manifest](quartset.json) contains the three selected archive member names, roles and integrity checks. The audio and Humdrum files are downloaded into ignored directories. The two Mozart recordings share the same target. They count as one composition. All three examples have now been used for development.

- Erika Rumbold and George Tzanetakis, [QuartSet v1](https://doi.org/10.5281/zenodo.15708701), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The manifest selects excerpts and adds checksums. The [playing notes](playing.txt) accompany local editions.
- Stefan Balke, Axel Berndt and Meinard Müller, [ChoraleBricks v1.0.1](https://doi.org/10.5281/zenodo.15463260), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The wind test mixes and labels are prepared locally with `python -m scripts.chorale_eval prepare` and `python -m scripts.chorale_eval references`, respectively.

A benchmark can be reproducible without putting copyrighted scores, recordings or third-party model files into the source distribution. Review the upstream terms for each resource independently.

## Protocols by question

For the last verified state, see the [handoff](../HANDOFF.md).
For the order of experiments, start with the [roadmap](../ROADMAP.md).
The [reports](../docs/research/README.md) distinguish development results
from comparisons with predictions fixed before the reference was opened.

| Question | Selection, split and decisions |
| --- | --- |
| How do other transcription systems compare? | [Public scorer and Dettato](frontier.md), [YourMT3+](frontier-peer.md), [aggregate data](frontier-results.json) and [interpretation](../docs/research/frontier.md) |
| Can the full reader recover Mahler II? | [Orchestral drafts](symphony-first.md), [Andante recording transfer](andante-transfer.md), [conductor](conductor.md) and [long recordings](longform.md) |
| Do independent performances resolve a disagreement? | [Beethoven](corroboration.md), [fixed Andante clocks](corroboration-andante.md), [subdivisions](subdivision.md), [pulse phase](andante-phase.md) and [pitch names](andante-spelling.md) |
| What travels to a different score? | [Portable concert settings](visiting.md), [synthetic teaching](selfplay.md), [decisions](selfplay-decision.md) and [first listening receipts](selfplay-first.md) |
| How do the remaining Amsterdam recordings transfer? | [Three movements](festival.md), [vocal controls](festival-voices.md) and [the separate Scherzo print sample](scherzo-print.md) |
| Is the new clock useful outside the development material? | [Nine wind-quintet movements](chamber-live.md) and [eight further works](clock-transfer.md) |
| What happens on a new full movement? | [Classical transfer](classical.md) and [isolated reader](classical-reader.md) |
| Does player information help? | [Chamber mixtures](chamber-transfer.md), [decision rules](chamber-decision.md) and [player adaptation](adaptation.md) |
| Does the written score transfer? | [Quartets](quartet_clock.md), [new performances](counterpoint.md), [duet notation](duet-notation.md), [note lengths](values.md) and [beat units](denomination.md) |
| Can we identify a singer? | [Singing mixtures](singing.md), [operating points](singing-decision.md) and [Schubert with piano](lied.md) and [a second Urlicht](urlicht-transfer.md) |
| What do we learn from isolated instruments? | [Instrument library](library.md), [oboe](oboe.md), [timpani and other colours](colours.md), [piccolo check](colours-piccolo.md) and [bow transitions](transitions.md) |
| Does synthesis help find pitches in real recordings? | [Acoustic layers](layers.md), [resonance](resonance.md), [independent repertoire](resonance-transfer.md), [piano transfer](hammer-transfer.md) and [tuning](piano-tuning.md) |

Use the [evaluation rules](../docs/evaluation.md) for a new study. Store
fitted weights and all answer data locally. The repository can hold
protocols, catalogue entries, aggregate results and integrity digests.
