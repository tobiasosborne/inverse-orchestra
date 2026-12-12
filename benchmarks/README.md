# Benchmark inputs

Keep evaluation material separate from inference. The [QuartSet manifest](quartset.json) contains the three selected archive member names, roles and integrity checks. The audio and Humdrum files are downloaded into ignored directories. The two Mozart recordings share the same target. They count as one composition. All three examples have now been used for development.

- Erika Rumbold and George Tzanetakis, [QuartSet v1](https://doi.org/10.5281/zenodo.15708701), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The manifest selects excerpts and adds checksums. The [playing notes](playing.txt) accompany local editions.
- Stefan Balke, Axel Berndt and Meinard Müller, [ChoraleBricks v1.0.1](https://doi.org/10.5281/zenodo.15463260), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The wind test mixes and labels are prepared locally with `python -m scripts.chorale_eval prepare` and `python -m scripts.chorale_eval references`, respectively.

A benchmark can be reproducible without putting copyrighted scores, recordings or third-party model files into the source distribution. Review the upstream terms for each resource independently.

See the [real-recording adaptation protocol](adaptation.md) for the next panel and the predeclared decision rule.
