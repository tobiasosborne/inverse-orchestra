# External resources

The project’s original code uses [AGPL-3.0-only](../LICENSE). Each external resource has its own terms. A package installer, download script or ignore rule cannot determine permission to train, redistribute or sell a derived product. Check the source, version and intended use before publishing any material.

## Model and tool sources

| Resource | Role | Acquisition |
| --- | --- | --- |
| [Dettato](https://github.com/kobimusic/dettato) | Note proposals, repairs, grouping and percussion | Install the pinned dependency and run `python -m scripts.fetch models` |
| [Beat This!](https://github.com/CPJKU/beat_this) | Beat and downbeat evidence | Same fetcher, with [checksums](../scripts/models.sha256) |
| [LilyPond](https://lilypond.org/) and [MusicXML](https://www.w3.org/2021/06/musicxml40/) | Engraving and schema validation | Python dependency and local schema cache |
| [FluidSynth](https://www.fluidsynth.org/) and SoundFonts | Synthetic training and audition | System library, TimGM6mb and optional FluidR3 |
| [EB Garamond](https://github.com/georgd/EB-Garamond) and [Lato](https://www.latofonts.com/) | Printed text | System font packages |

The model projects discuss training-data provenance in their repositories. Model binaries, local adaptations, audio plugins, system libraries and font files are excluded from this source distribution.

## Recordings and evaluation data

- [QuartSet v1](https://doi.org/10.5281/zenodo.15708701) by Erika Rumbold and George Tzanetakis. The [string manifest](../benchmarks/quartset.json) contains selection metadata and checksums. The cited dataset uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [ChoraleBricks v1.0.1](https://doi.org/10.5281/zenodo.15463260) by Stefan Balke, Axel Berndt and Meinard Müller. The [wind protocols](evaluation.md) mix isolated performances and fit separate templates. The cited dataset uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Beethoven Symphony Excerpt Dataset](https://zenodo.org/records/20344500) for orchestral training and evaluation. The record lists noncommercial terms. Section weights trained on this corpus stay local.
- [PHENICX-Anechoic](https://zenodo.org/records/1289821) for isolated orchestral timbres and mixture tests. The research downloader also fetches the FluidR3 bank. Review each separately.
- [DuPage Symphony Orchestra performance of Mahler II](https://archive.org/details/dupageso-2004-05-22), Barbara Schubert conducting, recorded by Eric Pancer. The audio and score drafts stay local.
- Additional preview recordings are used by [a transfer experiment](../inverse/transfer.py). Availability and permitted uses can change.

## Publishing safely

The [ignore rules](../.gitignore) cover the project’s working directories, credentials, common media, scores, sound banks, archives, datasets and model formats. The [index check](../scripts/check_repository.py) catches tracked files that violate those patterns, binary or LFS content, unusual Git entry types and files larger than 1 MiB. It does not inspect licenses or guarantee that text is free of sensitive information.

Review every staged diff, including JSON, HTML, and Markdown. Imported code needs attribution, a license review and any required notices. If in doubt, keep the resource local and contribute a reference, a checksum and a reproducible procedure. Local bundle commands can collect recordings and derived assets. Review their contents before any distribution.
