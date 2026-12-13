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

- [University of Iowa Musical Instrument Samples](https://theremin.music.uiowa.edu/MIS.html) for the [orchestral bank](research/library.md) and [paired training studies](research/portfolio.md). The [source inventory](../benchmarks/library-sources.json) records the exact files.
- [Versilian Community Sample Library](https://versilian-studios.com/vcsl/) for [measured percussion, harp and piccolo](research/colours.md). The [separate piccolo check](../benchmarks/colours-piccolo.md) uses [Good-sounds v1.1](https://zenodo.org/records/4588740) from the Music Technology Group at Universitat Pompeu Fabra, CC BY-NC 4.0, for evaluation only.
- [Vocadito v3](https://zenodo.org/records/5578807) (CC BY 4.0) and [Cantoría](https://zenodo.org/records/5878677) (CC BY-NC 4.0) provide voice recordings and pitch contours. See [credits and protocol](../benchmarks/singing.md). Keep models fitted to the combined material local for noncommercial research.
- [Schubert Winterreise v2.1](https://zenodo.org/records/10839767) for the [live song study](../benchmarks/lied.md). See the deposit and study protocol for credits and the separate restrictions on modified recordings.
- [University of Rochester Multi-Modal Music Performance](https://labsites.rochester.edu/air/projects/URMP.html) for chamber mixture tests. See [selection and attribution](../benchmarks/chamber-transfer.md) and [local preparation](research/chamber.md). Keeping the data local is a project distribution choice. Consult the source before considering any other use.

- [KRAISLER v1.0](https://doi.org/10.5281/zenodo.21082251) by Hyemi Kim, Jiyun Park, Sein Lee, Taegyun Kwon, Sunjae Won and Juhan Nam ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The [duet study](research/duet.md) uses violin and piano performances, stems, room simulations and separate performance and score annotations.
- [MusicNet v1](https://zenodo.org/records/5120004) by John Thickstun, Zaid Harchaoui and Sham M. Kakade ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The [duet](../benchmarks/external-duet.md), [violin](../benchmarks/phrase.md), [solo piano](../benchmarks/hammer-transfer.md) and [tuning](../benchmarks/piano-tuning.md) studies use disjoint panels from a [pinned mirror](https://huggingface.co/datasets/DreamyWanderer/MusicNet/tree/15078b3037afe83bdcacb9cea14232e4debffd2b).

- [QuartSet v1](https://doi.org/10.5281/zenodo.15708701) by Erika Rumbold and George Tzanetakis. The [string manifest](../benchmarks/quartset.json) contains selection metadata and checksums. The cited dataset uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [ChoraleBricks v1.0.1](https://doi.org/10.5281/zenodo.15463260) by Stefan Balke, Axel Berndt and Meinard Müller. The [wind protocols](evaluation.md) mix isolated performances and fit separate templates. The cited dataset uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Beethoven Symphony Excerpt Dataset](https://zenodo.org/records/20344500) for orchestral training and evaluation. The record lists noncommercial terms. Section weights trained on this corpus stay local.
- [PHENICX-Anechoic](https://zenodo.org/records/1289821) for isolated orchestral timbres and mixture tests. The research downloader also fetches the FluidR3 bank. Review each separately.
- [DuPage Symphony Orchestra performance of Mahler II](https://archive.org/details/dupageso-2004-05-22), Barbara Schubert conducting, recorded by Eric Pancer. The audio and score drafts stay local.
- Additional preview recordings are used by [a transfer experiment](../inverse/transfer.py). Availability and permitted uses can change.

## Publishing safely

The [ignore rules](../.gitignore) cover the project’s working directories, credentials, common media, scores, sound banks, archives, datasets and model formats. The [index check](../scripts/check_repository.py) catches tracked files that violate those patterns, binary or LFS content, unusual Git entry types and files larger than 1 MiB. It does not inspect licenses or guarantee that text is free of sensitive information.

Review every staged diff, including JSON, HTML, and Markdown. Imported code needs attribution, a license review and any required notices. If in doubt, keep the resource local and contribute a reference, a checksum and a reproducible procedure. Local bundle commands can collect recordings and derived assets. Review their contents before any distribution.
