# Piccolo transfer at a second studio

This additional development check follows the small [Versilian
study](colours.md), where the single sustained piccolo comparison favored
the existing procedural instrument. Keep that result, both banks, and all
synthesis and scoring code frozen. The question is whether the fitted
piccolo transfers to a separate performer and studio.

Use the [Good-sounds v1.1 release](https://zenodo.org/records/4588740) by
Oriol Romani Picas, Hector Parra Rodriguez, Dara Dabiri and Xavier Serra,
Music Technology Group, Universitat Pompeu Fabra. The
[project page](https://www.upf.edu/web/mtg/good-sounds) credits Giuseppe
Bandiera as a co-author and describes the recording sessions.
See G. Bandiera, O. Romani Picas and X. Serra, *Good-sounds.org: a
framework to explore goodness in instrumental sounds*, ISMIR 2016.
© 2016 Music Technology Group, Universitat Pompeu Fabra.
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
This optional panel is only for local, noncommercial research.
No audio or extracted parameters from it enter the training sets,
listening examples, or published models.

Use all 96 ordinary isolated piccolo notes tagged `good-sound`, one
Neumann capture per performance. Exclude the simultaneous phone channel
and all deliberately impaired exercises. Use neither ratings nor annotated
timing boundaries. The source labels run from D5 through A♯7. Its numeric
semitone field starts at 62 for D5, so add 12 to express concert MIDI in
the convention C4 = 60. Apply the published tuning A4 = 442 Hz to both
models, with velocity 80, hold 2.2 seconds and player seed 931 as before.
No per-note pitch correction, level estimate or attack time goes into
synthesis. Only the metadata and the opaque, checksum-verified byte ranges
are needed before sealing the 33 pairs of predictions.

Follow the first study's resampling, high-pass filtering, onset detection,
and distance functions. The primary metric is the mean squared body
spectral distance across recordings. Also report attack and decay,
recording wins, and pitch wins after averaging repeats at each pitch.
Keep the first grade and report failures. No changes to the instruments
are authorized by this comparison.
