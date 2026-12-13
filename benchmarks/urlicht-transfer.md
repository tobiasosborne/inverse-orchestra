# Solo singer transfer to a second historical performance

Take one complete [Liber Liber recording](urlicht-transfer.json) of
Mahler II, movement IV, *Urlicht*. The source is from the same
Amsterdam concert as the [Andante trial](andante-transfer.md).
[Kathleen Ferrier and the Concertgebouw Orchestra under Otto Klemperer](https://charm.kcl.ac.uk/pubs/DeccaH.pdf)
performed it at the Holland Festival in 1951. The source catalogue
gives [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Keep local recordings, estimates and renditions outside the repository.

This is a new vocal performance of a **known work**, with an already
studied recording environment. The [voice methods](../docs/research/aria.md)
and thresholds came from previous DuPage development. The MIDI proxy
is already known to the study authors. An independent reviewer is
transcribing the printed part without model access. The singer reader
has no access to that work. This comparison makes no claim of
unfamiliar repertoire, independent performers in the training data,
an exact vocal contour, or a verified full printed score.

## Freeze

Declare the complete inference file set, model weights, source choices,
settings, generator versions and hardware before requesting the audio.
Take FLAC first and fall back to MP3 for transport failure only.
Reject a recording outside two to ten minutes to catch a mistaken
file. This broad engineering check has no bearing on the tempo model.
Copy all PCM channels without tags or cropping. Record both hashes.
The listener receives one anonymous waveform. Its only musical
assumption is **one featured singer**, with no supplied voice type,
range, text, meter, player list, score, tuning, pulse or other audio.

Use the same isolated environment as for the Andante. The worker
sees neither reference, old score nor catalogue. Compute the full
orchestral reading independently. Use the same previously published
vocal estimator including six playback speeds, restoration to the
concert timebase, five orchestral views where available and a
single-line path with a phrase-dependent silence cost. The primary
is `solo`. Controls are `fixed`, `nominal`, `group`, `register`,
`pitch`, `steady`, `motion`, `no_attack` and the independent original
orchestral voice assignments. No substitute if a reading fails.

Keep the solo in seconds. Also place that line on the original orchestral
clock, preserving all other instrument assignments, note lengths and
identities. Report unmapped attacks in either direction. A spoken
text, an assumed pronunciation, or a hand-labeled sung vowel never
enters transcription. Seal the entire prediction, including errors,
and publish the digest before running the comparisons.

## Measurement

Primary is 5 Hz vocal pitch-set F1 against the separate MIDI realization
(SHA-256 `c052b61bb24f76fd87664b1a00d6869d2eb975075948f631c7acf37dbaf68d42`).
Use the same [prior diagnostic](../scripts/singing_proxy.py) as on
DuPage. Fit the time alignment from the **entire** mixed recording
and the entire non-drum arrangement, without a predicted vocal line.
Count each pitch and frame once against the voice tracks only. Evaluate
the monophonic melody on cell centers at the same times. The independent
general reader can propose more than one voice per frame.

Report voicing F1, precision and recall, linear stretching and a
30-second circular shift of the reference. No pitch, octave or clock
adjustments based on the vocal score. Note attacks, syllables and
notation need separate verification. This one performance cannot
establish statistical generalization. A later exact comparison against
the independently prepared vocal staff will be exploratory.
