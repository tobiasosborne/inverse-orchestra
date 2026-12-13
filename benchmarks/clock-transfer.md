# Can the first count and beat unit transfer to new repertoire?

The previous [live trial](../docs/research/chamber-live.md) left many
performances close to a useful clock except for one rate or initial
offset. The subsequent [entrance reader](../experiments/entrance/)
was developed after those grades. Freeze its first implementation at
`28ed9a794cb569e8b015d2c299a51f13ee100f0c` and use the exact code on a
fresh selection before reporting any further generalization. The earlier
Cambini and URMP results are development data.

## Public selection

Take **every** [MusicNet v1](https://zenodo.org/records/5120004)
catalogue row whose ensemble field is Wind Octet, Clarinet Quintet,
Pairs Clarinet-Horn-Bassoon, Wind and Strings Octet, String Sextet or
Viola Quintet. These categories broaden the earlier wind quintets to
other wind formations, mixed ensembles and larger string groups. The
21 individual recordings span eight works by Mozart, Schubert, Beethoven
and Brahms, about 8,896 seconds. No fixed-length excerpts. Keep every
recording, including difficult movements. Do not select by meter, score,
duration, sound, edition, prediction or labels.

The [object manifest](clock-transfer-sources.json) contains credits, mirror
paths, sizes and digests derived from public file and catalogue metadata.
The catalogue labels movements 1819 and 2416 as test recordings on the
mirror, with others under train. Use no part of this panel in local fitting
or selection. Credit John Thickstun, Zaid Harchaoui and Sham M. Kakade
and the performers and transcribers listed in the manifest. The data
release lists CC BY 4.0. All assets stay local.

Dettato's transcriber uses synthetic mixtures including URMP solos.
The grouping model trained on MusicNet is unavailable to the worker.
A vendor tuning utility is used, with no grouping weights. Published
upstream training descriptions cannot certify that no performance or
composition entered any pretrained component. Performers, MIDI authors
and the dataset construction may be shared with prior releases. The
actual test is new repertoire for this project's reader.

## Commitments

- Freeze the acoustic weights, worker files, environment and five
  alternatives before any target download. Use one fresh, isolated
  process per recording, no network, catalogue, answers, grouping weights
  or roster. Only waveform checksums appear in paths. No fitting across
  recordings. Supply the entire waveform up to its final sample.
- Use the existing ungrouped Dettato transcriber and evidence repairer.
  The original chamber clock uses its regular detector and its runtime
  beat signals. The new reader reuses that same 50 Hz evidence. On the
  exposed study, the supplementary signals for the new reader had to
  be recomputed on CPU after the first forecasts. For this trial we
  save the actual waveform envelope and accelerator beat logits.
- Keep the same pitches, acoustic attack times, release observations,
  placement code, duration rule and one concert-pitch part in every arm.
  A dummy chair satisfies the publisher's format and supplies no labels.
  The primary pair is the incoming `original` versus `entrance`. Also
  test the latter's `scale_only` and `origin_only` changes, and the
  previous `ranked` timing model. All methods use the original seed and
  commit their own resulting clocks. Do not pick a backup from the
  alternatives.
- Save 105 first reading records. Record every failure and give zero
  credit on its failed written score without a retry. A missing acoustic
  ledger counts as no detections. Preserve successful arms of an
  interrupted run and mark all missing arms as failures.
- Publish the prediction seal **before** fetching any new alignment
  CSV. Recheck all first prediction, source and model digests before
  evaluation. The evaluation uses no score files or native bar claims.

## Outcome

Primary is **exact elapsed pitch-onset F1** from the delivered concert
MusicXML. Join ties, count repeats and doublings separately, compare
concert pitch and elapsed quarter offset from tick zero without any
fitted shift or change of rate. Follow the [previous MusicNet
conventions](chamber-live.md), including 0.005 quarter tolerance only
for decimal serialization near a 24-PPQ grid point. A malformed attack
remains in the denominator. This measures timing in the aligned MIDI
representation. It cannot certify barlines, pickups, printed rhythm or
the origin convention of an independent engraved edition.

Report MIDI gate and named-note-value span agreement, acoustic pitch
at 50 and 100 ms, clock accuracy at ⅛ and ½ quarter and support counts.
There is no pitch-class or octave forgiveness. Average each recording's
F1 within work then weight works equally. Report pooled counts, all
movements and paired descriptive 95% work bootstrap intervals with
20,000 draws and seed 6251. The transfer criterion is a positive lower
bound on the paired primary gain and individual improvement on at least
five of eight works. Treat any changes after this trial as development.
