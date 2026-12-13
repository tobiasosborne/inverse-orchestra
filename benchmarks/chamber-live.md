# Fresh clock transfer on live chamber music

Compare the original chamber clock with the automatic URMP-trained ranker on the same recorded pitches and attacks. Use the complete MusicNet performances of Giuseppe Maria Cambini's three wind quintets. The study has three independent works, three movements per work and one credited ensemble. It measures work transfer in a particular acoustic and instrumental setting. [MusicNet release](https://zenodo.org/records/5120004)

## Panel locked from catalogue metadata

| Work | Complete movement IDs in order |
| --- | --- |
| Cambini Quintet 1 | 2075, 2076, 2077 |
| Cambini Quintet 2 | 2078, 2079, 2080 |
| Cambini Quintet 3 | 2081, 2082, 2083 |

Select every catalogue row with composer `Cambini` and ensemble `Wind Quintet`. Retain all nine from the first source sample through the end. There are no excerpt choices, substitutes or within-work training examples. The [pinned inventory](chamber-live-sources.json) records the metadata digest, mirror revision, file sizes and digests. The recording credit is Soni Ventorum Wind Quintet and the paired MIDI transcriber credit is Oliver Seely. [MusicNet authors’ release](https://zenodo.org/records/5120004) · [Performer archive](https://soniventorum.com/soniventorum_archives.html) · [Transcriber’s catalogue](https://www2.csudh.edu/oliver/clarmusi/clarmusi.htm)

The earlier MusicNet accompanied-violin, solo-violin and solo-piano panels select different repertoire. The quartet, URMP, Beethoven and denominator studies do not include these selected works. The local ranker development used the [exposed URMP recordings](../docs/research/metre-rank.md). All nine Cambini entries fall in MusicNet’s historical train partition, which serves here as a mirror path. The Dettato grouper names MusicNet in its training and gives no per-recording exclusion list for this panel. The use of grouped evidence is therefore an exposure-qualified secondary experiment. [Source and exposure audit](../docs/research/chamber-live.md) · [Dettato grouper training card](https://huggingface.co/kobimusic/dettato-grouper#training-data)

## Information boundary

- Freeze original clock, ranked clock and ranker weights, detector/repairer and beat models, acoustic reader, part assignment settings, note quantizer, concert XML export, scorer and all source digests before obtaining any target recording. Lock the exact working source, including the comparison to revision `fd5ffe4`. No threshold, ranking or correction changes enter the first comparison after acquisition.
- Obtain the complete pinned mixture WAVs only after the study owner releases audio. Pass each transcriber one anonymous waveform at a time. No work titles, audio archive IDs, performance credits, score metadata, duration hints, annotations, stems, alternative recordings or alignment answers accompany the waveform. The model may measure the waveform's own length and acoustic properties.
- In **ungrouped**, use detector/repairer attacks before instrument grouping, plus beat and waveform features. No roster or instrument classifier enters this mode. Export in one anonymous concert-pitch part. A fixed dummy chair can satisfy the score schema.
- In **withheld**, keep the roster hidden from the chosen grouped reader. In **supplied**, provide only the unordered instrument multiset `[0, 1, 2, 3, 4]` in the repository section catalogue. Within each mode, seal one common attack ledger per movement and use it for both clocks. Use the same quantizer, duration rules, note placement and exporter for both. Acoustic assignment and any note filtering take place before the clock comparison.
- Predeclare eighteen results per mode and count failed predictions with zero correct and zero predicted notes. Keep the 54 first attempts and all attack and export hashes. The study owner retains the prediction seal independently. Release the CSVs, MIDI archive and any scores only after all arms are signed and the study owner releases grading. Leave reference files, recordings, caches and raw predictions outside the public repository.

## Score rule

The primary endpoint is **ungrouped elapsed pitch-span F1**. Match one-to-one on concert MIDI pitch, absolute quarter-note onset from score tick zero, and the source MIDI gate length, joining sound-continuing ties in the prediction. Read the exported MusicXML. Preserve repeated attacks and same-pitch doublings as separate rows. Remove unpitched and unmeasured grace XML events from pitched scoring and report them. A raw MusicNet row is a separate attack.

The MusicNet `start_beat` field is an absolute quarter coordinate. The historically named `end_beat` field gives a MIDI length in the published schema used by earlier project grades. Canonicalize a nonnegative decimal coordinate only if it lies within 0.005 quarter of a point on the fixed 24-tick-per-quarter output grid. A duration must canonicalize to a positive length. Compare the resulting rational values exactly. Every CSV attack remains in the symbolic denominator, including unrepresentable or missing coordinates and durations. Report exact elapsed onset and the separate nominal `note_value` span diagnostic. Compare the source MIDI independently with both the length and endpoint interpretations of `end_beat`. Any disagreement changes the confidence in the source, with the original grading rule and first prediction preserved. [Earlier schema audit](../docs/research/metre.md#external-clock-transfer-on-musicnet)

The section-aware pitch and span scores in withheld and supplied modes are secondary. Compare conducted clock position at valid aligned reference attacks within ⅛ and ½ quarter. Compare acoustic attacks using pitch and, in grouped modes, section, within 50 and 100 ms of the aligned sample onset at 44,100 Hz. Invalid or out-of-range audio timestamps reduce only the acoustic coverage. Neither performance nor symbolic grading estimates a shift, tempo scale, octave or part permutation.

A CSV supplies no printed bars. The separate MIDI supports a **nominal MIDI bar** diagnostic only if it has consistent initial meter and complete independent pitch, section and quarter-onset reconciliation against the CSV. Later MIDI meter events can corroborate an internal phase. MIDI markers alone cannot certify original numbering, pickup, printed repeats or conventional durations. A **native absolute bar** score additionally needs independently reviewed printable notation in performance order, an explicit part map, and complete pitch, section and elapsed-onset reconciliation. Report every unavailable or unresolved movement. This reference decision uses only score sources and labels, after prediction seal. It may never select clock predictions, alter the primary grading rule or mix conditional coverage into the primary score.

Report all nine recordings, pooled counts, per-work means and work-balanced means. Average movements within each work, then weight works equally. Report the ranked-minus-original change and a paired 95% work bootstrap with 20,000 draws and seed 6251. The three-work interval is descriptive, with limited support for generalization. Keep failure reasons and the coverage denominator for every optional metric.

## Pre-acquisition clarifications

The primary remains **source-MIDI gate agreement**, including elapsed
onset. Software often shortens or lengthens a MIDI gate for playback.
Alongside the primary always report exact elapsed pitch-onset F1 and F1
against the named note value, including gate to named-duration medians and
support per movement. Flag a median outside 0.85–1.15 or no known names.
A flag precludes interpreting that movement’s gate score as written
duration accuracy. It never changes selection or grading. Even an unflagged
gate need not be an engraved duration. A matching source MIDI checks the
CSV encoding and cannot establish the performer's intended releases.

Keep duplicate same-pitch, same-coordinate references, including those
on different instruments, and report their surplus above one per pitch
and coordinate. The single anonymous staff and repaired proposals can
lose these doublings. Report proposed, written and unplaced counts by
arm. Malformed CSV attacks remain in the symbolic denominator as misses.
A movement with no valid acoustic timestamps contributes no movement
score for the corresponding acoustic or clock metric. Compute work
means over **movement F1s** with reference support, then average the
supported works equally. Clock fractions are accuracies. Pooled counts
retain all predictions.

The pitch-only reader calls the vendor's tuning estimator and resampler
from its grouping package. This is signal processing. No grouping network
weights are present in that process. The two secondary modes each use the
grouping features. The anonymous mode also infers the set of players.
Read their difference as a comparison of complete strategies.

A read-only check verifies the installed environment, exact lists of code
and model inputs and each recording before inference starts. After an
interruption, preserve any completed reading. Finish incomplete arms as
failures without rerunning the listener. Keep this recovery visible in the
prediction seal.
