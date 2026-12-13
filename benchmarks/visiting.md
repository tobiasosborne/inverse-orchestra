# An orchestra visiting another score

Can a few settings inferred from the opening of a concert improve the
sound of a recovered ensemble later in that concert? Do any improvements
survive a change of movement? Can the same controls play a new work
without the old recording, old notes or a stored acoustic fingerprint?

## Sources and scope

This is development on two **previously exposed** performances of
Mahler’s Second Symphony. The earlier transcription systems heard whole
recordings, including all future evaluation intervals. Their errors,
inferred notes, dynamics and clocks may reflect that exposure. Only the
new estimation of performance, room and recording controls has reserved
audio. This cannot establish transcription accuracy or recovery of an
individual hall, artist or original sound. Do not use any existing grade,
reference score or score alignment. Keep all media and fitted artifacts
local for noncommercial research.

- Amsterdam, Holland Festival 1951. Kathleen Ferrier, contralto,
  Concertgebouw Orchestra, Otto Klemperer. Digital source from
  [Liber Liber](https://liberliber.it/autori/autori-m/gustav-mahler/sinfonia-n-2-in-do-minore-auferstehungssinfonie/),
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- [DuPage Symphony Orchestra with soloists and chorus](https://archive.org/details/dupageso-2004-05-22),
  Barbara Schubert conducting, 22 May 2004 at Edman Memorial Chapel,
  Wheaton. Recorded by Eric Pancer. The archive does not name the soloists.

Use the existing local 24 kHz listening copies and combined acoustic
ledgers for movement IV, *Urlicht*. Use the recorded concert inputs
and corresponding acoustic ledgers for movement II, *Andante moderato*.
Before this protocol only headers, checksums and ledger dimensions
were inspected for these inputs by the profile study. Prior synthetic
session controls derived over a complete recording are excluded from
the new response estimation and the new performance.

| Recording and local path | SHA-256 |
| --- | --- |
| `outputs/aria/original/amsterdam.wav` | `f228856f3395cac844ebf337a1b12d1c1dee64e088a91968d97009f6c7fab429` |
| `outputs/aria/editions/amsterdam/combined/ledger.json` | `4a1a690696a3d2abbbb0cbe90bbfded009516c95385a1a2d94ed83599f8d8a15` |
| `outputs/aria/original/dupage.wav` | `5608597f35c691bbe47a433ab1c5e0703c2ccf018944d6df70e0ca28348d7983` |
| `outputs/aria/editions/dupage/combined/ledger.json` | `dfeae1fbb9a17361282de189807da40132d5b1c8edd4840da5da0541e0619463` |
| `runs/concert/andante/performance.wav` | `a3c8469470bfef3486a2f3c3b357ccec9b5a5fd887eb8c3e37700c3eff6b2200` |
| `outputs/concert/eighths/ledger.json` | `6ca4bf37a2b0327be3bffaa17ba0241a64f838bb068bdc09dd0c7377a4393303` |
| `data/mahler/2.mp3` | `16f9e387236d87991eef900f444cb7ae5e8d109ef4cc0a5d75c2caefd2558035` |
| `outputs/movement/andante-eighths/ledger.json` | `d6e6f7d699f2e93307e6ddd7824e9c8b75062e601c6a7f96ca109894c1df2d37` |

## Release order

Intervals are seconds, with an exclusive upper bound. Fit only on the
two openings. Use development intervals to select settings, controls
and algorithms. Leave temporal gaps between partitions.

| Urlicht | Fit | Development | Reserved |
| --- | --- | --- | --- |
| Amsterdam | 0–120 | 126–156 | 162–234 |
| DuPage | 0–144 | 150–186 | 198–282 |

Use consecutive 12 s evaluation blocks in the reserved intervals.
The additional transfer panel uses six 12 s blocks per Andante,
starting at 45, 132, 220, 308, 397 and 485 s on each recording. Do not
fit to either Andante. The recordings were exposed in earlier studies.

1. Publish these decisions before sampling the audio for this work.
2. Fit two compact profiles. Freeze code, settings and physical
   parameters before the new holdout. Use the existing note events
   and their absolute timing as the common input to each synthesis
   condition. No newly measured session-specific melody, audio,
   residual, captured impulse response, spectrogram or time curve
   may be used for playback.
3. Save all synthesized comparisons or their fixed response measures,
   hash the waveforms, and seal the first run before measuring any
   reserved recording block. Publish the seal and then grade.
4. Compose a new instrumental score with a wordless solo alto. Give
   the same events, expressive clock and seating plan to the neutral
   rendering and both learned profiles. Verify playback from compact
   settings, the new score and the existing synthetic instrument banks
   in isolation. Keep this audition separate from the quantitative
   recording comparison.

## Comparisons

The preselected primary system uses both the performance controls and
the studio controls learned from the corresponding opening. Compare
against neutral settings, a profile shared across the two recordings,
the opposite recording’s profile, studio controls alone, performance
controls alone and the correct studio with the opposite performance
controls. Include at least one separate room ablation. Disclose all
controls that fail to add evidence. Stereo width and raw gain can
identify a recording even when nothing musically useful transfers.

The primary measure is mean absolute error in dB over a time-by-
frequency table computed from the mono sum. Use Hann windows of 160 ms
with an 80 ms hop fully inside each 12 s block at 24 kHz. Sum power
in quarter-octave bands from 75 to 9600 Hz. Normalize each table by
its own mean total in-band power and floor levels at −60 dB. No
pitch forgiveness, timing search or alignment to the reserved audio.
Average all cells per block, all blocks per recording and then the two
recordings equally. Lower is better. Preserve errors and report each
recording, block wins and the Andante separately. Also report middle-
band timbre, dynamics and spatial diagnostics to expose gains due
to bandwidth, level or channel format. The tiny number of concerts
precludes general claims of stylistic identification.
