# A visiting orchestra

**A Lantern in the Reeds** is an original 72-second nocturne for
wordless alto and chamber orchestra. The same 774 attacks can be
played with two small sets of controls inferred from historical
recordings, or with neutral settings. The player can also swap
ensembles and studios independently.

On reserved *Urlicht* passages, the matched profiles reduced mean
spectral error from 9.509 to 9.085 dB. On the *Andante*, a different
movement from the same two concerts, error fell from 7.569 to 6.757 dB.
Much of the benefit was shared. Swapping the player controls while
keeping the recording chain gave slightly **lower** errors on average.
The experiment supports a reusable adjustment to the rendering.
It provides weak evidence for identifying the playing style of an
individual orchestra.

## Listen to the new piece

Open `outputs/visiting/lantern/listen.html` offline in a browser with
FLAC and Web Audio support. The page carries newly synthesized audio
for all nine combinations of ensemble and studio. No concert audio
is embedded. Space plays or pauses. Press A, N or D to switch to
Amsterdam, neutral or DuPage. Choosing a studio unlocks the two
selectors. Click the link button to pair them again.

| Passage | Listen for |
| --- | --- |
| Bar 1 | The horn and clarinet pass a falling figure over harp and low strings. |
| Bar 3 | The wordless alto enters in G minor. Select Voice and hold the studio fixed to compare pitch movement. |
| Bar 9 | The three-beat measure yields to a two-beat 6/8. Select Orchestra for the fast answer in reeds and strings. |
| Bar 21 | A high vocal answer over a brass and string crest, followed by a quiet return. The opening figure changes to G major in bar 29. |

Try the mono switch to hear tone and balance without the large difference
in stereo width. The full stereo mixes are matched in average power
across the nine combinations. Mono has a separate full-mix correction.
Soloing or muting the alto preserves its contribution to that mix.
The control table discloses the parameters in use. No listener preference
test has been run.

Each of the three folders `amsterdam`, `neutral` and `dupage` contains
`ensemble.wav`, `solo.wav`, `orchestra.wav`, `profile.json` and `level.json`.
The WAVs have 1,738,734 stereo frames at 24 kHz with 24-bit precision.
All three full mixes have RMS 0.067929. Their peaks are 0.713, 0.564
and 0.679 respectively. The two stems sum back to every mix within
6 × 10⁻⁷ after quantization. The page uses sixteen-bit lossless FLAC
copies of the generated stems.

The [composition](../../scripts/visiting_piece.py) uses a common
expressive clock and a chamber-orchestra roster. It includes a
separate plucked cello part and a harp over two staves. The 18 parts,
32 bars, 192 tempo marks and 774 attacks passed the MIDI and MusicXML
readback checks. The score folder includes `score.mid` and
`concert.musicxml`. For exact sound, retain `score.json` and
`session.json`. The latter carries the new piece’s vowel and breath
instructions, three roll rates, seed, duration and instrument digests.
It has no information from the old scores.

### Replay without any historical audio

With the existing [instrument](library.md), [percussion and harp](colours.md)
and [wordless voice](cantabile.md) runtime code and fitted banks, run
the following from the repository root. The playback inputs are the
new score and session, the selected small profile and level record,
and the three NPZ files listed in `session.json`.

```bash
piece=outputs/visiting/lantern
python -m scripts.visiting_listen --replay "$piece" --take amsterdam \
  --out runs/visiting/replay-amsterdam
cmp "$piece/amsterdam/ensemble.wav" runs/visiting/replay-amsterdam/ensemble.wav
```

Substitute `neutral` or `dupage` for the other two performances.
The [replayer](../../scripts/visiting_listen.py) checks the three
expected waveform digests. In a separate 4.3 MiB folder with runtime
source and the files above, all nine WAVs reproduced **byte for byte**.
The folder contained no recorded performances, old note ledgers,
profile-fitting code or held forecasts. Each CPU replay took 22–25 s.
Desktop and phone Chromium checks covered play, seek, profile changes,
mono, isolation and restoring the linked settings.

To play another score through the same controls, supply the project’s
`Score` object with timed acoustic attacks. The default solo is a
generic alto on a rounded vowel. An optional [Cantabile line](cantabile.md)
can specify vowels and dynamics in place of its vocal part. The
returned stereo float32 array is unmastered. Check headroom before
export.

```python
from pathlib import Path
from experiments.visiting import Profile, render
from symphony.score import Score

folder = Path("outputs/visiting/lantern")
settings = Profile.load(folder / "dupage" / "profile.json")
score = Score.load(folder / "score.json")
audio = render(score, settings, preset="chamber_orchestra")
```

The example above omits the composition-specific vowels, rolls,
plucked cello instruction and mastering gain. Use the replay command
for the exact published take.

### Printed parts for the new piece

The [publisher](../../symphony/engraving/publish.py) issued a four-page
A3 conductor score and 18 single-staff A4 parts. No LilyPond warning
was emitted. The concert and transposed MusicXML, individual MusicXML
parts and score MIDI were checked against the same 774 notes. The
wordless alto is labeled Voice I. Cello II plays pizzicato throughout.
Harp I and Harp bass I belong to the same player. The score contains
17 suggested dynamics and 16 hairpins. The vowels and three timpani
roll rates are playback instructions stored separately in the session.

```python
from pathlib import Path

from experiments.provenance import file_sha256
from symphony.engraving import audit_publication, publish
from symphony.expression import infer_expression
from symphony.score import Score

root = Path("outputs/visiting/lantern")
out = root.with_name("lantern-edition")
score = Score.load(root / "score.json")
publish(
    score,
    out,
    title="A Lantern in the Reeds",
    subtitle="Nocturne for wordless alto and chamber orchestra",
    composer="Inverse Orchestra",
    workers=6,
    rehearsal_interval=8,
    part_musicxml=True,
    expression=infer_expression(score),
)
receipt = file_sha256(out / "audit.json")
audit_publication(score, out, expected_audit_sha256=receipt)
```

The initial publication audit SHA-256 is
`f9e38699d58cbac7acf5c6ad96d298f7829ef2f5bd3f250433447b6be9820cf6`.
The original PDFs remain local. Fresh PDF metadata can change this
digest on another run.

## Decisions before the held passages

The [protocol](../../benchmarks/visiting.md) at
`e0b21fcc0b4eec02eb19a75aa69ecac58d6c0f7e` fixes the four sources,
calibration intervals, guarded development and reserved intervals,
and the primary outcome. All four earlier acoustic transcriptions had
access to their **whole input recordings**. Only this study’s new
profile fitting is separated from the reserved pressure measurements.
The test concerns sound rendering with a fixed, imperfect performance
ledger. It cannot establish independent transcription accuracy.

The [fitter](../../scripts/visiting_fit.py) used 120 s of Amsterdam
and 144 s of DuPage at the start of *Urlicht*. Development used only
the two specified middle regions. The formal development comparison
uses their five complete 12 s blocks. Pilot work also compared complete
development spans. There are two ensembles and recording chains, with
no separation of the real venue, microphones, performers or source
formats. A fitted decay time is a choice within a synthetic hall model.

### Portable settings

Each JSON profile is under 1 kB and contains only 22 numeric controls.
The schema rejects extra data. No stored notes, waveforms, impulse
responses, time curves, phase observations or spectral residuals
participate in playing another score.

1. Estimate a circular tuning offset from spectral peaks. Use coarse
   pitch-modulation estimates from sustained, tentatively sung
   intervals. Keep a single bounded rate and depth multiplier for
   the generic [Cantabile alto](cantabile.md). The fit has no words,
   singer identity, vowel sequence or performer-specific voice model.
2. Synthesize the recovered instrumental attacks with
   [Colours](colours.md), a fixed player seed and the performance
   engine. Use the same rounded vowel for all recovered solo notes.
   Group direct stereo output into upper strings, lower strings,
   woodwinds, brass, solo and other instruments. The calibration and
   measurement renders use the solo preset, one player per estimated
   desk. Each measured passage has four seconds of synthetic preroll.
3. Fit relative gain and a 1240 Hz shelf for each group, plus four
   broad recording filters at 185, 480, 1760 and 3980 Hz. The robust
   surrogate combines group powers, with 200 ms analysis frames
   averaged in fours. It penalizes squared control magnitudes. Limit
   relative gains to ±5 dB and shelf contrasts to ±4 dB. The unused
   sixth group retains neutral settings.
4. Choose one synthetic room from five paired settings of midband
   decay in seconds and late amplitude. The pairs are (0.95, 0.20),
   (1.35, 0.46), (1.75, 0.36), (2.15, 0.62) and (2.80, 0.90).
   Rank actual waveform errors on the opening, adding the primary
   loss to 0.25 times the color error, 0.20 times the dynamics error
   and 0.18 times the texture error. Refit the balance in that hall
   with 0.6 times the initial regularization. Fit the stereo side
   gain separately, preserving the mid channel. Use the full
   waveforms, including phase interference, in evaluation.
5. The same fitter with neutral players and fixed section gains
   and tilts produces the independent studio-only control. Refit
   section and recording settings on alternating 12 s opening
   intervals as a stability check, retaining the chosen gestures and
   room. No split-specific controls are applied at playback.

The [primary system](../../experiments/visiting/variants.py) is
`full`. Compare it with neutral, shared and opposite profiles. Shared
means the arithmetic mean of corresponding controls. Apply the recorder
alone, the studio alone, a separately fitted studio and the ensemble
alone. Cross the studio of one with the players of the other in both
directions. Separately omit the hall, revert to the neutral hall,
disable recording equalization, reset section balance and tilt, and
reset the aggregate performance gestures. All fifteen conditions use
the same absolute note timings. The variants are fixed even if the
primary system loses.

### Diagnostics

Alongside the primary mono quarter-octave dB error, report the
150–4800 Hz color error after normalizing each frame’s in-band energy.
Measure dynamics by the mean absolute deviation between independently
normalized 75–9600 Hz energy contours in dB. Texture measures the
absolute difference in their standard deviations after removing a
seven-frame moving average. Stereo error compares side-to-mid ratios
in dB. Tuning compares circular pitch offsets in cents. These are
diagnostics, with no phase alignment or listener preference implied.

For additional context, estimate median modulation rate and depth in
each *Urlicht* mix from accepted, fully contained vocal proposals.
Counts can differ sharply when other instruments obscure the candidate.
These values describe motion detected in the mixture. Keep the counts
and do not score them as isolated-vocal ground truth.

### Development and hashes

The paired development mean was 11.206 dB for neutral settings, 10.456
for shared settings, 11.253 for the opposite profile, 10.471 for a
separate studio-only fit and 10.113 for the full system. Amsterdam
favored the shared profile over the specific one, 9.460 versus 9.683.
DuPage favored the specific one, 10.543 versus 11.452. Trial gain
expansion worsened development loss on both recordings. A further
per-section dynamics experiment brought little benefit, so neither
is in the final model. Repeating the fit with the stability diagnostics
reproduced the four portable settings files exactly.

| Artifact | SHA-256 |
| --- | --- |
| Fit seal | `07b632a9daac1c59e62546b83b6660eeb6202ec5821ef43711b83bcc7876b7fa` |
| Amsterdam profile | `bd80b953d5ca2683c1f406f5818ae600bf527d9cc66f785161e9ec3bab446807` |
| DuPage profile | `ec6f7d02749da3a6f9838e4acec0a3e53d9a6789295a5364bdfae3d8d9120eec` |
| Amsterdam studio-only fit | `abfb383c6c6553489fe7343622f889dc5bbf7cf03fdbf265941c13f6460bc557` |
| DuPage studio-only fit | `e6aba172e2e9309819ddab21941053ebec21e773fd3dd7f64fd3eb5c87ae05b5` |
| Development waveform seal | `d97d14f6b044c20e52ded19657692043670e22ecb4d21a2083c9e7a7c71ae391` |
| Development grade | `e33ae7dcaf8933a27406ddbdb34d578e56727d54021e3b0e0b15053f51f4b824` |

## Forecast release

Before measuring any reserved interval, commit
`d7c3da6791f77334b96904a38ba03e60ffa2e269` fixed the fit, code and
decisions. The [forecast process](../../scripts/visiting_predict.py)
then synthesized all 15 conditions for each of the 25 reserved blocks.
The audit checked every stereo array for its 288,000-sample length,
finite and non-silent output and its little-endian float32 SHA-256.
All 375 waveforms passed. Retain the complete first forecasts and
grade every condition.

| Local record | SHA-256 |
| --- | --- |
| `outputs/visiting/first/freeze.json` | `c7d7dcf424f5c9b02e44f4eda1bdf773cab30ec01899096dcc708d0e383a15c1` |
| `outputs/visiting/first/waves.json` | `8c80de5c744598e7a1f5ce83da1851f6c6b1b676d7e9edea826f3d75276d4f96` |
| `outputs/visiting/first/seal.json` | `1dff34c39db72cda9f67a47d74537f180bb597c1d91f1219929ab14172d01cb8` |

## Reserved passages

Commit `1a0b7b6399a69f33b459ef0bbe6c2aa770c9b48b` published the
forecast receipt before the [grader](../../scripts/visiting_grade.py)
measured the reserved sound. There are 13 *Urlicht* blocks from
later in the two recordings and 12 *Andante* blocks from the same
concerts. Neither *Andante* entered this profile fit.

All primary scores are mean absolute dB error. Lower is better. Each
12 s block contributes 149 successive 160 ms Hann windows with an
80 ms hop. Sum mono power in 28 quarter-octave bands from 75 to
9600 Hz. Normalize each matrix to its own mean in-band power, with
a −60 dB floor. Average first across cells, then blocks per concert,
then the two concerts equally. There is no alignment search. The
stereo side gain and a uniform level change do not alter this criterion.

The wins columns count blocks where the primary system has lower
error than that row. This is a paired description on two recordings.
The blocks are not independent samples of orchestras. Amsterdam and
DuPage appear as A and D below.

| Condition | Urlicht A | D | Mean | Wins / 13 | Andante A | D | Mean | Wins / 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full** | 9.357 | 8.813 | **9.085** | — | 7.318 | 6.195 | **6.757** | — |
| Neutral | 9.590 | 9.428 | 9.509 | 11 | 8.202 | 6.936 | 7.569 | 11 |
| Shared | 8.982 | 9.300 | 9.141 | 7 | 7.231 | 6.359 | 6.795 | 6 |
| Opposite session | 9.243 | 10.095 | 9.669 | 11 | 7.779 | 7.212 | 7.495 | 9 |
| Recorder alone | 9.414 | 9.406 | 9.410 | 11 | 7.662 | 6.946 | 7.304 | 12 |
| Studio alone | 9.264 | 9.082 | 9.173 | 9 | 7.505 | 6.562 | 7.033 | 10 |
| Refit studio alone | 9.239 | 9.133 | 9.186 | 8 | 7.506 | 6.548 | 7.027 | 9 |
| Players alone | 9.525 | 9.497 | 9.511 | 11 | 8.194 | 7.231 | 7.713 | 11 |
| Other players, own studio | 9.200 | 8.916 | 9.058 | 5 | 7.120 | 6.272 | 6.696 | 7 |
| Own players, other studio | 9.095 | 9.665 | 9.380 | 9 | 7.478 | 6.573 | 7.026 | 8 |
| No hall | 9.808 | 9.672 | 9.740 | 12 | 8.554 | 8.097 | 8.325 | 12 |
| Neutral hall | 9.485 | 9.172 | 9.329 | 11 | 7.480 | 6.563 | 7.022 | 12 |
| No recorder EQ | 9.528 | 9.203 | 9.366 | 10 | 7.971 | 6.812 | 7.392 | 9 |
| No balance or tilt | 9.354 | 9.202 | 9.278 | 11 | 7.491 | 6.479 | 6.985 | 10 |
| No fitted gestures | 9.262 | 8.778 | 9.020 | 3 | 7.312 | 6.241 | 6.777 | 8 |

**What transferred.** Compared with neutral, the full system gained
0.424 dB on *Urlicht* and 0.812 dB on the *Andante*. Removing the
synthetic hall hurt most clearly. Even replacing it with the original
neutral hall increased error in 11/13 and 12/12 blocks. A room can
fill gaps left by missing or shortened notes. This result cannot
distinguish that explanation from a better match to the studio.
The fitted decay and late gain move together. DuPage selected the
longest and strongest candidate. Amsterdam’s two best hall candidates
differed in calibration loss by only 0.011.

**What did not transfer reliably.** The full system beat the shared
profile on every DuPage *Urlicht* block and lost on **every** Amsterdam
one. On the *Andante* each session split three wins and three losses.
The full system beat the opposite profile on average but lost to the
opposite players in the matched studio. The single best *Urlicht*
mean came from resetting tuning and vibrato. The best *Andante* mean
came from swapping players. That movement has no solo line, so a
gesture change there affects tuning alone. The fixed primary result
stands. A claim of recovering the original musicians is unwarranted.

### Fitted values and stability

The numbers below describe a synthetic performance and a playback
chain. They are relative to the starting instrument models. A bright
shelf can compensate for dull synthetic harmonics, recording noise
or an omitted instrument. It is not a measurement of a microphone’s
frequency response.

| Parameter | Amsterdam | DuPage |
| --- | ---: | ---: |
| Pitch offset in cents | +2 | +9 |
| Vocal vibrato rate / depth multipliers | 1.18 / 0.80 | 0.96 / 0.49 |
| Upper string gain / tilt, dB | −3.80 / +2.29 | −5.00 / −0.57 |
| Lower string gain / tilt, dB | +0.73 / +0.81 | +3.99 / +1.76 |
| Woodwind gain / tilt, dB | +0.28 / +1.03 | +1.99 / −0.12 |
| Brass gain / tilt, dB | +3.25 / +1.54 | +0.22 / −3.55 |
| Solo gain / tilt, dB | −0.46 / +2.84 | +0.09 / +4.00 |
| Synthetic decay in seconds / late gain | 2.15 / 0.62 | 2.80 / 0.90 |
| Bass / body EQ, dB | −2.21 / −7.00 | −1.45 / −0.07 |
| Presence / air EQ, dB | −0.10 / +9.00 | +2.14 / +6.07 |
| Stereo side gain | 0.0743 | 0.8923 |

The opening estimates include several boundary values. When the
opening was divided into alternate blocks, Amsterdam’s bass and
body corrections were −0.81 / −7.00 and −2.93 / −6.98 dB. Upper
string gains were −3.76 and −4.03 dB, but the solo gain changed
from +2.59 to −2.54 dB. DuPage lower strings changed from +4.04
to +2.84 dB and the brass from −2.18 to +1.35 dB. This checks only
the balance and recording filters conditional on the fitted hall
and gestures. The orchestrations and recoverable parts changed too.

### Other properties of the pressure signal

Each cell gives the neutral error followed by the primary error.
The diagnostics use the same blocks and averaging rules as the
primary measure.

| Measurement | Urlicht | Andante |
| --- | ---: | ---: |
| Middle-band color, dB | 8.859 → 8.263 | 6.340 → 6.075 |
| Relative dynamics, dB | 4.088 → 4.011 | 2.956 → 2.982 |
| Stereo side-to-mid ratio, dB | 12.053 → 1.056 | 14.129 → 3.558 |
| Circular tuning, cents | 8.409 → 6.830 | 8.817 → 6.649 |
| Short-term level texture, dB | 0.799 → 0.874 | 0.485 → 0.585 |

The clearest spatial difference is the near-mono Amsterdam recording.
The envelope texture worsened on both panels. The relation between
width and the rest of the profile is easiest to hear by switching
to mono while keeping the studio fixed.

For proposed vocal notes in the openings, 32 Amsterdam intervals and
15 DuPage intervals gave usable periodic motion estimates. Their
median rates and depths were 7.05 Hz / 48.5 cents and 5.20 Hz / 19.3
cents. These estimates selected bounded controls on the pooled vocal
model. In the reserved blocks the Amsterdam source gave 7.20 Hz /
49.5 cents from 31 detections and the full synthetic mix 6.10 Hz /
15.1 cents from 34. DuPage gave 5.70 Hz / 17.6 cents from eight
detections and the synthesis 5.10 Hz / 16.2 cents from 15. The
selection and depth disagreement, especially in Amsterdam, limit the
interpretation of this diagnostic.

## Reproduce the study

Use the repository CPU environment, the three local instrument
banks and the four local recordings and ledgers in the
[protocol](../../benchmarks/visiting.md). Keep the first forecasts
and scores intact. The following assumes new output folders.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m scripts.visiting_fit
fit=$(sha256sum runs/visiting/profiles/seal.json | cut -d ' ' -f1)
python -m scripts.visiting_predict "$fit" --development --out runs/visiting/dev
dev=$(sha256sum runs/visiting/dev/seal.json | cut -d ' ' -f1)
python -m scripts.visiting_grade "$dev" --development --run runs/visiting/dev --out runs/visiting/dev.json
python -m scripts.visiting_predict "$fit"
forecast=$(sha256sum outputs/visiting/first/seal.json | cut -d ' ' -f1)
echo "$forecast"
```

Check and retain the independent forecast seal before measuring
the reserved recordings. The grade JSON includes the error of each
waveform on each criterion, block counts and pulse estimates.

```bash
python -m scripts.visiting_grade "$forecast"
python -m scripts.visiting_listen
python -m pytest -q tests/test_visiting*.py
```

The two-worker fit took 35.90 s, the five-worker forecast 53.62 s and
the grading pass 15.37 s. Recomputing all 375 primary errors with a
separate double-precision FFT and band summation gave a maximum
absolute discrepancy below 0.000001 dB. Producing the new music,
stems and offline comparison took 30.95 s on three CPU workers.

| Artifact | SHA-256 |
| --- | --- |
| `outputs/visiting/grade.json` | `6dcf8b46bba6227063fb9c9cad6848f0c53b3494ca86b938e98010438f10f5b9` |
| `lantern/receipt.json` | `cccfbdb55a636b7acd6420d7c2b1f39a1dc03441d96da8b5c6bd1691ca04bd05` |
| `lantern/listen.html` | `774d6a3af9fc1c7d3cb3a2ffbc07fbca5d144190918c21edaf3136e0a7a7fa61` |
| `lantern/amsterdam/ensemble.wav` | `b6dba75a6c8e3c66c00946ef2bba0e7e61a10afe72624273297fb185145262c5` |
| `lantern/neutral/ensemble.wav` | `2c69f01fded312d256245aed5ef877d9da7fc2f9787ce5a655e3eba4c774b7dc` |
| `lantern/dupage/ensemble.wav` | `aea3149cafb5e960c41efe1e54c4a02e57bf841dea4efeae99719e7576bfbfa0` |

## Recording credits and use

Amsterdam, Holland Festival 1951. Kathleen Ferrier, contralto,
Concertgebouw Orchestra, Otto Klemperer. Digital source from
[Liber Liber](https://liberliber.it/autori/autori-m/gustav-mahler/sinfonia-n-2-in-do-minore-auferstehungssinfonie/),
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

[DuPage Symphony Orchestra with soloists and chorus](https://archive.org/details/dupageso-2004-05-22),
Barbara Schubert conducting, 22 May 2004 at Edman Memorial Chapel,
Wheaton. Recorded by Eric Pancer. The archive does not name the soloists.

The source recordings are used for bounded acoustic analysis and
comparison. Keep the recordings, fitted parameters, new performances
and all other local artifacts outside Git for noncommercial research.
No real performer is presented as having played the new work.
