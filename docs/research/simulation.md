# Can an orchestra teach a transcriber how it sounds?

> Historical run · [Study index](README.md) · Files under `outputs/`, `weights/` and `runs/` are local artifacts.

**Exploratory study · 12 December 2026 · Mahler II**

The most promising use of a synthetic orchestra in this pilot was to **teach the model what changes when a real player enters**. Replacing some library sounds with snippets of other recorded orchestras helped a simple pitch-based instrument classifier on all eight test passages. The improvement in the full system was too small to recommend a change to the score. Fitting a harmonic equalizer to each section of the target recording did not give a consistent advantage.

**My next bet is to learn to choose among alternative scores.** With the existing pitches, times and rhythms frozen, even perfect instrument labels could lift strict written F1 only from 11.30% to 15.03%. With the instruments frozen, choosing one of 54 interpretations of the pulse using the answer key reached 24.02%. These are diagnostic experiments. A real selector still needs to learn the choice. The original PDF and decoder weights remain unchanged.

## Where the score comes from

The classifier operates on candidate notes. The project uses two intermediate representations after classification. A trace of the opening G4 (`outputs/research/trace.json`) follows one actual decision.

1. The acoustic front end proposes MIDI pitch 67 from 3.520 to 14.805 seconds. After contextual scoring, violin has the highest section score at 0.558, followed by clarinet at 0.271. These multi-label scores need not sum to one.
2. The [event decoder](../../orchestra/evidence.py) emits one performance event with real-valued start and end times, pitch, part, confidence, section affinity and a roll flag. The other possible labels are absent from this event. Their underlying evidence remains in the acoustic cache.
3. The [notation stage](../../orchestra/notation.py) puts the event on a violin staff at ticks 0–168, with 12 ticks per quarter. Its pulse grid maps this to 3.56–14.82 seconds. The score holds the notes, chord spans, voices, key, dynamics and meter grid. The writer emits three whole notes tied to a half note across four bars. MIDI is a parallel export.

This hard choice of a part precedes rhythmic interpretation. A promising change would carry several competing part and timing assignments into the score search. Then register, phrase continuity and the evidence for a shared attack could change earlier decisions. The experiments below isolate which information that search would need.

## 1. What we measured

The original task is a readable, correct orchestral score from one recording. The target recording supplies only audio. Titles, score data, reference MIDI, ground-truth instrument lists and isolated stems are excluded from target inference. The instrument vocabulary and playable ranges are fixed. The previous [project notes](mahler.md) describe the pipeline.

- **Training and evaluation.** The [Beethoven Symphony Excerpt Dataset](https://zenodo.org/records/20344500) has four real performances per passage. All performances of one passage stay together. The original real-label classifier and new fusion heads learn on passages 01–10, with 11–12 for development and 13–20 for testing. The 32 test recordings cover eight passages from symphonies 6–9. The test results were already visible from the first study. The follow-ups here are exploratory, including any apparent wins.
- **External check.** I summed the denoised mono stems at their supplied gains for each of the four [PHENICX-Anechoic excerpts](https://www.upf.edu/web/mtg/phenicx-anechoic), padding short tails and normalizing the final mix. Each inference pass receives a single mix. The dataset uses score-informed denoising, and Dettato reports benchmarking on PHENICX. These are useful transfer checks with different acoustics, not a fully independent live-concert benchmark. The later player-sample experiment uses two PHENICX works as training material and is evaluated only on Beethoven from BSED.
- **Instrument top-1 accuracy.** Among the acoustic proposals that could be matched to reference notes at exactly the same MIDI pitch within 100 ms, how often was the first-choice section correct? Each reference votes for one nearby proposal, preferring strong attacks. A unison accepts any of its matched sections. This uses 7,615 BSED and 8,425 PHENICX proposals. Missed pitches and invented attacks are outside this metric. The baseline uses the original scores restricted to the same 12 labels.
- **End-to-end tests.** Section F1 requires pitch, onset within 100 ms and section, with one-to-one matching of predicted and reference attacks. Written F1 also requires the meter, position in the measure and length in fractions of a measure after quantization. It omits pitch spelling, player within a section, articulation and layout. The [scorer](../../orchestra/grade.py) and full counts (`outputs/research/test-counts.json`) make these rules auditable.
- **Uncertainty.** Comparisons resample entire score passages 10,000 times, preserving all performances of each sampled passage. Intervals below are 2.5th and 97.5th percentiles. With eight passages, four externally, they describe observed heterogeneity. They cannot establish generalization to arbitrary works. They do not account for the many exploratory comparisons or uncertainty about the reference alignments.

## 2. The synthetic orchestra experiment

The [simulation code](../../experiments/simulator.py) trained a 76,140-parameter pitch-conditioned classifier on a single local RTX 3090. The classes are flute, oboe, clarinet, bassoon, horn, trumpet, trombone, timpani, violin, viola, cello and double bass. Choir, organ and harp are outside this experiment. Each training run used 550 batches of 192 examples, about 105,600 windows or 15 hours of on-the-fly mixtures. An individual base fit took roughly 3–4 seconds after initialization. This timing excludes the existing acoustic model, rendering, loading audio and evaluation.

For each pair I held pitch, onset jitter, duration, nominal velocity, tuning, and interferers constant and changed the foreground instrument. Both labels had to be playable at that pitch. Four other notes with random offsets and gains formed the synthetic interference. The background-to-foreground level varied over an 18 dB range. The input describes six successive windows around the attack, using the relative strengths of 16 harmonics, their neighboring frequencies, changes from the pre-attack frame and a pitch embedding. Only the foreground label is supervised. An example can contain several instruments without teaching the classifier to recover every one of them.

The [bank](../../experiments/bank.py) rendered three velocities from TimGM6mb and FluidR3 GM. There were 3,018 usable renders from 3,066 attempts. Missing FluidR3 keys fall back to TimGM. The single-bank comparisons below use the same random draw schedule. The first, less controlled TimGM run appears under `one` in the logs.

| Training condition | BSED top-1 | PHENICX top-1 |
|---|---:|---:|
| TimGM alone, matched draws | 16.69% | 22.15% |
| FluidR3, with missing-key fallback | 24.47% | 25.48% |
| Both libraries | 24.86% | 26.99% |
| Both plus broadband to pink noise | 25.02% | 30.29% |
| Also vary spectral tilt and simulated room decay | 25.57% | 26.47% |
| Then adapt on unrelated real orchestral backgrounds | 27.86% | 29.96% |
| Instead adapt on the target recording | 27.30% | 28.64% |
| Target backgrounds plus section-specific harmonic adjustment | 26.96% | 28.12% |
| Target backgrounds with the adjustments assigned to other sections | 26.34% | 27.56% |
| Pitch alone, using frequencies learned from the training scores | 56.55% | 51.49% |
| Existing classifier with real-label training and pretrained features | 71.16% | 69.76% |

BSED rows average three initializations. PHENICX uses one. The two-bank model ranged from 21.81% to 30.56% across BSED seeds. Adding noise yielded only +0.16 percentage points on average, with an interval of −1.34 to +1.82. The difference between two libraries and the stronger single library was +0.39 points, with an interval of −3.11 to +2.63. Counting libraries alone would have given a misleading explanation for the gain over TimGM.

**How the tuning worked.** Each [adaptation](../../experiments/probe.py) reset the room-randomized classifier and trained 18 more batches on isolated synthetic attacks over random half-second windows of real music. Target and unrelated controls had the same update budget. A [second adaptation](../../experiments/calibrate.py) used confident notes from the frozen front end as tentative section labels. It compared each attack's harmonic envelope with templates at its pitch, removed overall gain, shrank uncertain estimates toward zero, and applied a bounded gain to each of 16 harmonics before remixing. A rotated assignment of section corrections was the negative control. The tuned result beat the rotated control by 0.63 points on BSED, but lost 0.34 points to target backgrounds alone. A false anchor can absorb the room, an octave doubling or an accompanying instrument into the estimated timbre. The pilot did not isolate those mechanisms.

**Classifier integration.** I retrained six small real-label heads per condition with the same 64 extra input slots, zero-filled in the control. Adding the target-background probabilities moved section F1 from 49.12% to 49.36%. The paired interval for the change spanned −0.04 to +0.55 points. The existing model scored 49.61%. Early stereo covariance features and retrieval of similar attacks within 12 seconds also failed to beat it. On PHENICX the existing section F1 was 57.45% and the target-background version reached 56.28%. PHENICX here is mono, so it cannot assess stereo localization.

Detailed results are in matched controls and pitch priors (`outputs/research/prior.json`), harmonic tuning (`outputs/research/tuning.json`), development (`outputs/research/dev.json`), Beethoven test (`outputs/research/test.json`) and external scores (`outputs/research/external.json`).

## 3. Where the portfolio helped

I used PHENICX Mozart and Bruckner recordings to build a [small sampler of player attacks](../../experiments/players.py). For each source annotation the script chose the most harmonically concentrated stem of that instrument, applied short fades and transposed by at most four semitones. It replaced 1,056 TimGM entries, leaving FluidR3 and uncovered keys in place. Some samples contain other notes from the same section. Velocity indices select takes here and do not guarantee matching performed dynamics.

I measured the effect both with and without a register prior learned from the training passages. For the latter, each candidate label gets a weight proportional to its smoothed pitch frequency times the square root of the temperature-scaled classifier probability. This is a fixed scoring rule, not a calibrated Bayesian posterior.

| BSED metric | Two libraries | Hybrid with real attacks |
|---|---:|---:|
| Synthetic classifier alone | 24.86% | 24.92% |
| Same classifier plus pitch prior | 56.21% | **59.20%** |
| Section F1 when used to reweight the production decoder | 49.51% | 49.94% |
| Written F1 after that reweighting | 11.26% | 11.35% |

The +2.99 point effect with the simple prior appeared in all eight passages, interval +1.82 to +4.98. This is evidence for combining sampled attacks with a register model in this limited setup. The unassisted synthetic model did not improve reliably. The replacement also changed note tails and articulation, so the gain cannot be attributed to timbre alone.

For the stronger system, I [multiplied the original section scores](../../experiments/rerank.py) by a weak power of the auxiliary probabilities, conserving total section support and leaving impossible pitches at zero. Relative to the unchanged decoder, section F1 increased by 0.34 points, interval −0.07 to +0.87. Written matches rose from 1,163 to 1,165 of 12,260 reference events. That is insufficient evidence to replace the original decoder. See sampler results (`outputs/research/players.json`), full-system counts (`outputs/research/rerank.json`) and paired comparisons (`outputs/research/paired.json`).

## 4. Mahler II

I fitted the section corrections independently on each of the five [DuPage recordings](https://archive.org/details/dupageso-2004-05-22). The [blind pass](../../experiments/mahler.py) saved predictions before [the grader](../../experiments/mahler_eval.py) used the independent [MIDI realization](https://gustavmahler.com/midi.html). The grader aligns that realization to the original waveform and samples active **section and pitch pairs** five times per second. It restricts both sides to the 12 tested sections and combines desks. The previous 69.1% measure pooled pitches across instruments and used written events. This stricter diagnostic uses performance-time predictions and cannot assess engraved rhythm.

| Method | Pooled section and pitch frame F1 |
|---|---:|
| Original | 34.32% |
| Matched-size control | 34.26% |
| Unrelated background adaptation | 34.55% |
| Target background adaptation | 34.50% |
| Target background and fitted harmonic gains | 34.42% |
| Target background, stereo and nearby examples | 34.64% |

The tuned condition used the existing target-background fusion head and replaced its auxiliary input with the adjusted model's predictions. The realization is a different performance with imperfect alignment, unknown editorial choices and some missing instruments. These small differences do not establish an improvement on Mahler. The per-movement counts (`outputs/research/mahler.json`) show reversals between movements. No changes were made to the original study score.

## 5. What to try next, in order

**1. Learn rhythmic interpretation from competing explanations of the same performance.** The frozen-note diagnosis (`outputs/research/bounds.json`) gives 15.03% written F1 if arbitrary instrument relabeling is free. The meter experiment (`outputs/research/rhythm.json`) keeps predicted pitch, section, onset and release fixed. It changes only the mapping to meter, phase and length in bar units. The answer key can choose a candidate scoring 24.02% across the 32 recordings, from 54 options per recording. A small tree ensemble trained to choose the option from beat evidence, bass entrances, long notes and rhythmic regularity fell to 6.36%. The model saw only ten distinct training passages. Some hypotheses require notation absent from the current exporter. The diagnostic estimates leverage, not an achieved transcription score.

I would train on unrelated symbolic orchestral scores with generated rubato, asynchronous sections, omitted inner voices and plausible false attacks. Construct hard negative scores by shifting the barline, halving the pulse, changing the unit or displacing a tie **while preserving sounding time**. Use a listwise loss on the equivalence classes of viable notation. A model should be allowed to retain several answers when 3/8 and 3/4 are acoustically indistinguishable. Evaluate on new works and track top-five coverage, selection accuracy and strict written F1 separately. [Shibata, Nakamura and Yoshii](https://arxiv.org/abs/2008.12710) studied the value of long-range statistics for meter and barlines. [Wachter, Murgul and Heizmann](https://arxiv.org/abs/2604.22290) provide a comparison for learned quantization when beats are given.

**2. Train a detector of missing sections, especially unisons.** Produce otherwise identical phrases with violin alone, flute alone, both, and neither. Vary their independent intonation, player count, balance and articulation. Ask which additional section is audible and whether the evidence is sufficient to decide. Use held-out real stems as the counterfactual test, stratified by masking level. This attacks a failure the current top-1 task cannot detect. [Berendes and colleagues](https://www.audiolabs-erlangen.de/content/05_fau/professor/00_mueller/03_publications/2026_BerendesAMM_UnisonNotes_DAGA_ePrint.pdf) explain why asynchronous doublings complicate one-to-one scoring. [Lin and colleagues](https://arxiv.org/abs/2108.03456) connect timbre queries with separation, transcription and synthesis in simpler mixtures.

**3. Infer a distribution of instruments, with a way to reject a bad fit.** [Benetos and colleagues](https://perso.telecom-paristech.fr/grichard/Publications/2014-benetos-ismir.pdf) already studied adapting spectral dictionaries from conservative transcriptions. [Xia, Zhang and Kong](https://arxiv.org/abs/2610.11197) found value in broader timbral coverage in online rendering, and [Dettato](https://github.com/kobimusic/dettato) already uses SoundFont-derived timbres. A more discriminating experiment would learn a distribution over players, mics, articulations and room responses using a [BayesSim-style approach](https://arxiv.org/abs/1906.01728). Infer those variables from one phrase, then test on a disjoint phrase at a different pitch or dynamic. Require a gain against an unrelated recording and against shuffled section identities. Keep the generic model when neither test passes.

These proposals combine existing research and new experiments for this project. The literature search was targeted and does not establish a claim of novelty.

See [getting started](../getting-started.md) for reproduction and the [resource list](../resources.md) for source credits.
