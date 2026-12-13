# Hearing one singer through the orchestra

A small pitch detector recovered an unseen alto in constructed mixtures at
**89.32% pitch F1**, averaged over four songs. It missed much of the solo
line in a concert recording of *Urlicht*. We kept the orchestral voice
assignments in the score and retained the new detector for investigation.

## Controlled mixtures

The [input protocol](../../benchmarks/singing.md) separates singers, songs
and instrumental passages. The [operating points](../../benchmarks/singing-decision.md)
were fixed on 134 development windows. We [sealed](../../benchmarks/singing-seal.json)
all 170 predictions in commit `f8d0d10` before using the test contours.
We measured the pitch every 40 ms with 50 cents of tolerance, preserving
octaves. A wrong voiced pitch counts as both a false positive and a miss.
The instruments and singer play **unrelated music** in these mixtures.

| Condition | Windows | Groups | Scored frames | Voiced reference | Ensemble voicing F1 | Ensemble pitch F1 | One model pitch F1 | Harmonic control pitch F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cantoría alto at equal level | 20 | 4 | 3,667 | 2,508 | 94.18 | **89.32** | 89.89 | 41.12 |
| Alto at −6 dB | 20 | 4 | 3,667 | 2,508 | 89.32 | 81.54 | 82.54 | 23.09 |
| Alto alone | 20 | 4 | 3,667 | 2,508 | 97.49 | 94.93 | 94.99 | 89.55 |
| Vocadito at equal level | 26 | 9 | 5,200 | 3,477 | 86.77 | 84.17 | 84.62 | 40.30 |
| Vocadito at −6 dB | 26 | 9 | 5,200 | 3,477 | 78.86 | 73.06 | 73.85 | 22.03 |
| Vocadito alone | 26 | 9 | 5,200 | 3,477 | 93.46 | 92.00 | 92.35 | 81.10 |

F1 values are percentages. Counts are pooled. We average pitch and voicing
scores by work for Cantoría and by singer for Vocadito. At equal levels
the four individual alto results were 91.90, 85.37, 92.72 and 87.27%.
The three-frame median filter lowered their mean to 85.59%.
The Cantoría targets come from CREPE, with uncertain frames excluded.
In particular, this test cannot establish which score pitches a singer
intended during vibrato. The same foreground appears at three levels, so
the rows are paired. Silence can produce the same mixture more than once.
The sample includes just one held-out alto.

In 32 instrumental-only windows (6,400 frames, zero sung frames), the
ensemble marked 100 frames as sung. The false alarm rates were 1.56% for
the ensemble, 3.97% for one model, 1.41% with median filtering and 95.45%
for harmonic salience. All four pitch F1 values are zero by definition.
The ensemble traded a small amount of sensitivity for fewer false alarms.

## What the classifier hears

[The classifier](../../experiments/singing/network.py) evaluates ten
harmonics at half-semitone spacing, comparing each partial with its
neighbours. Its 2D convolutions track both spectral contrast and pitch
movement over time. One output represents silence. The others form a
distribution over pitches. We combine probabilities from three training
seeds before estimating a single continuous pitch at each time. This
deliberately limits the model to **one** voice.

The training set consisted of 1,320 eight-second examples. Training varied
playback speed, room decay and level, including examples without singing.
The singer gets added reverberation before mixing with an existing
instrumental recording. Harmonic and spatial relationships in a real
concert can be very different. Each network has 40,354 parameters.
Twenty epochs took 34–39 seconds per network on one local RTX 3090.
Peak allocated training memory was 3.45 GiB. During development a GPU
layout difference broke a save/reload check. The three recorded fits use
the same memory layout for training and reloading.

## Concert diagnostic

We ran the same detector without a roster or movement identity on the
[DuPage recording](https://archive.org/details/dupageso-2004-05-22).
It marked 2.25%, 1.73% and 6.61% of the three instrumental movements as
sung. It marked 10.84% of IV and 5.12% of V. These predictions were sealed
before the comparison below. The recordings were already development
material for the project.

The [post hoc check](../../scripts/singing_proxy.py) aligns the entire
audio spectrum with a separate MIDI realization, using neither vocal
estimate to fit the alignment. We take the soprano, alto, tenor and bass
tracks of that arrangement and compare sounding pitch sets every 200 ms.
The alignment, the arrangement and the pitch convention all contribute
error. There is no verified vocal contour for this performance.

| Movement and method | Voicing F1 | Pitch precision | Pitch recall | Pitch set F1 | Linear time F1 | Shifted 30 s F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IV, prior orchestral part assignments | 69.4 | 40.7 | 54.8 | 46.7 | 11.3 | 3.6 |
| IV, one singer model | 62.1 | 46.4 | 25.7 | 33.1 | 7.8 | 1.9 |
| IV, three-model ensemble | 32.7 | 49.1 | 11.4 | 18.5 | 2.7 | 0.5 |
| V, prior orchestral part assignments | 70.8 | 70.3 | 38.9 | 50.1 | 12.9 | 6.3 |
| V, one singer model | 23.3 | 24.3 | 3.2 | 5.7 | 1.2 | 0.6 |
| V, three-model ensemble | 11.7 | 24.3 | 1.6 | 3.0 | 0.5 | 0.3 |

IV has a single reference voice in 684 of 1,493 frames. V has singing in
2,834 of 10,635 frames, including 1,922 frames with several pitches.
Even a perfect monophonic melody would miss part of the choir. The first
failure to address is sensitivity to the **soloist** on naturally
accompanied material. The [Schubert protocol](../../benchmarks/lied.md)
reserves seven compositions for that question.

## Reproduction and data

Follow the input protocol for the [Cantoría](https://zenodo.org/records/5878677),
[Vocadito](https://zenodo.org/records/5578807) and
[BSED](https://zenodo.org/records/20344500) credits, terms and splits. Keep
the source data and weights local. With BSED prepared, run from a clean
local tree with the research dependencies installed.

```bash
python -m scripts.singing_data sources
for split in train dev test
do
  python -m scripts.singing_data "$split" --out "runs/singing/v1/$split"
done
train=$(sha256sum runs/singing/v1/train/seal.json | cut -d' ' -f1)
dev=$(sha256sum runs/singing/v1/dev/seal.json | cut -d' ' -f1)
for seed in 158 241 763
do
  python -m scripts.singing_fit "$train" "$dev" --seed "$seed" --out "runs/singing/fit-$seed"
done
```

The following commands reproduce the archived comparisons with their
original local inputs. A new fit creates new seals even when predictions
agree, since timing and revision are part of the run record. Preserve
separately the development and three fit seals before calibration, the
test input and calibration seals before prediction, and the forecast
seal before scoring. The historic checks in `singing_round`,
`singing_infer` and `singing_grade` explicitly pin the original runs.

```bash
python -m scripts.singing_round calibrate
python -m scripts.singing_round predict \
  --data 3c5d6dee9a23ecaec16c20d38ed7b6094585ddc309978b9a89daee8267cd765b \
  --calibration f737b6e4d0545e865bea6d0045d6f802b4a31917e8930c1d15e7fdd6a81810e0
python -m scripts.singing_grade
python -m scripts.singing_infer data/mahler/{1..5}.mp3 --out outputs/singing/concert
python -m scripts.singing_proxy
```

The held-out grade seal is `20150629df4f2074c9cb13d0b1324284966b6e16c203ec7d275cab6d30301ce1`.
The concert prediction seal is `027a83181bbf09e7f1327a74b3f80ea174e938a94774fa1e1669ec56371a1c7b`.
The MIDI diagnostic seal is `41c0feebf2fd96d47282ed955695491142507d68762a2c27899e7490673810cd`.
