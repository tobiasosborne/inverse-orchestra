"""Package each primary intervention as paired local synthesized listening clips."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import soundfile as sf

from experiments.provenance import begin_run, verify_run
from experiments.revision.tone import RATE
from symphony.score import Score

from .duet_data import dump
from .revision_bank import BANK, load
from .revision_data import CROSSFIT
from .revision_grade import DEST, SEAL
from .revision_round import BANK_SEAL, OUT
from .revision_summary import GRADES

BASE = Path("outputs/revision/listen")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>On the stand · Inverse Orchestra</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{background:#f8f6f1;color:#203538;margin:0;font:16px/1.5 system-ui,sans-serif}
main{width:min(780px,90%);margin:7vh auto 3rem}
header{border-top:4px solid #264747;padding-top:1.2rem}
h1,h2{font:400 3.2rem/1.12 Georgia,serif;margin:.45rem 0}
h2{font-size:2rem;margin-bottom:.75rem}
small{font-size:.77rem;letter-spacing:.13em;text-transform:uppercase}
p{max-width:65ch;margin:.7rem 0;color:#43595a}
select,button{font:inherit;border:1px solid #aeb8b7;border-radius:.5rem;padding:.65rem .85rem;
color:inherit;background:#f8f6f1;min-width:0}
button{cursor:pointer;background:#264747;color:white}
button:hover,select:hover{outline:2px solid #997233}
nav,section{display:flex;gap:.45rem;margin-top:1.7rem}
select{flex:1}
article{background:white;border:1px solid #c9d2cf;padding:1.35rem;margin-top:1rem;border-radius:.8rem}
section{margin:1rem 0;gap:1.25rem}
label{flex:1;min-width:0;font-weight:600}
audio{display:block;width:100%;margin-top:.5rem}
output{display:block;padding:.8rem;background:#f2eee4;border-radius:.4rem}
footer{font-size:.88rem;margin-top:1.4rem}
@media(max-width:640px){section{flex-direction:column}main{margin-top:4vh}h1{font-size:2.5rem}}
</style></head>
<body><main><header><small>Inverse Orchestra · Note review</small>
<h1>On the stand</h1>
<p>Every change made by the first residual editor. Listen for the change in the middle of
each pair. Both clips are harmonic reconstructions from the same note controls.</p></header>
<nav aria-label="Choose an edit"><button id="prev" aria-label="Previous edit">←</button>
<select id="choose" aria-label="Edit"></select><button id="next" aria-label="Next edit">→</button></nav>
<article><small id="where"></small><h2 id="edit"></h2>
<p id="timing"></p><section>
<label>Original reading<audio id="left" controls preload="auto"></audio></label>
<label>Revised reading<audio id="right" controls preload="auto"></audio></label>
</section>
<output id="result" aria-live="polite"></output>
<p id="cost"></p></article>
<footer>
<p>Each pair shares a playback gain. The source recordings are absent. A match needs the same pitch
and section within 100 ms of the annotated attack. Match counts ignore written durations.
Removing an extra attack helps precision when the number of matches stays the same.</p>
<p>The editor minimizes a weighted sum of signed and spectral residuals with a small cost per
note. Positive reductions below refer to the unpenalized acoustic terms, divided by the local
mixture energy. These development examples illustrate both useful changes and false corrections.</p>
</footer></main>
<script>
const rows=__ITEMS__;
const id=x=>document.getElementById(x),choose=id('choose'),left=id('left'),right=id('right');
rows.forEach((v,i)=>choose.add(new Option(String(i+1).padStart(2,'0')+' · '+v.edit,i)));
const delta=n=>n>0?'+'+n:String(n);
const pct=x=>(100*x).toFixed(2)+'%';
function show(i){
  choose.selectedIndex=(i+rows.length)%rows.length;
  const r=rows[choose.selectedIndex];
  id('where').textContent='Take '+r.take+' · '+r.time.toFixed(2)+' seconds';
  id('edit').textContent=r.edit;
  id('timing').textContent='Listen from '+r.local.toFixed(2)+' seconds in the clip.';
  id('result').textContent='Pitch matches '+delta(r.pitch)+'  ·  Section matches '+delta(r.section)+'  ·  Predicted attacks '+delta(r.count);
  id('cost').textContent='Error reduction in signed samples '+pct(r.wave)+'  ·  In Fourier power '+pct(r.power);
  left.src=r.before;right.src=r.after;
}
left.onplay=()=>right.pause();right.onplay=()=>left.pause();
id('prev').onclick=()=>show(choose.selectedIndex-1);id('next').onclick=()=>show(choose.selectedIndex+1);
choose.onchange=()=>show(choose.selectedIndex);show(0);
</script></body></html>
"""


def describe(n):
    return f"{n.chair.label} · MIDI {n.pitch}"


def run(bank, bank_seal, predictions, prediction_seal, grade, grade_seal, dest):
    evidence = verify_run(Path.cwd(), bank, bank_seal)
    outputs = verify_run(Path.cwd(), predictions, prediction_seal)
    results = verify_run(Path.cwd(), grade, grade_seal)
    report = json.loads((grade / "report.json").read_text())
    if report["seal"] != prediction_seal:
        raise ValueError("Grading and prediction receipts differ")
    source = [
        *map(Path, evidence),
        *map(Path, outputs),
        *map(Path, results),
        Path(__file__).relative_to(Path.cwd()),
        Path("scripts/revision_bank.py"),
    ]
    source.extend(
        CROSSFIT / "predictions" / r["key"] / "unisons/ledger.json" for r in report["clips"]
    )
    folder = dest / "files"
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=source,
        outputs=[folder / "index.html", folder / "pairs.json", dest / "NoteReview.zip"],
        output_dirs=[folder],
        settings={"primary": prediction_seal, "grades": grade_seal},
    )
    folder.mkdir()
    pairs = []
    for r in report["clips"]:
        key = r["key"]
        selected = r["selected"]["joint"]
        if not selected:
            continue
        base = predictions / "predictions" / key
        original = Score.load(CROSSFIT / "predictions" / key / "unisons/ledger.json")
        edits, study = load(bank, key, "joint")
        audio = []
        for name in ("before", "after"):
            x, sr = sf.read(base / (name + ".wav"), dtype="float32")
            if sr != RATE:
                raise ValueError("Unexpected rate")
            audio.append(x)
        for i in sorted(selected, key=lambda j: edits[j].span(original.attacks)):
            edit, score = edits[i], study.trials[i]
            event = r["offers"][i]
            old = [original.attacks[j] for j in edit.indices]
            if not old:
                label = "Add " + describe(edit.notes[0])
            elif not edit.notes:
                label = "Remove " + describe(old[0])
            else:
                label = "Move " + describe(old[0]) + " to " + describe(edit.notes[0])
            a, b = edit.span(original.attacks)
            start, stop = max(0, round((a - 1.25) * RATE)), round((b + 1.25) * RATE)
            clips = np.stack([y[start:stop] for y in audio])
            clips *= 0.80 / max(1e-8, np.max(abs(clips)))
            ramp = np.linspace(0, 1, 160)
            clips[:, :160] *= ramp
            clips[:, -160:] *= ramp[::-1]
            record = {
                "take": key[:8],
                "edit": label,
                "time": a,
                "local": a - start / RATE,
                "wave": score.wave,
                "power": score.power,
                "pitch": event["pitch"],
                "section": event["section"],
                "count": event["count"],
            }
            for name, signal in zip(("before", "after"), clips, strict=True):
                record[name] = f"{len(pairs) + 1:02}-{name}.wav"
                sf.write(folder / record[name], signal, RATE, subtype="PCM_16")
            pairs.append(record)
    dump(folder / "pairs.json", pairs)
    (folder / "index.html").write_text(
        PAGE.replace("__ITEMS__", json.dumps(pairs)), encoding="utf-8"
    )
    with ZipFile(dest / "NoteReview.zip", "x") as archive:
        for path in sorted(folder.iterdir()):
            archive.writestr(
                ZipInfo("NoteReview/" + path.name), path.read_bytes(), compress_type=ZIP_DEFLATED
            )
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Review", len(pairs), digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--bank-seal", default=BANK_SEAL)
    parser.add_argument("--predictions", type=Path, default=OUT)
    parser.add_argument("--prediction-seal", default=SEAL)
    parser.add_argument("--grades", type=Path, default=DEST)
    parser.add_argument("--grade-seal", default=GRADES)
    parser.add_argument("--dest", type=Path, default=BASE)
    args = parser.parse_args()
    run(
        args.bank,
        args.bank_seal,
        args.predictions,
        args.prediction_seal,
        args.grades,
        args.grade_seal,
        args.dest,
    )
