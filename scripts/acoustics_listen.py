"""Build a local, synchronized listening comparison on the original miniature."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.acoustics import Profile, dry, mix
from experiments.acoustics.music import crossing_light

from .acoustics_common import OUT, ROOT, config, dump, finish, freeze, verified
from .acoustics_predict import HELD
from .acoustics_real_fit import FITTED

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Crossing Light · Inverse Orchestra</title>
<style>
:root{color-scheme:dark;--ink:#f7f3e7;--muted:#ccc9c0;--accent:#efd48c;--edge:#425253}
body{margin:0;color:var(--ink);background:#101a1c;font:16px/1.5 system-ui,sans-serif}
main{width:min(760px,88%);margin:7vh auto 4rem}
h1{font:400 clamp(50px,9vw,88px)/1.08 Georgia,serif;letter-spacing:-.04em;margin:.2em 0}
h2{font:normal 32px/1.2 Georgia,serif;margin:1.2em 0 .45em}
p{color:var(--muted);max-width:66ch;margin:.4rem 0 1.15rem}
.kicker{letter-spacing:.15em;font-size:.73rem;text-transform:uppercase;color:var(--accent)}
audio{width:100%;margin:.6em 0} header{border-bottom:1px solid var(--edge);padding-bottom:1em}
section{padding:1em 0 .4em}
button{color:inherit;font:inherit;border:0;background:transparent;cursor:pointer}
nav{display:flex;flex-wrap:wrap;gap:.55rem;margin-top:1.8rem}
nav button{padding:.5rem 1rem;border:1px solid var(--edge);border-radius:1.5rem}
button[aria-pressed=true]{color:#102a2b;background:var(--accent);border-color:var(--accent)}
#choices button{display:grid;grid-template-columns:1.6rem minmax(0,1fr);gap:.6rem;
text-align:left;padding:.8rem 1rem;width:100%;border-top:1px solid var(--edge)}
small{display:block;font-size:.87rem;font-weight:400;opacity:.86}
#choices{border-bottom:1px solid var(--edge)}
footer{margin-top:1.6rem;color:var(--muted);font-size:.85rem}
#now{font-weight:500;min-height:1.7rem;color:var(--accent)}
button:hover,button:focus-visible{outline:2px solid #feebc2;outline-offset:3px}
</style></head>
<body><main>
<header>
<div class="kicker">Inverse Orchestra · Listening comparison</div>
<h1>Crossing Light</h1>
<p>Sixteen players trace an original melody through flute, clarinet, horn and strings.
Start the player, then switch takes at the same place in the score.</p>
<div id="now" aria-live="polite"></div>
<audio id="sound" controls preload="auto"></audio>
</header>
<nav id="tabs" aria-label="Comparison"></nav>
<section>
<h2 id="title"></h2><p id="description"></p>
<div id="choices" role="group" aria-label="Playback takes"></div>
</section>
<footer>All sound is synthesized at 24 kHz. Each comparison shares one playback gain.
Sound levels can differ between takes. This open comparison does not measure listener preference.</footer>
</main><script>
const groups = __GROUPS__;
const byId=id=>document.getElementById(id);
const sound=byId('sound');
let active=0, selected='', position=0, restart=false;
function choose(group,take){
  if(selected===take.file)return;
  if(sound.readyState>=1){position=sound.currentTime;restart=!sound.paused;}
  selected=take.file;
  sound.onloadedmetadata=()=>{
    sound.currentTime=Math.min(position,sound.duration);
    if(restart)sound.play().catch(()=>{byId('now').textContent+=' · Press play to resume';});
  };
  sound.src=selected;
  byId('now').textContent=group.label+' · '+take.title;
  byId('choices').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.file===selected)));
}
function display(index){
  active=index;
  const g=groups[index];
  byId('tabs').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
  byId('title').textContent=g.title;byId('description').textContent=g.text;
  const choices=byId('choices');choices.replaceChildren();
  g.takes.forEach((take,i)=>{
    const b=document.createElement('button'), title=document.createElement('strong'), detail=document.createElement('small');
    b.dataset.file=take.file;b.append(String.fromCharCode(65+i));
    title.textContent=take.title;detail.textContent=take.detail;title.append(detail);b.append(title);
    b.addEventListener('click',()=>choose(g,take));choices.append(b);
  });
  const first=g.takes[0];selected='';choose(g,first);
}
groups.forEach((g,i)=>{
  const b=document.createElement('button');b.textContent=g.label;
  b.addEventListener('click',()=>{if(i!==active)display(i);});byId('tabs').append(b);
});
display(0);
</script></body></html>
"""


def write_group(folder, groups, label, title, text, options):
    peak = max(float(np.max(abs(y))) for _, _, y in options)
    gain = 0.85 / max(1e-8, peak)
    takes = []
    for i, (name, detail, y) in enumerate(options):
        file = f"take-{len(groups) + 1}-{i + 1}.wav"
        sf.write(folder / file, gain * y, config().sample_rate, subtype="PCM_16")
        takes.append({"file": file, "title": name, "detail": detail})
    groups.append({"label": label, "title": title, "text": text, "gain": gain, "takes": takes})


def build(material, predictions, prediction_seal, fit, fit_seal, dest):
    verified(predictions, prediction_seal)
    verified(fit, fit_seal)
    spec = json.loads((predictions / "freeze.json").read_text())
    verified(material, spec["settings"]["material"])
    scene = HELD[-1]
    cases = {
        "A": [
            (
                "target",
                "Synthetic target",
                "The simulated hall and players used to make the comparison.",
            ),
            (
                "level",
                "Gain alone",
                "Default players with one level adjustment learned on earlier music.",
            ),
            (
                "joint",
                "Fitted studio",
                "The room, seating, chair levels and color fitted to Calls.",
            ),
            (
                "wrong_room",
                "Different hall",
                "The fitted players move to the second synthetic room.",
            ),
            (
                "shuffled",
                "Reassigned controls",
                "The same gain and color settings move to different chairs.",
            ),
        ],
        "phase": [
            ("target", "Synthetic target", "Each player has an independent phase rotation."),
            ("level", "Gain alone", "The player phases differ from the target."),
            (
                "fixed",
                "Fixed waveform weight",
                "Signed sample error receives 22% weight in the fit.",
            ),
            (
                "joint",
                "Adjusted waveform weight",
                "The training signals gave signed sample error 1% weight.",
            ),
            ("spectral", "Spectra and energy", "The search uses no signed sample differences."),
        ],
    }
    inputs = [predictions / "seal.json", fit / "seal.json"]
    audio = {}
    for case, rows in cases.items():
        for key, _, _ in rows:
            path = (
                material / "files" / case / (scene + ".wav")
                if key == "target"
                else predictions / "files" / case / scene / (key + ".wav")
            )
            inputs.append(path)
            audio[case, key] = path
    profile_path = fit / "files/concert/joint.json"
    baseline_path = fit / "files/concert/joint.trace.json"
    inputs.extend([profile_path, baseline_path])
    run = freeze(
        dest,
        inputs,
        ["index.html", "comparison.json"],
        scripts=["listen", "predict", "real_fit"],
        settings={
            "predictions": prediction_seal,
            "concert": fit_seal,
            "playback": config().to_dict(),
        },
    )
    folder = dest / "files"
    folder.mkdir()
    groups = []
    titles = {
        "A": (
            "Studio A",
            "Same performance, different studio",
            "The fitting piece lasted about 25 seconds. Listen for changes in the violin positions and the decay after each phrase on this new score.",
        ),
        "phase": (
            "Different phase",
            "What if the waves no longer line up?",
            "Rotating the carrier phase preserves each dry player's spectrum. The fitting and evaluation phrases have different rotations.",
        ),
    }
    for case, rows in cases.items():
        options = []
        for key, name, detail in rows:
            samples, sr = sf.read(audio[case, key], always_2d=True, dtype="float32")
            if sr != config().sample_rate:
                raise ValueError("Unexpected sample rate")
            options.append((name, detail, samples))
        write_group(folder, groups, *titles[case], options)
    # No concert audio, estimated performance times or inferred concert
    # notes enter these renders. All options use one new score.
    take = dry(crossing_light(), config())
    p = Profile.load(profile_path)
    level = Profile.from_dict(json.loads(baseline_path.read_text())["level_only"])
    write_group(
        folder,
        groups,
        "Concert fit",
        "A new piece through the concert profile",
        "These settings came from four short passages of one DuPage concert recording. This is a transfer demonstration. There is no recording of this piece in that hall.",
        [
            (
                "Gain alone",
                "Default room and players, with one shared level adjustment.",
                mix(take, level),
            ),
            (
                "Fitted studio",
                "All portable controls fitted to the concert recording.",
                mix(take, p),
            ),
            (
                "Default room",
                "Keep the fitted chair levels and colors.",
                mix(take, replace(p, room=Profile().room)),
            ),
            (
                "Default chairs",
                "Keep the fitted room and common recorder controls.",
                mix(take, replace(p, chairs=())),
            ),
        ],
    )
    dump(folder / "comparison.json", groups)
    (folder / "index.html").write_text(
        PAGE.replace("__GROUPS__", json.dumps(groups)), encoding="utf-8"
    )
    finish(dest, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_seal")
    parser.add_argument("fit_seal")
    parser.add_argument("--predictions", type=Path, default=ROOT / "predictions")
    parser.add_argument("--material", type=Path, default=ROOT / "material")
    parser.add_argument("--fit", type=Path, default=FITTED)
    parser.add_argument("--dest", type=Path, default=OUT / "listen")
    args = parser.parse_args()
    build(args.material, args.predictions, args.prediction_seal, args.fit, args.fit_seal, args.dest)
