"use strict";

const $ = id => document.getElementById(id);
const {movements, seal} = JSON.parse($("pair").textContent);
const names = ["DuPage", "Amsterdam"];
const numerals = ["I", "II", "III", "IV", "V"];
const seconds = 10;
const fmt = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
const signed = n => (n > 0 ? "+" : "") + String(n).replace("-", "−");
const percent = v => Math.round(100 * v) + "%";
const card = i => $("cards").children[i];
let piece, active, block, ranges;

function button(parent, text, action) {
  const b = document.createElement("button");
  b.textContent = text;
  b.onclick = action;
  parent.append(b);
  return b;
}

function shape(root, kind, props = {}) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", kind);
  for (const [k,v] of Object.entries(props)) el.setAttribute(k, v);
  root.append(el);
  return el;
}

// A readback's rubato can move a barline. Never assume that WAV time equals concert time.
function project(value, from, to) {
  if (value <= from[0]) return to[0];
  const end = from.findIndex(t => t > value);
  if (end < 0) return to.at(-1) + value - from.at(-1);
  const w = (value - from[end-1]) / (from[end] - from[end-1]);
  return (1-w)*to[end-1] + w*to[end];
}

function stop() {
  if (!active) return;
  const {control, sound, cursor, timer} = active;
  active = null;
  sound.onerror = sound.ontimeupdate = sound.onended = null;
  sound.pause();
  sound.removeAttribute("src");
  sound.load();
  cancelAnimationFrame(timer);
  control.setAttribute("aria-pressed", "false");
  control.textContent = control.dataset.label;
  cursor.hidden = true;
  $("status").textContent = "";
}

async function play(i, control) {
  const toggle = active?.control === control;
  stop();
  if (toggle) return;
  const take = piece.takes[i], current = piece.blocks[block];
  if (!current.seconds) return;
  const origin = current.seconds[i], mode = control.dataset.source;
  const mapped = mode === "readback";
  const toTrack = t => mapped ? project(t, take.clock, take.cuts) : t;
  const sound = new Audio(take[mode]);
  const cursor = card(i).querySelector(".cursor");
  const session = {control, sound, cursor};
  active = session;
  sound.volume = Number($("volume").value);
  control.setAttribute("aria-pressed", "true");
  control.textContent = "Stop";
  $("status").textContent = "Loading " + names[i] + "…";
  const fail = () => {
    if (active !== session) return;
    stop();
    $("status").textContent = "Could not play this local audio. Check the release files and browser support.";
  };
  sound.onerror = fail;
  sound.onended = () => { if (active === session) stop(); };
  sound.ontimeupdate = () => {
    if (active === session && sound.currentTime >= toTrack(origin+seconds)) stop();
  };
  function update() {
    if (active !== session) return;
    const t = mapped ? project(sound.currentTime, take.cuts, take.clock) : sound.currentTime;
    if (t >= origin + seconds || sound.ended) return stop();
    cursor.hidden = false;
    cursor.style.left = (100 * Math.max(0, t-origin) / seconds) + "%";
    session.timer = requestAnimationFrame(update);
  }
  try {
    sound.currentTime = toTrack(origin);
    await sound.play();
    if (active !== session) return;
    $("status").textContent = names[i] + (mapped ? " · synthetic score" : " · original concert");
    update();
  } catch { fail(); }
}

function paintTrend() {
  const svg = $("trend"), blocks = piece.blocks;
  const width = 1000 / blocks.length;
  svg.replaceChildren();
  const pattern = shape(shape(svg, "defs"), "pattern",
    {id: "stripes", patternUnits: "userSpaceOnUse", width: 7, height: 7});
  shape(pattern, "path", {d:"M0 7 L7 0", stroke:"#b7bdb5", "stroke-width":1.5});
  const values = blocks.filter(b => b.same_meter).map(b => b.difference);
  const hi = Math.ceil(Math.max(0,...values)), lo = Math.floor(Math.min(0,...values));
  const span = hi-lo || 1;
  const y = v => 109 - (v-lo)*100/span;
  $("axis").replaceChildren();
  $("plot").classList.toggle("scaled", Boolean(values.length));
  if (values.length) {
    for (const v of new Set([hi,lo,0])) {
      if (v !== 0 && Math.abs(y(v)-y(0)) < 16) continue;
      const label = document.createElement("span");
      label.textContent = signed(v);
      label.style.top = (100*y(v)/118)+"%";
      $("axis").append(label);
    }
    shape(svg, "path", {d:"M0 "+y(0)+" h1000", stroke:"#9fa8a0", "stroke-dasharray":"5,5"});
  }
  for (const [i,b] of blocks.entries()) {
    if (!b.seconds || !b.same_meter) {
      shape(svg, "rect", {x:i*width, width:width+.05, y:0, height:118,
        fill:b.seconds ? "var(--muted)" : "url(#stripes)", opacity:b.seconds ? .42 : 1});
      continue;
    }
    const tone = ranges[i] ? "var(--green)" : "var(--muted)";
    shape(svg, "rect", {x:i*width, y:y(b.difference)-2, width:width+.05, height:4, fill:tone});
    if (ranges[i] && ranges[i] === ranges[i-1]) {
      shape(svg, "path", {d:"M"+i*width+" "+y(blocks[i-1].difference)+" V"+y(b.difference),
        stroke:tone,"stroke-width":1.4});
    }
  }
}

function paintRoll(root, take, origin) {
  root.replaceChildren();
  if (origin === undefined) return;
  const x = t => 600*(t-origin)/seconds;
  const y = p => 125-(p-20)*1.32;
  for (let midi = 24; midi <= 108; midi += 12) {
    shape(root, "path", {d:"M0 "+y(midi)+" h600", stroke:"#e0e5dc"});
  }
  for (const t of take.clock) {
    if (t < origin || t > origin+seconds) continue;
    shape(root, "path", {d:"M"+x(t)+" 0 v130", stroke:"#97a699","stroke-width":1.3});
  }
  for (const [a,b,p,c] of take.notes) {
    if (a >= (origin+seconds)*1000) break;
    if (b <= origin*1000) continue;
    shape(root, "rect", {x:x(a/1000), width:Math.max(1.4, x(b/1000)-x(a/1000)-.7),
      y:y(p)-1.4, height:2.8, rx:.65, class:"f"+c});
  }
}

function updateCard(i, cue) {
  const view = card(i), take = piece.takes[i];
  const link = view.querySelector("a");
  for (const b of view.querySelectorAll("button")) b.disabled = !cue.seconds;
  link.hidden = !cue.seconds;
  paintRoll(view.querySelector("svg"), take, cue.seconds?.[i]);
  const caption = view.querySelector(".bar");
  if (!cue.seconds) {
    caption.textContent = "No paired cue in this interval";
    link.removeAttribute("href");
    return;
  }
  const n = i === 0 ? cue.left : cue.right;
  const meter = take.meters[n - take.first].join("/");
  link.href = take.desk + "&bar=" + n;
  caption.textContent = fmt(cue.seconds[i]) + "  ·  Bar " + n + "  ·  " + meter;
}

function seek(index) {
  stop();
  const rows = piece.blocks;
  block = Math.max(0, Math.min(index, rows.length-1));
  const b = rows[block];
  $("status").textContent = "";
  $("current").textContent = fmt(b.start)+" – "+fmt(b.end);
  $("seek").value = block;
  $("seek").setAttribute("aria-valuetext", $("current").textContent);
  $("needle").style.left = (100*(block+.5)/rows.length)+"%";
  $("back").disabled = block === 0;
  $("next").disabled = block === rows.length-1;
  let message = "Insufficient pairing evidence";
  if (b.seconds) {
    if (!b.same_meter) message = "Different meters · count comparison withheld";
    else if (ranges[block]) message = "Stable difference " + signed(ranges[block].offset)
      + (Math.abs(ranges[block].offset) === 1 ? " bar" : " bars");
    else message = "Unsettled difference " + signed(b.difference.toFixed(2)) + " bars";
  }
  $("reading").textContent = message + " · " + percent(b.coverage) + " supported";
  for (const control of $("jumps").querySelectorAll("button")) {
    control.setAttribute("aria-pressed", String(Number(control.dataset.at) === block));
  }
  updateCard(0, b);
  updateCard(1, b);
  const hash = "#movement="+piece.key+"&window="+block;
  try { history.replaceState(null, "", hash); } catch { /* Local history may be disabled. */ }
}

function jumps() {
  const root = $("jumps");
  root.replaceChildren();
  if (!piece.changes.length) return;
  const label = document.createElement("span");
  label.textContent = "Hear each change";
  root.append(label);
  for (const edit of piece.changes) {
    const pair = document.createElement("div");
    for (const index of [edit.from, edit.through]) {
      const row = piece.blocks[index];
      const b = button(pair, signed(row.shift), () => seek(index));
      b.dataset.at = index;
      b.title = fmt(row.seconds[0]) + " · DuPage";
      b.setAttribute("aria-label", b.title+" · "+signed(row.shift)+" bars");
      if (index === edit.from) {
        const arrow = document.createElement("b");
        arrow.textContent = "→";
        arrow.title = edit.skipped+" intervening windows";
        pair.append(arrow);
      }
    }
    root.append(pair);
  }
}

function openMovement(i, target) {
  stop();
  piece = movements[i];
  for (const [j, control] of [...$("nav").children].entries()) {
    control.setAttribute("aria-pressed", String(i === j));
  }
  ranges = Array(piece.blocks.length).fill(null);
  for (const r of piece.stable) ranges.fill(r, r.from, r.through+1);
  $("movement").textContent = numerals[i]+" · "+piece.title;
  $("metrics").textContent = piece.takes.map((t,j) => names[j]+" "+t.meters.length).join("  /  ")+" bars";
  $("description").textContent = !piece.accepted ? "The recordings could not be aligned reliably." :
    !piece.blocks.some(b => b.same_meter) ? "No comparable meter. Grey bands show where you can still hear both concerts." :
    !piece.stable.length ? "No sustained whole-bar difference. Choose a grey point to compare the two tempi." :
    "DuPage minus Amsterdam, in measures. Choose a point or jump to either side of a count change.";
  $("end").textContent = fmt(piece.blocks.at(-1).end);
  $("seek").max = piece.blocks.length-1;
  paintTrend();
  jumps();
  const start = piece.changes[0]?.from ?? piece.blocks.findIndex(b => b.seconds);
  seek(Number.isInteger(target) && target >= 0 && target < piece.blocks.length ? target : start);
}

$("seal").textContent = seal;
for (const [i, name] of names.entries()) {
  const item = $("take").content.cloneNode(true);
  item.querySelector(".label").textContent = ["2004  ·  Schubert", "1951  ·  Klemperer"][i];
  item.querySelector("h3").textContent = name;
  for (const b of item.querySelectorAll("button")) {
    b.dataset.label = b.textContent;
    b.setAttribute("aria-label", b.textContent+" · "+name);
    b.setAttribute("aria-pressed", "false");
    b.onclick = () => play(i, b);
  }
  $("cards").append(item);
}
movements.forEach((m, i) => {
  const b = button($("nav"), numerals[i], () => openMovement(i));
  b.title = m.title;
  b.setAttribute("aria-label", numerals[i]+" · "+m.title);
});
$("back").onclick = () => seek(block-1);
$("next").onclick = () => seek(block+1);
$("seek").oninput = e => seek(Number(e.target.value));
$("volume").oninput = e => { if (active) active.sound.volume = Number(e.target.value); };
document.addEventListener("keydown", event => {
  if (event.key === "Escape") stop();
  if (event.target.closest("input,button,a,summary") || event.altKey || event.metaKey || event.ctrlKey) return;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    seek(block + (event.key === "ArrowLeft" ? -1 : 1));
  }
});
function route() {
  const query = new URLSearchParams(location.hash.slice(1));
  const i = movements.findIndex(m => m.key === query.get("movement"));
  openMovement(i >= 0 ? i : 2, query.has("window") ? Number(query.get("window")) : null);
}
window.addEventListener("hashchange", route);
document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
route();
