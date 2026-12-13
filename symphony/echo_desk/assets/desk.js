"use strict";

(() => {
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

  function interpolate(xs, ys, value) {
    if (value <= xs[0]) return ys[0];
    if (value >= xs.at(-1)) return ys.at(-1);
    let lo = 0, hi = xs.length - 1;
    while (lo + 1 < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (xs[mid] <= value) lo = mid;
      else hi = mid;
    }
    return ys[lo] + (ys[hi] - ys[lo]) * (value - xs[lo]) / (xs[hi] - xs[lo]);
  }

  function timeAt(cuts, first, length, phase, clock = null) {
    const position = clamp(phase, 0, length);
    if (position === length) return cuts[first + length];
    const bar = Math.floor(position);
    if (clock) {
      const tick = clock.bars[first + bar] + (clock.bars[first + bar + 1] - clock.bars[first + bar]) * (position - bar);
      return interpolate(clock.ticks, clock.seconds, tick);
    }
    const start = cuts[first + bar];
    return start + (cuts[first + bar + 1] - start) * (position - bar);
  }

  function phaseAt(cuts, first, length, time, clock = null) {
    if (time <= cuts[first]) return 0;
    if (time >= cuts[first + length]) return length;
    let lo = first, hi = first + length;
    while (lo + 1 < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (cuts[mid] <= time) lo = mid;
      else hi = mid;
    }
    if (clock) {
      const tick = interpolate(clock.seconds, clock.ticks, time);
      return lo - first + clamp((tick - clock.bars[lo]) / (clock.bars[lo + 1] - clock.bars[lo]), 0, 1);
    }
    return lo - first + (time - cuts[lo]) / (cuts[lo + 1] - cuts[lo]);
  }

  function sampleTolerance(rate) {
    return Math.min(.001, 1 / rate + .000001);
  }

  function clockLabel(time) {
    const hundredths = Math.round(Math.max(0, time) * 100);
    const minutes = Math.floor(hundredths / 6000);
    const seconds = String(Math.floor(hundredths / 100) % 60).padStart(2, "0");
    const fraction = String(hundredths % 100).padStart(2, "0");
    return minutes + ":" + seconds + "." + fraction;
  }

  if (typeof module !== "undefined") module.exports = {timeAt, phaseAt, sampleTolerance, clockLabel};
  if (typeof document === "undefined") return;

  const $ = id => document.getElementById(id);
  const data = JSON.parse($("echo-data").textContent);
  const audio = $("audio");
  const rail = $("bar-rail");
  const seek = $("seek");
  const state = {
    phrase: 0, slot: 0, side: "a", track: 0, scope: "bar", alternate: false, differences: true,
    chair: "", pending: null, resume: false, frame: 0, lastPhase: null, tracksReady: false
  };
  const currentPhrase = () => data.phrases[state.phrase];
  const currentBar = () => currentPhrase().bars[state.slot];
  const currentTrack = () => data.tracks[state.track];
  const phrases = $("phrases");

  function make(tag, label, cls) {
    const element = document.createElement(tag);
    if (label !== null && label !== undefined) element.textContent = label;
    if (cls) element.className = cls;
    return element;
  }

  function button(label, cls) {
    const element = make("button", label, cls);
    element.type = "button";
    return element;
  }

  function link(label, url, cls) {
    const anchor = make("a", label, cls);
    anchor.href = url;
    anchor.target = "_blank";
    anchor.rel = "noopener";
    return anchor;
  }

  function status(text = "") {
    $("notice").textContent = text;
    $("notice").hidden = !text;
  }

  function measureLabel(n) {
    return n === 0 ? "Pickup" : "Measure " + n;
  }

  function range(start, end) {
    return start === end ? String(start) : start + "–" + end;
  }

  function writeCredits() {
    const a = data.attribution;
    const source = link("IMSLP file " + a.imslp, a.source);
    const first = make("p", a.performers + " · " + a.venue + " · " + a.date);
    const second = make("p");
    second.append(source, " · " + a.license + " · " + a.edition);
    $("credits").replaceChildren(first, second);
  }

  function updateAddress() {
    history.replaceState(null, "", "#phrase=" + (state.phrase + 1) + "&pair=" + (state.slot + 1));
  }

  function hypothesisOptions() {
    phrases.replaceChildren(...data.phrases.map((phrase, index) => {
      const group = button(null, "phrase-choice");
      const a = range(phrase.bars[0].aNumber, phrase.bars.at(-1).aNumber);
      const b = range(phrase.bars[0].bNumber, phrase.bars.at(-1).bNumber);
      const numbers = make("span", null, "phrase-number");
      numbers.append(make("span", "A " + a, "ink-a"), " ↔ ", make("span", "B " + b, "ink-b"));
      group.append(numbers, make("span", phrase.supported + "/" + phrase.length + " supported", "phrase-support"));
      group.addEventListener("click", () => selectPhrase(index, 0));
      return group;
    }));
  }

  function rebuildRail() {
    rail.replaceChildren(...currentPhrase().bars.map((bar, index) => {
      const item = button(null, "bar-tile");
      const changes = bar.stats.changed + bar.stats.onlyA + bar.stats.onlyB;
      item.dataset.provisional = String(!bar.confirmed);
      item.append(make("strong", bar.aNumber + " / " + bar.bNumber));
      item.append(make("small", bar.confirmed ? changes + " to review" : "Provisional"));
      item.title = measureLabel(bar.aNumber) + " against " + measureLabel(bar.bNumber);
      item.addEventListener("click", () => selectBar(index));
      return item;
    }));
  }

  function markRail() {
    for (const [index, item] of [...rail.children].entries()) {
      if (index === state.slot) item.setAttribute("aria-current", "true");
      else item.removeAttribute("aria-current");
    }
    $("bar-prev").disabled = state.slot === 0;
    $("bar-next").disabled = state.slot === currentPhrase().length - 1;
    const active = rail.children[state.slot];
    if (!active) return;
    const window = rail.getBoundingClientRect();
    const rect = active.getBoundingClientRect();
    if (rect.left < window.left) rail.scrollLeft -= window.left - rect.left + 5;
    if (rect.right > window.right) rail.scrollLeft += rect.right - window.right + 5;
  }

  function setParts() {
    const byCode = new Map();
    for (const bar of currentPhrase().bars) {
      for (const row of bar.rows) {
        for (const note of [row.a, row.b]) if (note) byCode.set(note.code, note.desk);
      }
    }
    const ordered = [...byCode.entries()].sort((a, b) => a[0].localeCompare(b[0]));
    $("chair-filter").replaceChildren(new Option("All parts", ""), ...ordered.map(([code, name]) => new Option(name, code)));
    $("chair-filter").value = "";
    state.chair = "";
  }

  function evidence() {
    const p = currentPhrase();
    const fields = [
      ["Supported bar links", p.supported + " / " + p.length],
      ["Linked pitches", p.stats.matched],
      ["Same desk, onset, duration", p.stats.exact],
      ["Unpaired A attacks", p.stats.onlyA],
      ["Unpaired B attacks", p.stats.onlyB]
    ];
    $("evidence").replaceChildren(...fields.map(([name, value]) => {
      const line = make("div");
      line.append(make("dt", name), make("dd", value));
      return line;
    }));
  }

  function printedFiles() {
    const bar = currentBar();
    const files = [];
    const previews = [];
    const descriptions = {
      system: "Printed system number", rehearsal: "Printed rehearsal mark", range: "Page range",
      opening: "Draft opening", between: "Between printed labels",
    };
    for (const side of ["a", "b"]) {
      const location = bar[side + "Print"];
      const measure = bar[side + "Number"];
      const url = data.links.conductor + (location ? "#page=" + location.page : "");
      const label = side.toUpperCase() + " · " + (location ? "conductor page " + location.page : "conductor PDF");
      const item = make("li");
      item.append(link(label, url), make("small", location
        ? measureLabel(measure) + " · " + descriptions[location.kind]
        : "Printed page unverified"));
      files.push(item);
      if (location) {
        const preview = link(null, url, "preview");
        const image = make("img");
        image.src = location.url;
        image.loading = "lazy";
        image.alt = side.toUpperCase() + " conductor page " + location.page;
        preview.append(image, make("span", label));
        previews.push(preview);
      }
    }
    const xml = make("li");
    xml.append(link("Concert MusicXML", data.links.concertXml));
    files.push(xml);
    if (data.links.writtenXml) {
      const written = make("li");
      written.append(link("Written MusicXML", data.links.writtenXml));
      files.push(written);
    }
    if (state.chair && data.links.parts[state.chair]) {
      const part = make("li");
      part.append(link("Selected player PDF", data.links.parts[state.chair]));
      files.push(part);
    }
    $("print-links").replaceChildren(...files);
    $("previews").replaceChildren(...previews);
    $("page-previews").hidden = previews.length === 0;
  }

  function visibleRows() {
    const rows = currentBar().rows;
    return state.chair ? rows.filter(row => row.a?.code === state.chair || row.b?.code === state.chair) : rows;
  }

  function noteCell(side, note) {
    const cell = make("td");
    if (!note) {
      cell.textContent = "—";
      return cell;
    }
    const cue = button(note.desk, "cue table-note-" + side);
    cue.title = "Cue written onset · Note support " + note.support.toFixed(2) + " · Part affinity " +
      note.affinity.toFixed(2) + " · Measured onset " + clockLabel(note.acousticOnset);
    cue.setAttribute("aria-label", "Cue " + side.toUpperCase() + " " + note.name + ", " + note.desk);
    cue.addEventListener("click", () => selectNote(side, note));
    const timing = note.onsetText + " onset · " + note.durationText + " long" +
      (note.voice !== 1 ? " · voice " + note.voice : "") + (note.detached ? " · staccato" : "");
    cell.append(cue, make("small", timing));
    return cell;
  }

  function eventRows() {
    const bar = currentBar();
    const shortlist = visibleRows().filter(row => !state.differences || row.kind !== "shared");
    const labels = {
      onlyA: "Unpaired A", onlyB: "Unpaired B", shared: "Agreement", provisional: "Provisional"
    };
    const rows = shortlist.map(row => {
      const tr = make("tr");
      const pitch = row.a && row.b && row.a.name !== row.b.name ? row.a.name + " / " + row.b.name : (row.a || row.b).name;
      const flag = row.kind === "changed" ? row.changes.join(" · ") : labels[row.kind];
      tr.append(make("td", pitch), noteCell("a", row.a), noteCell("b", row.b), make("td", flag, "table-flag"));
      return tr;
    });
    if (!rows.length) {
      const row = make("tr");
      const cell = make("td", state.differences ? "No disagreements in this view." : "No attacks in this view.");
      cell.colSpan = 4;
      row.append(cell);
      rows.push(row);
    }
    $("events").replaceChildren(...rows);
    $("differences").setAttribute("aria-pressed", String(state.differences));
    $("differences").disabled = !bar.confirmed;
    $("table-caption").textContent = "Onset and duration are in quarter notes. Select a part name to cue its written onset.";
  }

  const plotColors = {
    shared: "#4a7775", changed: "#a57732", onlyA: "#ad5144", onlyB: "#ad5144", provisional: "#778481"
  };
  const leftPad = 34, rightPad = 11;

  function drawChart(side, rows, low, high, phase) {
    const canvas = $("canvas-" + side);
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const resolution = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(width * resolution) || canvas.height !== Math.round(height * resolution)) {
      canvas.width = Math.round(width * resolution);
      canvas.height = Math.round(height * resolution);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(resolution, 0, 0, resolution, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const top = 8, floor = height - 19;
    const plotsize = Math.max(1, width - leftPad - rightPad);
    const x = value => leftPad + plotsize * value;
    const y = pitch => floor - (pitch - low) * (floor - top) / (high - low);
    ctx.font = "10px system-ui, sans-serif";
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#d1d7cf";
    ctx.fillStyle = "#4d5b54";
    ctx.textAlign = "center";
    for (const [k, label] of ["0", "¼", "½", "¾", "1"].entries()) {
      const px = x(k / 4);
      ctx.beginPath();
      ctx.moveTo(px, top);
      ctx.lineTo(px, floor);
      ctx.stroke();
      ctx.fillText(label, px, height - 4);
    }
    ctx.textAlign = "right";
    for (let midi = Math.ceil(low / 12) * 12; midi <= high; midi += 12) {
      const py = y(midi);
      ctx.beginPath();
      ctx.moveTo(leftPad, py);
      ctx.lineTo(width - rightPad, py);
      ctx.stroke();
      ctx.fillText("C" + (midi / 12 - 1), leftPad - 4, py + 3);
    }
    for (const row of rows) {
      const note = row[side];
      if (!note) continue;
      const left = x(note.phase), right = x(note.extent);
      ctx.fillStyle = plotColors[row.kind];
      ctx.fillRect(left, y(note.pitch) - 2, Math.min(plotsize, Math.max(2, right - left)), 4);
    }
    if (Number.isFinite(phase)) {
      ctx.strokeStyle = side === state.side ? "#283739" : "#7f8e87";
      ctx.lineWidth = side === state.side ? 1.5 : 1;
      const px = x(clamp(phase, 0, 1));
      ctx.beginPath();
      ctx.moveTo(px, top);
      ctx.lineTo(px, floor);
      ctx.stroke();
    }
  }

  function paint(phase, force = false) {
    if (!force && Math.abs(phase - (state.lastPhase ?? -2)) < .012) return;
    state.lastPhase = phase;
    const rows = visibleRows();
    const pitches = rows.flatMap(row => [row.a?.pitch, row.b?.pitch]).filter(Number.isInteger);
    const low = pitches.length ? Math.min(...pitches) - 2 : 48;
    const high = pitches.length ? Math.max(...pitches) + 2 : 84;
    const ordered = [...rows].sort((a, b) => Number(b.kind === "shared") - Number(a.kind === "shared"));
    drawChart("a", ordered, low, high, phase);
    drawChart("b", ordered, low, high, phase);
  }

  function barPanel() {
    const bar = currentBar();
    $("comparison-heading").textContent = measureLabel(bar.aNumber) + " ↔ " + measureLabel(bar.bNumber);
    $("comparison-status").textContent = bar.confirmed
      ? bar.stats.matched + " linked pitches · " + bar.stats.exact + " same desk, onset and duration"
      : "Provisional link · independent attack lists";
    $("pair-stats").textContent = "A " + bar.aCount + " attacks · B " + bar.bCount + " attacks";
    for (const side of ["a", "b"]) {
      const label = side.toUpperCase() + " · " + measureLabel(bar[side + "Number"]);
      $("plot-label-" + side).textContent = label;
      $("canvas-" + side).setAttribute("aria-label", label + " written pitch and phase. A text table follows.");
    }
    eventRows();
    printedFiles();
    markRail();
    state.lastPhase = null;
  }

  function sideStart(side) {
    const phrase = currentPhrase();
    return side === "a" ? phrase.first : phrase.other;
  }

  function timeFor(side, phase) {
    const p = currentPhrase();
    return timeAt(currentTrack().cuts, sideStart(side), p.length, phase, currentTrack().clock);
  }

  function rangeOf() {
    return state.scope === "bar" ? [state.slot, state.slot + 1] : [0, currentPhrase().length];
  }

  function currentTime() {
    return state.pending === null ? audio.currentTime : state.pending;
  }

  function currentPhase(withTolerance = false) {
    const track = currentTrack();
    const second = currentTime();
    const phase = phaseAt(track.cuts, sideStart(state.side), currentPhrase().length, second, track.clock);
    const nearest = Math.round(phase);
    if (withTolerance && Math.abs(second - timeFor(state.side, nearest)) <= sampleTolerance(track.sampleRate)) {
      return nearest;
    }
    return phase;
  }

  function renderTransport() {
    if (!data.phrases.length) return;
    const [start, stop] = rangeOf();
    const phase = clamp(currentPhase(true), start, stop);
    seek.min = start;
    seek.max = stop;
    seek.value = phase;
    seek.setAttribute("aria-valuetext", measureLabel(currentBar()[state.side + "Number"]) + " · " +
      clockLabel(timeFor(state.side, phase)));
    $("time-a").textContent = "A · " + clockLabel(timeFor("a", phase));
    $("time-b").textContent = "B · " + clockLabel(timeFor("b", phase));
    $("timing-hint").textContent = currentTrack().hint;
    const playing = !audio.paused || state.resume;
    const label = playing ? "Pause" : "Play";
    $("play-text").textContent = label;
    $("play-icon").textContent = playing ? "Ⅱ" : "▶";
    $("play").setAttribute("aria-label", label);
    $("side-a").setAttribute("aria-pressed", String(state.side === "a"));
    $("side-b").setAttribute("aria-pressed", String(state.side === "b"));
    $("alternate").setAttribute("aria-pressed", String(state.alternate));
    paint(phase - state.slot);
  }

  function seekAbsolute(seconds) {
    const track = currentTrack();
    const t = clamp(seconds, 0, track.duration);
    if (state.tracksReady && audio.readyState > 0) {
      state.pending = null;
      audio.currentTime = t;
    } else state.pending = t;
    renderTransport();
  }

  function jump(phase) {
    const [start, stop] = rangeOf();
    seekAbsolute(timeFor(state.side, clamp(phase, start, stop)));
  }

  function selectSide(side) {
    if (side === state.side) return;
    const phase = currentPhase(true);
    state.side = side;
    status("");
    state.lastPhase = null;
    jump(phase);
  }

  function selectBar(index) {
    state.slot = clamp(index, 0, currentPhrase().length - 1);
    status("");
    barPanel();
    jump(state.slot);
    updateAddress();
  }

  function selectNote(side, note) {
    const track = currentTrack();
    const [start, stop] = rangeOf();
    const point = track.key === "readback" ? note.readbackCue : note.draftCue;
    state.side = side;
    state.lastPhase = null;
    status("");
    seekAbsolute(clamp(point - track.origin, timeFor(side, start), timeFor(side, stop)));
  }

  function shiftFilter(value) {
    state.chair = value;
    eventRows();
    printedFiles();
    state.lastPhase = null;
    renderTransport();
  }

  function loadTrack(index, phase, resume = false) {
    state.resume = false;
    audio.pause();
    state.track = index;
    state.tracksReady = false;
    state.pending = timeFor(state.side, phase);
    state.resume = resume;
    audio.src = currentTrack().url;
    audio.load();
    $("track").value = String(index);
    renderTransport();
  }

  function selectPhrase(index, slot) {
    const beginning = !audio.getAttribute("src");
    state.resume = false;
    audio.pause();
    state.phrase = index;
    state.slot = clamp(slot, 0, currentPhrase().length - 1);
    state.side = "a";
    status("");
    for (const [i, option] of [...phrases.children].entries()) {
      option.setAttribute("aria-pressed", String(index === i));
    }
    rebuildRail();
    setParts();
    barPanel();
    evidence();
    if (beginning) loadTrack(state.track, state.slot);
    else jump(state.slot);
    updateAddress();
  }

  function followPhase() {
    if (state.scope !== "phrase") return;
    const slot = clamp(Math.floor(currentPhase(true)), 0, currentPhrase().length - 1);
    if (slot !== state.slot) {
      state.slot = slot;
      barPanel();
    }
  }

  async function startAudio() {
    if (!state.tracksReady) {
      state.resume = true;
      renderTransport();
      return;
    }
    state.resume = false;
    try { await audio.play(); }
    catch {
      status("Could not play this local WAV. Check that the release's audio files are accessible.");
      renderTransport();
    }
  }

  function finishRange(restart = false) {
    const [start, stop] = rangeOf();
    if (state.alternate) {
      state.side = state.side === "a" ? "b" : "a";
      if (state.scope === "phrase" && state.slot !== 0) {
        state.slot = 0;
        barPanel();
      }
      state.lastPhase = null;
      jump(start);
      if (restart) startAudio();
    } else {
      state.resume = false;
      audio.pause();
      jump(stop);
    }
  }

  function positionUpdate() {
    if (!audio.paused && !audio.seeking && state.pending === null) {
      const [, end] = rangeOf();
      if (audio.currentTime + sampleTolerance(currentTrack().sampleRate) >= timeFor(state.side, end)) {
        finishRange();
      }
    }
    followPhase();
    renderTransport();
  }

  function animate() {
    state.frame = 0;
    if (audio.paused) return;
    positionUpdate();
    if (!audio.paused) state.frame = requestAnimationFrame(animate);
  }

  function togglePlay() {
    if (!audio.paused || state.resume) {
      state.resume = false;
      audio.pause();
      renderTransport();
      return;
    }
    const [start, stop] = rangeOf();
    const at = currentPhase(true);
    if (at < start || at >= stop) jump(start);
    status("");
    startAudio();
  }

  function toggleAlternate() {
    state.alternate = !state.alternate;
    renderTransport();
  }

  function renderAddress() {
    const query = new URLSearchParams(location.hash.slice(1));
    const jumpTo = (name, upper) => {
      const value = Number(query.get(name));
      return Number.isInteger(value) ? clamp(value - 1, 0, upper) : 0;
    };
    const phrase = jumpTo("phrase", data.phrases.length - 1);
    selectPhrase(phrase, jumpTo("pair", data.phrases[phrase].length - 1));
  }

  function bind() {
    $("play").addEventListener("click", togglePlay);
    $("side-a").addEventListener("click", () => selectSide("a"));
    $("side-b").addEventListener("click", () => selectSide("b"));
    $("alternate").addEventListener("click", toggleAlternate);
    $("track").addEventListener("change", () => {
      status("");
      loadTrack(Number($("track").value), currentPhase(true), !audio.paused || state.resume);
    });
    $("scope").addEventListener("change", () => {
      state.scope = $("scope").value;
      renderTransport();
    });
    $("bar-prev").addEventListener("click", () => selectBar(state.slot - 1));
    $("bar-next").addEventListener("click", () => selectBar(state.slot + 1));
    $("chair-filter").addEventListener("change", () => shiftFilter($("chair-filter").value));
    $("differences").addEventListener("click", () => {
      state.differences = !state.differences;
      eventRows();
    });
    seek.addEventListener("input", () => {
      const phase = Number(seek.value);
      if (state.scope === "phrase") {
        const index = clamp(Math.floor(phase), 0, currentPhrase().length - 1);
        if (state.slot !== index) {
          state.slot = index;
          barPanel();
        }
      }
      jump(phase);
    });
    seek.addEventListener("change", updateAddress);
    for (const side of ["a", "b"]) {
      const canvas = $("canvas-" + side);
      canvas.addEventListener("click", event => {
        const bounds = canvas.getBoundingClientRect();
        const phase = clamp((event.clientX - bounds.left - leftPad) / (bounds.width - leftPad - rightPad), 0, .999);
        state.side = side;
        state.lastPhase = null;
        jump(state.slot + phase);
      });
    }
    audio.addEventListener("loadedmetadata", () => {
      state.tracksReady = true;
      const take = state.pending ?? timeFor(state.side, state.slot);
      const resume = state.resume;
      state.resume = false;
      seekAbsolute(take);
      if (resume) startAudio();
    });
    audio.addEventListener("play", () => {
      renderTransport();
      if (!state.frame) state.frame = requestAnimationFrame(animate);
    });
    audio.addEventListener("pause", renderTransport);
    audio.addEventListener("timeupdate", positionUpdate);
    audio.addEventListener("ended", () => finishRange(true));
    audio.addEventListener("error", () => {
      state.resume = false;
      status("The browser could not load this local WAV.");
      renderTransport();
    });
    window.addEventListener("resize", () => {
      markRail();
      state.lastPhase = null;
      renderTransport();
    });
    window.addEventListener("hashchange", renderAddress);
    document.addEventListener("keydown", event => {
      if (event.ctrlKey || event.metaKey || event.altKey || event.defaultPrevented) return;
      if (event.target.closest("input, select, textarea, [contenteditable]")) return;
      if (event.key === " " && event.target.closest("button, a, summary")) return;
      const keys = {
        " ": togglePlay,
        a: () => selectSide("a"),
        b: () => selectSide("b"),
        l: toggleAlternate,
        ArrowLeft: () => selectBar(state.slot - 1),
        ArrowRight: () => selectBar(state.slot + 1)
      };
      const action = keys[event.key.length === 1 ? event.key.toLowerCase() : event.key];
      if (typeof action === "function") {
        event.preventDefault();
        action();
      }
    });
  }

  $("composer").textContent = data.composer;
  $("work-title").textContent = data.title;
  $("work-subtitle").textContent = data.movement + " · Automatic study draft";
  writeCredits();
  if (!data.phrases.length) {
    $("empty").hidden = false;
    return;
  }
  $("desk").hidden = false;
  $("track").replaceChildren(...data.tracks.map((track, i) => new Option(track.label, i)));
  hypothesisOptions();
  bind();
  renderAddress();
})();
