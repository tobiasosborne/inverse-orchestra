"use strict";

(() => {
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

  function locate(xs, x) {
    let lo = 0, hi = xs.length - 1;
    while (lo + 1 < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (xs[mid] <= x) lo = mid;
      else hi = mid;
    }
    return lo;
  }

  function interpolate(xs, ys, x) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs.at(-1)) return ys.at(-1);
    const lo = locate(xs, x);
    return ys[lo] + (ys[lo + 1] - ys[lo]) * ((x - xs[lo]) / (xs[lo + 1] - xs[lo]));
  }

  function nativeTime(data, side, master) {
    return side === "a" ? master : interpolate(data.alignment.left, data.alignment.right, master);
  }

  function masterTime(data, side, recording) {
    return side === "a" ? recording : interpolate(data.alignment.right, data.alignment.left, recording);
  }

  function mediaTime(data, side, mode, master) {
    const recording = nativeTime(data, side, master);
    if (mode === "recording") return recording;
    const {clock, readbackClock} = data.sides[side];
    const tick = interpolate(clock.seconds, clock.ticks, recording);
    return interpolate(readbackClock.ticks, readbackClock.seconds, tick);
  }

  function fromMediaTime(data, side, mode, audioTime) {
    if (mode === "recording") return masterTime(data, side, audioTime);
    const {clock, readbackClock} = data.sides[side];
    const tick = interpolate(readbackClock.seconds, readbackClock.ticks, audioTime);
    return masterTime(data, side, interpolate(clock.ticks, clock.seconds, tick));
  }

  function measure(clock, recording, precision = 0) {
    const t = recording + precision;
    if (t < clock.seconds[0]) return {index: null, phase: null, place: "before"};
    if (t >= clock.seconds.at(-1)) return {index: null, phase: null, place: "after"};
    const tick = interpolate(clock.seconds, clock.ticks, t);
    const index = locate(clock.barTicks, tick);
    const phase = (tick - clock.barTicks[index]) / (clock.barTicks[index + 1] - clock.barTicks[index]);
    return {index, phase, place: "within"};
  }

  function clockLabel(time) {
    const hundredths = Math.round(Math.max(0, time) * 100);
    const minutes = Math.floor(hundredths / 6000);
    return minutes + ":" + String(Math.floor(hundredths / 100) % 60).padStart(2, "0") + "." +
      String(hundredths % 100).padStart(2, "0");
  }

  function supportLevel(match, baseline) {
    if (match < .58 || match - baseline < .025) return "weaker";
    if (match >= .70 && match - baseline >= .10) return "stronger";
    return "mixed";
  }

  if (typeof module !== "undefined") {
    module.exports = {interpolate, nativeTime, masterTime, mediaTime, fromMediaTime, measure, clockLabel, supportLevel};
  }
  if (typeof document === "undefined") return;

  const $ = id => document.getElementById(id);
  const data = JSON.parse($("duo-data").textContent);
  const audio = $("audio");
  const seek = $("seek");
  const chart = $("chart");
  const state = {
    side: "a", mode: "recording", time: data.windows.recording[0],
    in: null, out: null, loop: false, pending: null, resume: false, ready: false, frame: 0,
    lastPlot: null, cards: {a: {key: "", system: null}, b: {key: "", system: null}}
  };
  const edges = [data.alignment.left[0], data.alignment.left.at(-1)];
  const kindLabels = {
    system: "Printed system number", rehearsal: "Printed rehearsal mark", range: "Page range",
    opening: "Draft opening", between: "Between printed labels",
  };

  function make(tag, label, cls) {
    const element = document.createElement(tag);
    if (label !== null && label !== undefined) element.textContent = label;
    if (cls) element.className = cls;
    return element;
  }

  function link(label, url) {
    const element = make("a", label);
    element.href = url;
    element.target = "_blank";
    element.rel = "noopener";
    return element;
  }

  function status(text = "") {
    $("notice").textContent = text;
    $("notice").hidden = !text;
  }

  function writeCredits() {
    $("credits").replaceChildren(...["a", "b"].map(side => {
      const a = data.sides[side].credit;
      const box = make("section");
      const title = make("strong", a.performers, "ink-" + side);
      const source = make("p");
      source.append(link(a.sourceLabel, a.source));
      if (a.license) source.append(" · ", link(a.license, a.licenseUrl));
      box.append(title, make("p", a.credit), source);
      return box;
    }));
    $("credits").append(make("p", "Transcriptions and renders by Inverse Orchestra."));
  }

  function activeTrack() {
    return data.sides[state.side].media[state.mode];
  }

  function bounds(mode = state.mode) {
    return data.windows[mode];
  }

  function loopWindow() {
    const window = bounds();
    if (state.in === null || state.out === null) return null;
    const lo = Math.max(window[0], state.in), hi = Math.min(window[1], state.out);
    return hi - lo >= .18 ? [lo, hi] : null;
  }

  function updateAddress() {
    history.replaceState(null, "", "#t=" + state.time.toFixed(3));
  }

  function activeMeasure(side) {
    return measure(data.sides[side].clock, nativeTime(data, side, state.time));
  }

  function updateCard(side) {
    const model = data.sides[side];
    const p = activeMeasure(side);
    const slot = p.index;
    const card = state.cards[side];
    const place = slot === null ? null : model.mapping[slot];
    const b = slot === null ? null : model.measures[slot];
    const key = slot === null ? p.place : String(slot);
    $("card-" + side).dataset.active = String(state.side === side);
    if (card.key === key) return;
    card.key = key;
    const pageIndex = place ? place.page : p.place === "after" ? model.pages.length - 1 : 0;
    const page = model.pages[pageIndex];
    const image = $("image-" + side);
    const preview = $("preview-" + side);
    const input = $("bar-" + side);
    const target = new URL(page.url, location.href).href;
    $("bar-loop-" + side).disabled = slot === null;
    if (document.activeElement !== input) input.value = b === null ? "" : String(b.number);
    if (image.src !== target) {
      image.width = page.pixels[0];
      image.height = page.pixels[1];
      image.src = page.url;
      image.alt = model.credit.label + ", conductor page " + (pageIndex + 1);
      preview.scrollTop = 0;
      card.system = null;
    }
    if (place) {
      const system = page.anchors.filter(mark => mark.kind === "system" && mark.bar <= slot).at(-1);
      if (system && card.system !== system.bar) {
        card.system = system.bar;
        preview.scrollTop = Math.max(0, image.offsetHeight * system.box[1] - 18);
      }
    }
    const meter = b ? (b.number === 0 ? "Pickup" : b.meter.join("/")) + " · " : "";
    $("page-status-" + side).textContent = meter + (place
      ? "Page " + (pageIndex + 1) + " · " + kindLabels[place.kind]
      : p.place === "before" ? "Before the first written measure"
        : p.place === "after" ? "After the final written measure" : "Printed page unverified");
    const desk = model.desk + "#movement=" + encodeURIComponent(model.deskKey) +
      (b ? "&bar=" + encodeURIComponent(b.number) : "");
    $("links-" + side).replaceChildren(
      link("Open full desk", desk),
      link("Conductor PDF", model.pdf + (place ? "#page=" + (pageIndex + 1) : "")),
      link("MusicXML", model.musicxml)
    );
  }

  const graph = {
    base: document.createElement("canvas"),
    left: 36, right: 12, top: 10, bottom: 105,
    width: 0, height: 0, ratio: 1
  };
  const chartX = time => graph.left + (graph.width - graph.left - graph.right) *
    (time - edges[0]) / (edges[1] - edges[0]);

  function drawBase() {
    graph.width = chart.clientWidth;
    graph.height = chart.clientHeight;
    if (!graph.width || !graph.height) return;
    graph.ratio = Math.min(2, window.devicePixelRatio || 1);
    chart.width = graph.base.width = Math.round(graph.width * graph.ratio);
    chart.height = graph.base.height = Math.round(graph.height * graph.ratio);
    graph.bottom = graph.height - 27;
    const ctx = graph.base.getContext("2d");
    ctx.setTransform(graph.ratio, 0, 0, graph.ratio, 0, 0);
    ctx.clearRect(0, 0, graph.width, graph.height);
    const {seconds, delta, match, offsetBaseline} = data.plot;
    const finite = delta.filter(Number.isFinite);
    const low = Math.min(-1, ...finite), high = Math.max(1, ...finite);
    const pad = (high - low) * .06;
    const y = n => graph.bottom - (graph.bottom - graph.top) * (n - low + pad) / (high - low + pad * 2);

    ctx.fillStyle = "#ebdddf";
    for (const range of data.review) {
      ctx.fillRect(chartX(range.start), graph.top, chartX(range.stop) - chartX(range.start), graph.bottom - graph.top);
    }

    ctx.font = "10px system-ui, sans-serif";
    ctx.fillStyle = "#536064";
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    const verticalStep = Math.max(1, Math.ceil((high - low) / 4));
    for (let i = Math.ceil(low / verticalStep) * verticalStep; i <= high; i += verticalStep) {
      const ordinate = y(i);
      ctx.strokeStyle = i === 0 ? "#8d9996" : "#dfded6";
      ctx.beginPath();
      ctx.moveTo(graph.left, ordinate);
      ctx.lineTo(graph.width - graph.right, ordinate);
      ctx.stroke();
      ctx.fillText((i > 0 ? "+" : "") + i, graph.left - 5, ordinate + 3);
    }

    ctx.textAlign = "center";
    const pace = graph.width >= 460 ? 120 : 180;
    ctx.fillStyle = "#536064";
    for (let i = Math.ceil(edges[0] / pace) * pace; i <= edges[1]; i += pace) {
      const x = chartX(i);
      ctx.fillText(clockLabel(i).split(".")[0], x, graph.height - 4);
    }

    ctx.strokeStyle = "#674972";
    ctx.lineWidth = 1.65;
    ctx.beginPath();
    let active = false;
    for (const [i, value] of delta.entries()) {
      if (value === null) {
        active = false;
      } else {
        if (active) ctx.lineTo(chartX(seconds[i]), y(value));
        else ctx.moveTo(chartX(seconds[i]), y(value));
        active = true;
      }
    }
    ctx.stroke();
    for (let i = 0; i < seconds.length - 1; i++) {
      const level = supportLevel(match[i], offsetBaseline[i]);
      ctx.fillStyle = level === "weaker" ? "#c29a61" : level === "mixed" ? "#d8d1b8" : "#cfddd1";
      const x = chartX(seconds[i]);
      ctx.fillRect(x, graph.bottom + 5, Math.max(.7, chartX(seconds[i + 1]) - x), 5);
    }
    state.lastPlot = null;
  }

  function paint() {
    if (!graph.width || !graph.height) return;
    const px = chartX(state.time);
    if (state.lastPlot !== null && Math.abs(state.lastPlot - px) < .15) return;
    state.lastPlot = px;
    const ctx = chart.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, chart.width, chart.height);
    ctx.drawImage(graph.base, 0, 0);
    ctx.setTransform(graph.ratio, 0, 0, graph.ratio, 0, 0);
    const loop = state.loop ? loopWindow() : null;
    if (loop) {
      ctx.fillStyle = "#26657226";
      ctx.fillRect(chartX(loop[0]), graph.top, chartX(loop[1]) - chartX(loop[0]), graph.bottom - graph.top);
    }
    ctx.strokeStyle = state.side === "a" ? "#155562" : "#854739";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(px, 4);
    ctx.lineTo(px, graph.bottom + 10);
    ctx.stroke();
  }

  function updateComparison() {
    const a = activeMeasure("a"), b = activeMeasure("b");
    const paired = $("paired-bars");
    paired.hidden = a.index === null || b.index === null;
    if (!paired.hidden) {
      const label = (side, p) => {
        const n = data.sides[side].measures[p.index].number;
        return n === 0 ? "pickup" : "measure " + n;
      };
      paired.textContent = "A " + label("a", a) + " · B " + label("b", b);
    }
    let result;
    if (a.index === null || b.index === null) {
      result = state.time < data.windows.written[0] ? "Before common score coverage" : "Beyond common score coverage";
    } else {
      const delta = b.index + b.phase - a.index - a.phase;
      const magnitude = Math.abs(delta);
      result = magnitude < .05 ? "Clocks within 0.1 measure"
        : "B " + (delta > 0 ? "ahead " : "behind ") + magnitude.toFixed(1) + " measures";
    }
    $("delta").textContent = result;
    const plot = data.plot;
    const quality = interpolate(plot.seconds, plot.match, state.time);
    const base = interpolate(plot.seconds, plot.offsetBaseline, state.time);
    const level = supportLevel(quality, base);
    $("support").dataset.level = level;
    $("support").textContent = level[0].toUpperCase() + level.slice(1) + " local waveform support";
    $("support-details").textContent = "Local waveform-feature similarity: " + quality.toFixed(2) +
      ". Fixed-offset baseline: " + base.toFixed(2) + ". Both use a " + plot.supportWindowSeconds +
      "-second time average. These values describe feature agreement on a 0–1 scale.";
    for (const [i, button] of [...$("review-points").children].entries()) {
      const active = state.time >= data.review[i].start && state.time <= data.review[i].stop;
      if (active) button.setAttribute("aria-current", "true");
      else button.removeAttribute("aria-current");
    }
  }

  function render() {
    seek.min = bounds()[0];
    seek.max = bounds()[1];
    seek.value = state.time;
    seek.setAttribute("aria-valuetext", "DuPage " + clockLabel(state.time));
    $("time-a").textContent = "A · " + clockLabel(state.time);
    $("time-b").textContent = "B · " + clockLabel(nativeTime(data, "b", state.time));
    const loop = loopWindow();
    const hint = state.mode === "readback" ? "Shared written range · original time axis" : "DuPage time axis";
    $("range-label").textContent = loop ? (state.loop ? "Loop " : "Marked ") + clockLabel(loop[0]) +
      "–" + clockLabel(loop[1]) : state.in !== null ? "In " + clockLabel(state.in) :
      state.out !== null ? "Out " + clockLabel(state.out) : hint;
    const playing = !audio.paused || state.resume;
    $("play-text").textContent = playing ? "Pause" : "Play";
    $("play-icon").textContent = playing ? "Ⅱ" : "▶";
    $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
    $("take-a").setAttribute("aria-pressed", String(state.side === "a"));
    $("take-b").setAttribute("aria-pressed", String(state.side === "b"));
    $("loop").setAttribute("aria-pressed", String(state.loop));
    updateComparison();
    updateCard("a");
    updateCard("b");
    paint();
  }

  function jump(time, manual = false) {
    const window = bounds();
    state.time = clamp(time, ...window);
    if (manual && Math.abs(state.time - time) > .001) {
      status("That moment falls outside this audio mode's shared range. Playback moved to its edge.");
    }
    if (manual && state.loop) {
      const loop = loopWindow();
      if (!loop || state.time < loop[0] || state.time >= loop[1]) {
        state.loop = false;
        state.lastPlot = null;
      }
    }
    if (state.ready && audio.readyState > 0) {
      state.pending = null;
      audio.currentTime = mediaTime(data, state.side, state.mode, state.time);
    } else state.pending = state.time;
    render();
  }

  async function startAudio() {
    if (!state.ready) {
      state.resume = true;
      render();
      return;
    }
    state.resume = false;
    try { await audio.play(); }
    catch {
      status("Could not play this local WAV. Check that the release's audio files are accessible.");
      render();
    }
  }

  function loadMedia(side, mode, keepPlaying = false) {
    if (keepPlaying && state.ready && !audio.paused && !audio.seeking) {
      state.time = clamp(fromMediaTime(data, state.side, state.mode, audio.currentTime), ...bounds());
    }
    state.resume = false;
    audio.pause();
    state.side = side;
    state.mode = mode;
    state.ready = false;
    const old = state.time;
    state.time = clamp(state.time, ...bounds());
    state.pending = state.time;
    if (state.loop && !loopWindow()) state.loop = false;
    state.resume = keepPlaying;
    state.lastPlot = null;
    audio.src = activeTrack().url;
    audio.load();
    $("track").value = state.mode;
    status(Math.abs(old - state.time) > .001
      ? "The current point lies outside the shared written range. Playback moved to its edge." : "");
    render();
  }

  function chooseSide(side) {
    if (side !== state.side) loadMedia(side, state.mode, !audio.paused || state.resume);
  }

  function togglePlay() {
    if (!audio.paused || state.resume) {
      state.resume = false;
      audio.pause();
      render();
      return;
    }
    const range = (state.loop && loopWindow()) || bounds();
    if (state.time < range[0] || state.time >= range[1]) jump(range[0]);
    status("");
    startAudio();
  }

  function switchBoundary(kind) {
    if (kind === "in") {
      state.in = state.time;
      if (state.out !== null && state.out <= state.in) state.out = null;
    } else {
      state.out = state.time;
      if (state.in !== null && state.in >= state.out) state.in = null;
    }
    if (state.loop && !loopWindow()) state.loop = false;
    state.lastPlot = null;
    status("");
    render();
  }

  function seekMeasure(side, label) {
    const model = data.sides[side];
    const i = label - model.measures[0].number;
    if (!Number.isInteger(i) || i < 0 || i >= model.measures.length) {
      status("Enter a measure number present in the selected score.");
      return;
    }
    const second = interpolate(model.clock.ticks, model.clock.seconds, model.clock.barTicks[i]);
    const domain = side === "a" ? data.alignment.left : data.alignment.right;
    if (second < domain[0] || second > domain.at(-1)) {
      status("This measure falls outside the waveform alignment.");
      return;
    }
    status("");
    jump(masterTime(data, side, second), true);
    updateAddress();
  }

  function loopMeasure(side) {
    const p = activeMeasure(side);
    if (p.index === null) {
      status("Select a point within a written measure.");
      return;
    }
    const clock = data.sides[side].clock;
    const first = interpolate(clock.ticks, clock.seconds, clock.barTicks[p.index]);
    const last = interpolate(clock.ticks, clock.seconds, clock.barTicks[p.index + 1]);
    const markers = [masterTime(data, side, first), masterTime(data, side, last)];
    state.in = markers[0];
    state.out = markers[1];
    const range = loopWindow();
    state.lastPlot = null;
    if (!range) {
      state.loop = false;
      status("This measure has too little shared audio for a loop.");
      render();
      return;
    }
    state.loop = true;
    status("");
    jump(range[0]);
    updateAddress();
  }

  function toggleLoop() {
    if (state.in === null && state.out === null) {
      loopMeasure(state.side);
      return;
    }
    const range = loopWindow();
    if (!range) {
      status("Set two loop points at least 0.18 seconds apart in the shared range.");
      return;
    }
    status("");
    state.loop = !state.loop;
    state.lastPlot = null;
    if (state.loop && (state.time < range[0] || state.time >= range[1])) jump(range[0]);
    else render();
  }

  function advance() {
    if (audio.paused || audio.seeking || !state.ready || state.pending !== null) return;
    const loop = state.loop ? loopWindow() : null;
    const range = loop || bounds();
    const finish = mediaTime(data, state.side, state.mode, range[1]);
    const tolerance = 1 / activeTrack().sampleRate + .000001;
    if (audio.currentTime + tolerance >= finish) {
      if (loop) jump(loop[0]);
      else {
        audio.pause();
        jump(range[1]);
      }
    } else {
      state.time = clamp(fromMediaTime(data, state.side, state.mode, audio.currentTime), ...bounds());
      render();
    }
  }

  function animate() {
    state.frame = 0;
    if (audio.paused) return;
    advance();
    if (!audio.paused) state.frame = requestAnimationFrame(animate);
  }

  function setFromHash() {
    const raw = new URLSearchParams(location.hash.slice(1)).get("t");
    const t = raw === null ? bounds()[0] : Number(raw);
    if (Number.isFinite(t)) jump(t, true);
  }

  function bind() {
    $("play").addEventListener("click", togglePlay);
    $("take-a").addEventListener("click", () => chooseSide("a"));
    $("take-b").addEventListener("click", () => chooseSide("b"));
    $("track").addEventListener("change", () => loadMedia(state.side, $("track").value, !audio.paused || state.resume));
    $("mark-in").addEventListener("click", () => switchBoundary("in"));
    $("mark-out").addEventListener("click", () => switchBoundary("out"));
    $("loop").addEventListener("click", toggleLoop);
    seek.addEventListener("input", () => { status(""); jump(Number(seek.value), true); });
    seek.addEventListener("change", updateAddress);
    chart.addEventListener("click", event => {
      const x = event.clientX - chart.getBoundingClientRect().left;
      const t = edges[0] + (edges[1] - edges[0]) * (x - graph.left) / (graph.width - graph.left - graph.right);
      status("");
      jump(clamp(t, ...edges), true);
      updateAddress();
    });
    for (const side of ["a", "b"]) {
      const input = $("bar-" + side);
      const measures = data.sides[side].measures;
      input.min = measures[0].number;
      input.max = measures.at(-1).number;
      input.addEventListener("change", () => seekMeasure(side, input.valueAsNumber));
      input.addEventListener("keydown", event => { if (event.key === "Enter") input.blur(); });
      input.addEventListener("blur", () => {
        const i = activeMeasure(side).index;
        input.value = i === null ? "" : measures[i].number;
      });
      $("bar-loop-" + side).addEventListener("click", () => loopMeasure(side));
    }
    $("review-points").replaceChildren(...data.review.map(range => {
      const button = make("button", clockLabel(range.start).split(".")[0] + "–" +
        clockLabel(range.stop).split(".")[0], "review-button");
      button.type = "button";
      button.addEventListener("click", () => {
        status("");
        jump(range.start, true);
        updateAddress();
      });
      return button;
    }));
    audio.addEventListener("loadedmetadata", () => {
      if (Math.abs(audio.duration - activeTrack().duration) > .05) {
        state.resume = false;
        status("The opened WAV duration differs from the released file.");
        render();
        return;
      }
      state.ready = true;
      const t = state.pending ?? state.time;
      const resume = state.resume;
      state.resume = false;
      jump(t);
      if (resume) startAudio();
    });
    audio.addEventListener("play", () => {
      render();
      if (!state.frame) state.frame = requestAnimationFrame(animate);
    });
    audio.addEventListener("pause", render);
    audio.addEventListener("timeupdate", advance);
    audio.addEventListener("ended", () => {
      const loop = state.loop ? loopWindow() : null;
      if (loop) {
        jump(loop[0]);
        startAudio();
      } else jump(bounds()[1]);
    });
    audio.addEventListener("error", () => {
      state.ready = false;
      state.resume = false;
      status("The browser could not load this local WAV.");
      render();
    });
    window.addEventListener("resize", () => { drawBase(); render(); });
    window.addEventListener("hashchange", setFromHash);
    document.addEventListener("keydown", event => {
      if (event.ctrlKey || event.metaKey || event.altKey || event.defaultPrevented) return;
      if (event.target.closest("input, select, textarea, [contenteditable]")) return;
      if (event.key === " " && event.target.closest("button, a, summary")) return;
      const skip = amount => { jump(state.time + amount, true); updateAddress(); };
      const keys = {
        " ": togglePlay, a: () => chooseSide("a"), b: () => chooseSide("b"),
        ArrowLeft: () => skip(-5), ArrowRight: () => skip(5),
        "[": () => switchBoundary("in"), "]": () => switchBoundary("out"), l: toggleLoop
      };
      const action = keys[event.key.length === 1 ? event.key.toLowerCase() : event.key];
      if (typeof action === "function") {
        event.preventDefault();
        action();
      }
    });
  }

  writeCredits();
  bind();
  drawBase();
  setFromHash();
  loadMedia("a", "recording");
})();
