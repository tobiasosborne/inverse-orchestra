"use strict";

(() => {
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  const modes = ["original", "performance", "readback"];
  const labels = {
    original: "Original concert", performance: "Measured performance", readback: "Written readback"
  };

  function gainDb(db) {
    return 10 ** (clamp(db, -36, 0) / 20);
  }

  function mixTargets(preset, attenuation) {
    return {
      solo: preset === "orchestra" ? 0 : gainDb(attenuation.solo),
      orchestra: preset === "solo" ? 0 : gainDb(attenuation.orchestra)
    };
  }

  function measureAt(times, first, time) {
    if (time < times[0] || time >= times.at(-1)) return null;
    let lo = 0, hi = times.length - 1;
    while (lo + 1 < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (times[mid] <= time) lo = mid;
      else hi = mid;
    }
    return lo + first;
  }

  function timeText(value, precise = true) {
    const ticks = Math.round(Math.max(0, value) * 100);
    const whole = Math.floor(ticks / 100);
    const minutes = Math.floor(whole / 60);
    const seconds = String(whole % 60).padStart(2, "0");
    const hundredths = precise ? "." + String(ticks % 100).padStart(2, "0") : "";
    return minutes + ":" + seconds + hundredths;
  }

  if (typeof module !== "undefined") module.exports = {gainDb, mixTargets, measureAt, timeText};
  if (typeof document === "undefined") return;

  const $ = id => document.getElementById(id);
  const data = JSON.parse($("voice-data").textContent);
  const pendingPackets = new Map();
  window.voiceDeskAudio = (key, payload) => {
    const packet = pendingPackets.get(key);
    if (!packet) return;
    pendingPackets.delete(key);
    try {
      let bytes;
      if (typeof Uint8Array.fromBase64 === "function") {
        bytes = Uint8Array.fromBase64(payload);
      } else {
        const values = atob(payload);
        bytes = new Uint8Array(values.length);
        for (let i = 0; i < values.length; i++) bytes[i] = values.charCodeAt(i);
      }
      if (String.fromCharCode(...bytes.slice(0, 4)) !== "fLaC") throw new Error("Missing FLAC header");
      packet.resolve(bytes.buffer);
    } catch (error) {
      packet.reject(error);
    }
  };

  function loadPacket(asset) {
    return new Promise((resolve, reject) => {
      const element = document.createElement("script");
      pendingPackets.set(asset.key, {resolve, reject});
      const fail = () => {
        pendingPackets.delete(asset.key);
        element.remove();
        reject(new Error("Cannot open the local audio data for " + asset.key));
      };
      element.addEventListener("error", fail, {once: true});
      element.addEventListener("load", () => {
        if (pendingPackets.has(asset.key)) fail();
        else element.remove();
      }, {once: true});
      element.src = asset.url;
      document.head.append(element);
    });
  }

  function ramp(parameter, target, time, hard) {
    if (typeof parameter.cancelAndHoldAtTime === "function") parameter.cancelAndHoldAtTime(time);
    else {
      const level = parameter.value;
      parameter.cancelScheduledValues(time);
      parameter.setValueAtTime(level, time);
    }
    if (hard) parameter.setValueAtTime(target, time);
    else parameter.linearRampToValueAtTime(target, time + .018);
  }

  class Playback {
    constructor(rate) {
      this.rate = rate;
      this.context = null;
      this.anchor = null;
      this.sources = [];
      this.tracks = [];
      this.buses = new Map();
      this.analyser = null;
      this.samples = new Float32Array(512);
    }

    async activate() {
      if (!this.context) {
        const AudioContext = window.AudioContext || window.webkitAudioContext;
        if (!AudioContext) throw new Error("This browser does not support Web Audio");
        try {
          this.context = new AudioContext({sampleRate: this.rate, latencyHint: "interactive"});
        } catch (error) {
          if (error.name !== "NotSupportedError") throw error;
          this.context = new AudioContext();
        }
      }
      await this.context.resume();
    }

    async prepare(take, onProgress) {
      this.release();
      const decoded = [];
      for (const mode of modes) {
        for (const [role, asset] of Object.entries(take.media[mode].assets)) {
          const bytes = await loadPacket(asset);
          const buffer = await this.context.decodeAudioData(bytes);
          if (buffer.numberOfChannels !== 2 ||
              Math.abs(buffer.duration - take.media[mode].duration) > 2 / this.context.sampleRate) {
            throw new Error("The audio buffer differs from the verified release timeline");
          }
          decoded.push({mode, role, buffer});
          onProgress(decoded.length);
        }
      }
      this.analyser = this.context.createAnalyser();
      this.analyser.fftSize = this.samples.length;
      this.analyser.connect(this.context.destination);
      for (const mode of modes) {
        const node = this.context.createGain();
        node.connect(this.analyser);
        this.buses.set(mode, node);
      }
      this.tracks = decoded.map(track => {
        const gain = this.context.createGain();
        gain.connect(this.buses.get(track.mode));
        return {...track, gain};
      });
    }

    update(mode, preset, attenuation, hard = false) {
      const time = this.context.currentTime;
      const targets = mixTargets(preset, attenuation);
      for (const [name, bus] of this.buses) ramp(bus.gain, name === mode ? 1 : 0, time, hard);
      for (const track of this.tracks) {
        ramp(track.gain.gain, track.role === "concert" ? 1 : targets[track.role], time, hard);
      }
    }

    start(position, mode, preset, attenuation) {
      this.stop();
      this.update(mode, preset, attenuation, true);
      const time = this.context.currentTime + .012;
      this.anchor = {time, position};
      for (const track of this.tracks) {
        if (position >= track.buffer.duration) continue;
        const source = this.context.createBufferSource();
        source.buffer = track.buffer;
        source.connect(track.gain);
        source.start(time, position);
        this.sources.push(source);
      }
    }

    time() {
      return this.anchor.position + Math.max(0, this.context.currentTime - this.anchor.time);
    }

    peak() {
      if (!this.analyser || this.anchor === null) return 0;
      this.analyser.getFloatTimeDomainData(this.samples);
      let peak = 0;
      for (const value of this.samples) peak = Math.max(peak, Math.abs(value));
      return Math.min(1, peak);
    }

    stop() {
      for (const source of this.sources) {
        source.stop();
        source.disconnect();
      }
      this.sources.length = 0;
      this.anchor = null;
    }

    release() {
      this.stop();
      for (const track of this.tracks) track.gain.disconnect();
      for (const bus of this.buses.values()) bus.disconnect();
      if (this.analyser) this.analyser.disconnect();
      this.tracks.length = 0;
      this.buses.clear();
      this.analyser = null;
    }
  }

  const audio = new Playback(data.sampleRate);
  const state = {
    take: "amsterdam", mode: "performance", previous: "original", position: 0,
    preset: "both", attenuation: {solo: 0, orchestra: 0}, playing: false, ready: false,
    loading: false, animation: 0, zoom: 24, viewStart: 0, follow: true, selected: null, lastNote: null,
  };
  const take = () => data.takes[state.take];
  const extent = () => Math.max(...modes.map(mode => take().media[mode].duration));
  const series = () => state.mode === "readback" ? "readback" : "performance";

  function make(tag, label, cls) {
    const el = document.createElement(tag);
    if (label !== null && label !== undefined) el.textContent = label;
    if (cls) el.className = cls;
    return el;
  }

  function link(label, url) {
    const el = make("a", label);
    el.href = url;
    el.target = "_blank";
    el.rel = "noopener";
    return el;
  }

  function status(text = "") {
    $("notice").textContent = text;
    $("notice").hidden = !text;
  }

  const chart = $("chart");
  const graph = {
    backing: document.createElement("canvas"), width: 0, height: 0, ratio: 1,
    left: 43, right: 12, top: 13, floor: 144,
    begin: 0, stop: 24, low: 48, high: 72, events: [], lastX: null,
  };
  const chartX = time => graph.left + (graph.width - graph.left - graph.right) *
    (time - graph.begin) / (graph.stop - graph.begin);
  const chartY = pitch => graph.floor - (graph.floor - graph.top) *
    (pitch - graph.low) / (graph.high - graph.low);
  const laneShift = lane => lane === "performance" ? -3 : 3;

  function windowSpan() {
    return state.zoom ? Math.min(state.zoom, extent()) : extent();
  }

  function setView(start) {
    state.viewStart = clamp(start, 0, Math.max(0, extent() - windowSpan()));
    drawContour();
  }

  function adjustView(t) {
    const span = windowSpan();
    if (t < state.viewStart || t >= state.viewStart + span) {
      setView(t - span * .12);
    }
  }

  function drawContour() {
    graph.width = chart.clientWidth;
    graph.height = chart.clientHeight;
    if (!graph.width || !graph.height) return;
    graph.begin = state.viewStart;
    graph.stop = graph.begin + windowSpan();
    graph.floor = graph.height - 23;
    graph.ratio = Math.min(2, window.devicePixelRatio || 1);
    chart.width = graph.backing.width = Math.round(graph.width * graph.ratio);
    chart.height = graph.backing.height = Math.round(graph.height * graph.ratio);
    const ctx = graph.backing.getContext("2d");
    ctx.setTransform(graph.ratio, 0, 0, graph.ratio, 0, 0);
    ctx.clearRect(0, 0, graph.width, graph.height);

    graph.events = ["performance", "readback"].flatMap(lane =>
      take().notes[lane].filter(note => note.stop > graph.begin && note.start < graph.stop)
        .map(note => ({lane, note})));
    const pitches = [...new Set(graph.events.map(item => item.note.pitch))];
    graph.low = pitches.length ? Math.min(...pitches) - 2 : 48;
    graph.high = pitches.length ? Math.max(...pitches) + 2 : 72;
    ctx.font = "11px system-ui, sans-serif";
    ctx.strokeStyle = "#e3dcd4";
    ctx.fillStyle = "#655a64";
    ctx.lineWidth = 1;
    ctx.textAlign = "center";
    const span = graph.stop - graph.begin;
    const target = span / Math.max(2, (graph.width - graph.left) / 80);
    const tick = [1, 2, 5, 10, 15, 20, 30, 60, 120].find(x => x >= target) || 120;
    for (let t = Math.ceil(graph.begin / tick) * tick; t <= graph.stop; t += tick) {
      const x = chartX(t);
      ctx.beginPath();
      ctx.moveTo(x, graph.top);
      ctx.lineTo(x, graph.floor);
      ctx.stroke();
      ctx.fillText(timeText(t, false), x, graph.height - 6);
    }
    ctx.textAlign = "right";
    let previousY = graph.height + 8;
    for (const pitch of pitches.sort((a, b) => a - b)) {
      const y = chartY(pitch);
      if (previousY - y >= 14) {
        const label = graph.events.find(item => item.note.pitch === pitch).note.label;
        ctx.fillText(label, graph.left - 5, y + 3);
        ctx.beginPath();
        ctx.moveTo(graph.left, y);
        ctx.lineTo(graph.width - graph.right, y);
        ctx.stroke();
        previousY = y;
      }
    }
    for (const {lane, note} of graph.events) {
      const x = chartX(Math.max(graph.begin, note.start));
      const end = chartX(Math.min(graph.stop, note.stop));
      const y = chartY(note.pitch) + laneShift(lane);
      const active = lane === series();
      ctx.globalAlpha = active ? 1 : .62;
      ctx.fillStyle = lane === "readback" ? "#9c633c" : note.written ? "#4a7774" : "#a53d56";
      ctx.fillRect(x, y - 2, Math.max(2, end - x), 4);
      if (active && end - x >= 31) {
        ctx.textAlign = "left";
        ctx.fillText(note.label, x + 2, y - 4);
      }
      if (state.selected?.lane === lane && state.selected.note.id === note.id) {
        ctx.globalAlpha = 1;
        ctx.strokeStyle = "#382538";
        ctx.strokeRect(x - 1, y - 4, Math.max(3, end - x + 2), 8);
      }
    }
    ctx.globalAlpha = 1;
    graph.lastX = null;
    paintPosition();
  }

  function paintPosition() {
    if (!graph.width || !graph.height) return;
    const px = chartX(state.position);
    if (graph.lastX !== null && Math.abs(px - graph.lastX) < .16) return;
    graph.lastX = px;
    const ctx = chart.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, chart.width, chart.height);
    ctx.drawImage(graph.backing, 0, 0);
    if (state.position < graph.begin || state.position > graph.stop) return;
    ctx.setTransform(graph.ratio, 0, 0, graph.ratio, 0, 0);
    ctx.strokeStyle = "#3e3044";
    ctx.lineWidth = 1.45;
    ctx.beginPath();
    ctx.moveTo(px, 6);
    ctx.lineTo(px, graph.floor + 3);
    ctx.stroke();
  }

  function noteAtPosition() {
    const lane = series();
    const items = take().notes[lane];
    const note = items.findLast(item => item.start <= state.position && state.position < item.stop);
    return note ? {lane, note} : null;
  }

  function noteReview() {
    const active = state.selected || noteAtPosition();
    const key = active ? active.lane + active.note.id : "";
    if (state.lastNote === key) return;
    state.lastNote = key;
    if (!active) {
      $("note-title").textContent = "Between vocal attacks";
      $("note-detail").textContent = "Use the contour or the note arrows to choose an attack.";
      return;
    }
    const {lane, note} = active;
    const name = lane === "performance" ? "Measured timing" : "Written timing";
    $("note-title").textContent = note.label + " · " + name;
    const parts = [timeText(note.start) + "–" + timeText(note.stop)];
    if (!note.written) parts.push("Unplaced in the written score");
    if (note.colour) {
      const [first, last] = note.colour;
      parts.push("Inferred vowel colour " + first + (first === last ? "" : " → " + last));
    }
    $("note-detail").textContent = parts.join(" · ");
  }

  let lastMeasure = null;
  function scoreLinks() {
    const item = take();
    const current = measureAt(item.barTimes, item.firstMeasure, state.position);
    const key = state.take + "/" + current;
    if (lastMeasure === key) return;
    lastMeasure = key;
    const desk = item.links.desk + "#movement=" + encodeURIComponent(item.links.deskKey) +
      (current === null ? "" : "&bar=" + current);
    $("score-context").textContent = current === null ? "Outside the written measures"
      : current === 0 ? "Pickup · draft score clock" : "Measure " + current + " · draft score clock";
    $("score-links").replaceChildren(link("Open score desk", desk), link("Solo part", item.links.solo),
      link("Conductor PDF", item.links.conductor));
  }

  function writeCredits() {
    const rows = Object.values(data.takes).map(item => {
      const a = item.credit;
      const p = make("p");
      p.append(make("strong", a.performers), " · " + a.credit + " · ", link(a.sourceLabel, a.source));
      if (a.license) p.append(" · ", link(a.license, a.licenseUrl));
      return p;
    });
    const model = make("p");
    model.append("Pooled voice parameters from ", link("VocalSet v1.1", "https://zenodo.org/records/1203819"),
      " by Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo, Northwestern University · ",
      link("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"));
    $("credits").replaceChildren(...rows, model, make("p", "Transcriptions and renders by Inverse Orchestra."));
  }

  function writeOpening() {
    const first = take().notes.performance[0];
    $("opening").hidden = state.take !== "amsterdam" || first.written;
    if (!$("opening").hidden) {
      $("opening-text").textContent = "Amsterdam opening: " + first.label + " at " + timeText(first.start) +
        "–" + timeText(first.stop) + " is present in measured performance and missing from the written timing.";
    }
  }

  function render() {
    const moment = state.position;
    const length = take().media[state.mode].duration;
    const slider = $("seek");
    slider.max = extent();
    slider.value = moment;
    slider.setAttribute("aria-valuetext", timeText(moment));
    $("elapsed").textContent = timeText(moment);
    $("length").textContent = timeText(length, false);
    $("play-text").textContent = state.playing ? "Pause" : "Play";
    $("play-icon").textContent = state.playing ? "Ⅱ" : "▶";
    $("play").setAttribute("aria-label", state.playing ? "Pause" : "Play");
    $("play").disabled = state.loading;
    $("transport-note").textContent = state.loading ? "Preparing local audio" :
      state.mode === "readback" ? "Written time · rough recording alignment" :
      state.mode === "performance" ? "Measured time · approximate concert alignment" : "Original concert time";
    for (const mode of modes) {
      $("mode-" + mode).setAttribute("aria-pressed", String(mode === state.mode));
    }
    for (const name of Object.keys(data.takes)) {
      $("take-" + name).disabled = state.loading;
      $("take-" + name).setAttribute("aria-pressed", String(state.take === name));
    }
    $("ab").textContent = "A/B · " + labels[state.previous];
    const original = state.mode === "original";
    for (const preset of ["both", "solo", "orchestra"]) {
      $("mix-" + preset).disabled = original;
      $("mix-" + preset).setAttribute("aria-pressed", String(preset === state.preset));
    }
    for (const role of ["solo", "orchestra"]) {
      $("gain-" + role).disabled = original;
      $("gain-" + role).value = state.attenuation[role];
      $("db-" + role).textContent = state.attenuation[role].toFixed(1) + " dB";
    }
    $("reset-gains").disabled = original;
    $("mixer-state").textContent = original ? "The original concert plays as one stereo track." :
      state.preset === "both" && state.attenuation.solo === 0 && state.attenuation.orchestra === 0
        ? "Matched stem gains" : "Attenuation from the matched gains";
    $("output-level").value = state.playing ? audio.peak() : 0;
    $("view-prev").disabled = state.viewStart <= 0;
    $("view-next").disabled = state.viewStart + windowSpan() >= extent() - .001;
    $("follow").setAttribute("aria-pressed", String(state.follow));
    noteReview();
    scoreLinks();
    paintPosition();
  }

  function updateAddress() {
    history.replaceState(null, "", "#take=" + state.take + "&mode=" + state.mode + "&t=" +
      state.position.toFixed(3));
  }

  function beyondSource() {
    const stop = take().media[state.mode].duration;
    if (state.position <= stop + .001) return false;
    status(labels[state.mode] + " ends at " + timeText(stop) + ". Seek earlier to compare.");
    return true;
  }

  function seekTo(time, selected = null, address = true) {
    state.position = clamp(time, 0, extent());
    state.selected = selected;
    status("");
    adjustView(state.position);
    if (beyondSource()) {
      audio.stop();
      state.playing = false;
    } else if (state.playing) {
      audio.start(state.position, state.mode, state.preset, state.attenuation);
    }
    drawContour();
    render();
    if (address) updateAddress();
  }

  function chooseMode(mode) {
    if (mode === state.mode) return;
    status("");
    if (state.playing) state.position = audio.time();
    state.previous = state.mode;
    state.mode = mode;
    state.selected = null;
    if (beyondSource()) {
      audio.stop();
      state.playing = false;
    } else if (state.ready) audio.update(mode, state.preset, state.attenuation, !state.playing);
    drawContour();
    render();
    updateAddress();
  }

  function chooseTake(key) {
    if (state.loading || key === state.take) return;
    audio.release();
    Object.assign(state, {
      take: key, mode: "performance", previous: "original", position: 0,
      preset: "both", attenuation: {solo: 0, orchestra: 0}, playing: false, ready: false,
      viewStart: 0, follow: true, selected: null, lastNote: null,
    });
    status("");
    writeOpening();
    drawContour();
    render();
    updateAddress();
  }

  function animate() {
    state.animation = 0;
    if (!state.playing) return;
    const stop = take().media[state.mode].duration;
    state.position = Math.min(stop, audio.time());
    if (state.position >= stop) {
      audio.stop();
      state.playing = false;
    }
    if (state.follow) adjustView(state.position);
    render();
    if (state.playing) state.animation = requestAnimationFrame(animate);
  }

  async function togglePlay() {
    if (state.loading) return;
    if (state.playing) {
      state.position = Math.min(take().media[state.mode].duration, audio.time());
      audio.stop();
      state.playing = false;
      render();
      return;
    }
    if (beyondSource()) return;
    status("");
    const preparing = !state.ready;
    state.loading = true;
    if (preparing) {
      status("Preparing five local audio tracks…");
      render();
    }
    try {
      await audio.activate();
      if (preparing) {
        await audio.prepare(take(), n => status("Prepared " + n + " of 5 local audio tracks."));
        state.ready = true;
      }
      if (!beyondSource()) {
        if (state.position >= take().media[state.mode].duration) state.position = 0;
        status("");
        state.selected = null;
        audio.start(state.position, state.mode, state.preset, state.attenuation);
        state.playing = true;
        if (!state.animation) state.animation = requestAnimationFrame(animate);
      }
    } catch (error) {
      audio.release();
      state.ready = false;
      state.playing = false;
      status("Could not prepare the local audio. " + error.message);
    } finally {
      state.loading = false;
      render();
    }
  }

  function changeMix() {
    if (state.ready) audio.update(state.mode, state.preset, state.attenuation, !state.playing);
    render();
  }

  function adjacentNote(direction) {
    const lane = series();
    const notes = take().notes[lane];
    let start = notes.findIndex(note => note.start > state.position + .001);
    if (start < 0) start = notes.length;
    const selected = state.selected?.lane === lane
      ? notes.findIndex(note => note.id === state.selected.note.id) : -1;
    const index = clamp(selected >= 0 ? selected + direction : direction > 0 ? start : start - 2, 0, notes.length - 1);
    seekTo(notes[index].start, {lane, note: notes[index]});
  }

  function bind() {
    $("play").addEventListener("click", togglePlay);
    for (const mode of modes) $("mode-" + mode).addEventListener("click", () => chooseMode(mode));
    for (const name of Object.keys(data.takes)) {
      $("take-" + name).addEventListener("click", () => chooseTake(name));
    }
    $("ab").addEventListener("click", () => chooseMode(state.previous));
    for (const preset of ["both", "solo", "orchestra"]) {
      $("mix-" + preset).addEventListener("click", () => { state.preset = preset; changeMix(); });
    }
    for (const role of ["solo", "orchestra"]) {
      $("gain-" + role).addEventListener("input", () => { state.attenuation[role] = Number($("gain-" + role).value); changeMix(); });
    }
    $("reset-gains").addEventListener("click", () => {
      state.preset = "both";
      state.attenuation = {solo: 0, orchestra: 0};
      changeMix();
    });
    $("seek").addEventListener("input", () => seekTo(Number($("seek").value), null, false));
    $("seek").addEventListener("change", updateAddress);
    const pan = direction => {
      state.follow = false;
      setView(state.viewStart + direction * windowSpan() * .8);
      render();
    };
    $("view-prev").addEventListener("click", () => pan(-1));
    $("view-next").addEventListener("click", () => pan(1));
    $("follow").addEventListener("click", () => {
      state.follow = !state.follow;
      if (state.follow) adjustView(state.position);
      render();
    });
    $("zoom").addEventListener("change", () => {
      state.zoom = Number($("zoom").value);
      setView(state.position - windowSpan() * .32);
      render();
    });
    $("note-prev").addEventListener("click", () => adjacentNote(-1));
    $("note-next").addEventListener("click", () => adjacentNote(1));
    $("cue-opening").addEventListener("click", () => {
      const event = take().notes.performance[0];
      chooseMode("performance");
      state.zoom = 8;
      $("zoom").value = "8";
      setView(event.start - .35);
      seekTo(event.start, {lane: "performance", note: event});
    });
    chart.addEventListener("click", event => {
      const rect = chart.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      const t = graph.begin + (graph.stop - graph.begin) *
        clamp((x - graph.left) / (graph.width - graph.left - graph.right), 0, 1);
      const hits = graph.events.filter(({lane, note}) =>
        note.start <= t && t <= note.stop && Math.abs(y - (chartY(note.pitch) + laneShift(lane))) < 7);
      const selected = hits.find(item => item.lane === series()) || hits[0];
      seekTo(selected ? selected.note.start : t, selected || null);
    });
    window.addEventListener("resize", () => { drawContour(); render(); });
    document.addEventListener("keydown", event => {
      if (event.ctrlKey || event.metaKey || event.altKey || event.defaultPrevented) return;
      if (event.target.closest("input, select, textarea, [contenteditable]")) return;
      if (event.key === " " && event.target.closest("button, a, summary")) return;
      const actions = {
        " ": togglePlay, a: () => chooseMode(state.previous),
        ArrowLeft: () => seekTo(state.position - 5), ArrowRight: () => seekTo(state.position + 5),
      };
      const action = actions[event.key.length === 1 ? event.key.toLowerCase() : event.key];
      if (typeof action === "function") {
        event.preventDefault();
        action();
      }
    });
  }

  const query = new URLSearchParams(location.hash.slice(1));
  if (Object.hasOwn(data.takes, query.get("take"))) state.take = query.get("take");
  if (modes.includes(query.get("mode"))) {
    state.mode = query.get("mode");
    state.previous = state.mode === "original" ? "performance" : "original";
  }
  if (query.has("t") && Number.isFinite(Number(query.get("t")))) {
    state.position = clamp(Number(query.get("t")), 0, extent());
    state.viewStart = clamp(state.position - windowSpan() * .3, 0, Math.max(0, extent() - windowSpan()));
  }
  writeCredits();
  writeOpening();
  bind();
  drawContour();
  render();
})();
