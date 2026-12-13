"use strict";

const data = JSON.parse(document.getElementById("example-data").textContent);
const get = (id) => document.getElementById(id);
const solo = get("solo");
const seek = get("seek");
const loopButton = get("loop");
const play = get("play");
const status = get("status");
const volume = get("volume");
const versions = [...document.querySelectorAll("[data-version]")];

const names = {concert: "Amsterdam concert", original: "Before · ensemble", both: "Revised · ensemble"};
const soloNames = {original: "Before · synthetic double bass", both: "Revised · synthetic double bass"};

let mode = "concert";
let looping = false;
let context;
let master;
let buffers;
let active = null;
let offset = 0;
let origin = 0;
let animation = 0;
let currentBar = -1;
const barButtons = [];

function position() {
  if (!active) return offset;
  const seconds = context.currentTime - origin;
  return looping ? seconds % data.duration : Math.min(seconds, data.duration);
}

function showTime() {
  const seconds = position();
  seek.value = seconds;
  seek.setAttribute("aria-valuetext", seconds.toFixed(2) + " of " + data.duration.toFixed(2) + " seconds");
  get("elapsed").textContent = seconds.toFixed(2);
  document.documentElement.style.setProperty("--playhead", (100 * seconds / data.duration) + "%");
  const bar = Math.max(0, data.cuts.slice(0, -1).findLastIndex((cut) => cut <= seconds));
  if (bar !== currentBar) {
    barButtons[currentBar]?.removeAttribute("aria-current");
    barButtons[bar].setAttribute("aria-current", "true");
    currentBar = bar;
  }
}

function updateControls() {
  for (const button of versions) button.setAttribute("aria-pressed", String(mode === button.dataset.version));
  play.classList.toggle("playing", Boolean(active));
  get("play-text").textContent = active ? "Pause" : "Play";
  loopButton.setAttribute("aria-pressed", String(looping));
}

function announce(ending = false) {
  const name = solo.checked ? soloNames[mode] : names[mode];
  const state = ending ? "End of excerpt" : active ? "Playing" : "Paused";
  status.textContent = name + " · " + state;
}

function tick() {
  showTime();
  if (active) animation = requestAnimationFrame(tick);
}

function fadeOut() {
  if (!active) return;
  const now = context.currentTime;
  active.gain.gain.cancelAndHoldAtTime(now);
  active.gain.gain.linearRampToValueAtTime(0, now + .014);
  active.source.stop(now + .015);
  active = null;
  cancelAnimationFrame(animation);
}

function begin(seconds) {
  fadeOut();
  offset = Math.min(Math.max(0, seconds), data.duration);
  if (offset >= data.duration) {
    showTime();
    updateControls();
    announce(true);
    return;
  }

  const source = context.createBufferSource();
  const gain = context.createGain();
  source.buffer = buffers[solo.checked ? "bass-" + mode : mode];
  source.loop = looping;
  source.loopEnd = source.buffer.duration;
  source.connect(gain).connect(master);
  const now = context.currentTime;
  gain.gain.setValueAtTime(0, now);
  gain.gain.linearRampToValueAtTime(1, now + .014);
  const record = {source, gain};
  active = record;
  origin = now - offset;
  source.start(now, offset);
  source.onended = () => {
    source.disconnect();
    gain.disconnect();
    if (active !== record) return;
    active = null;
    offset = data.duration;
    cancelAnimationFrame(animation);
    showTime();
    updateControls();
    announce(true);
  };
  tick();
  updateControls();
  announce();
}

async function prepare() {
  context ??= new AudioContext();
  await context.resume();
  if (!master) {
    master = context.createGain();
    master.gain.value = Number(volume.value);
    master.connect(context.destination);
  }
  if (!buffers) {
    const pairs = await Promise.all(Object.entries(data.wave).map(async ([name, encoded]) => {
      const bytes = Uint8Array.from(atob(encoded), (character) => character.charCodeAt(0));
      const buffer = await context.decodeAudioData(bytes.buffer);
      if (Math.abs(buffer.duration - data.duration) > .001) throw new Error("Audio length mismatch");
      return [name, buffer];
    }));
    buffers = Object.fromEntries(pairs);
  }
}

async function togglePlayback() {
  if (play.disabled) return;
  if (active) {
    offset = position();
    fadeOut();
    showTime();
    updateControls();
    announce();
    return;
  }

  play.disabled = true;
  status.textContent = "Preparing embedded audio…";
  try {
    await prepare();
    begin(offset >= data.duration ? 0 : offset);
  } catch (error) {
    status.textContent = "This browser could not play the embedded audio. Open the desk in local Chromium.";
  } finally {
    play.disabled = false;
  }
}

function setMode(modeName) {
  const seconds = position();
  if (modeName === "concert") solo.checked = false;
  mode = modeName;
  if (active) begin(seconds);
  else {
    updateControls();
    announce();
  }
}

function seekTo(seconds) {
  offset = Math.max(0, Math.min(data.duration, seconds));
  if (active) begin(offset);
  else showTime();
}

function barsAndNotes() {
  const toPercent = (seconds) => 100 * seconds / data.duration + "%";
  for (const [index, time] of data.cuts.slice(0, -1).entries()) {
    const bar = document.createElement("button");
    const number = data.selection.first + index;
    bar.type = "button";
    bar.textContent = number;
    bar.setAttribute("aria-label", "Seek to bar " + number);
    bar.style.setProperty("--start", toPercent(time));
    bar.style.setProperty("--width", toPercent(data.cuts[index + 1] - time));
    bar.addEventListener("click", () => seekTo(time));
    get("bar-buttons").append(bar);
    barButtons.push(bar);
  }
  for (const [index, key] of ["original", "both"].entries()) {
    const lane = get("row-" + key);
    for (const time of data.cuts.slice(1, -1)) {
      const rule = document.createElement("span");
      rule.className = "barline";
      rule.style.left = toPercent(time);
      lane.append(rule);
    }
    for (const note of data.notes[index]) {
      const span = document.createElement("span");
      span.className = "note";
      span.style.setProperty("--start", toPercent(Math.max(0, note.start)));
      span.style.setProperty("--width", toPercent(Math.min(data.duration, note.stop) - Math.max(0, note.start)));
      span.title = note.spelling + " · bar " + note.bar + " · " + note.ticks + " written ticks";
      lane.append(span);
    }
    lane.addEventListener("click", (event) => {
      const rect = lane.getBoundingClientRect();
      seekTo((event.clientX - rect.left) / rect.width * data.duration);
    });
  }
}

play.addEventListener("click", togglePlayback);
for (const button of versions) button.addEventListener("click", () => setMode(button.dataset.version));
solo.addEventListener("change", () => setMode(mode === "concert" && solo.checked ? "original" : mode));
seek.max = data.duration;
seek.addEventListener("input", () => seekTo(Number(seek.value)));
volume.addEventListener("input", () => {
  if (!master) return;
  const now = context.currentTime;
  const level = Number(volume.value);
  master.gain.cancelAndHoldAtTime(now);
  if (active) master.gain.setTargetAtTime(level, now, .02);
  else master.gain.setValueAtTime(level, now);
});
loopButton.addEventListener("click", () => {
  const seconds = position();
  looping = !looping;
  if (active) begin(seconds);
  else updateControls();
});
document.addEventListener("keydown", (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.defaultPrevented ||
      event.target.closest("textarea, [contenteditable], input[type=text]")) return;
  const key = event.key.toLowerCase();
  if (key === "a" || key === "b" || key === "c") {
    if (!event.repeat) setMode({a: "concert", b: "original", c: "both"}[key]);
    event.preventDefault();
  } else if (key === "s" && !event.repeat) {
    solo.checked = !solo.checked;
    solo.dispatchEvent(new Event("change"));
    event.preventDefault();
  } else if (!event.target.closest("a, button, input, summary")) {
    if (event.code === "Space" && !event.repeat) {
      event.preventDefault();
      togglePlayback();
    } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      seekTo(position() + (event.key === "ArrowLeft" ? -0.5 : 0.5));
    }
  }
});

barsAndNotes();
showTime();
