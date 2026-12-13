"use strict";

const tracks = JSON.parse(document.getElementById("library-data").textContent);
const audio = document.getElementById("audio");
const transportPlay = document.getElementById("transport-play");
const seek = document.getElementById("seek");
const elapsed = document.getElementById("elapsed");
const duration = document.getElementById("duration");
const title = document.getElementById("track-title");
const edition = document.getElementById("track-edition");
const mute = document.getElementById("mute");
const volume = document.getElementById("volume");
const status = document.getElementById("audio-status");
const trackButtons = Array.from(document.querySelectorAll("button[data-track]"));

let selected = tracks[audio.dataset.initialTrack];
let selection = 0;
let pendingSeek = null;

function clock(value) {
  const full = Math.floor(Math.max(0, value));
  return Math.floor(full / 60) + ":" + String(full % 60).padStart(2, "0");
}

function tell(message) {
  status.textContent = message;
  status.hidden = !message;
}

function trackDuration() {
  return Number.isFinite(audio.duration) && audio.duration > 0
    ? audio.duration : selected.duration;
}

function updateTime() {
  const position = pendingSeek === null ? audio.currentTime : pendingSeek;
  elapsed.textContent = clock(position);
  seek.value = String(position);
  seek.setAttribute("aria-valuetext", clock(position) + " of " + clock(trackDuration()));
}

function setPosition(seconds) {
  const position = Math.max(0, Math.min(seconds, trackDuration()));
  if (audio.readyState >= HTMLMediaElement.HAVE_METADATA) {
    pendingSeek = null;
    audio.currentTime = position;
  } else {
    pendingSeek = position;
  }
  updateTime();
}

function syncControls() {
  const playing = !audio.paused && !audio.ended;
  transportPlay.classList.toggle("is-playing", playing);
  transportPlay.setAttribute("aria-label", playing ? "Pause selected track" : "Play selected track");
  for (const button of trackButtons) {
    const track = tracks[button.dataset.track];
    const active = playing && track.key === selected.key;
    button.toggleAttribute("data-playing", active);
    button.setAttribute("aria-label", (active ? "Pause " : "Play ") + track.title + " · " + track.edition);
    const label = button.lastElementChild;
    label.textContent = label.textContent.replace(/^(Play|Pause)\b/, active ? "Pause" : "Play");
  }
  mute.setAttribute("aria-pressed", String(audio.muted));
}

function select(track) {
  selection += 1;
  const keepPlace = track.key.startsWith("tern-") && selected.key.startsWith("tern-") && !audio.ended;
  const position = pendingSeek === null ? audio.currentTime : pendingSeek;
  audio.pause();
  pendingSeek = keepPlace ? position : null;
  selected = track;
  title.textContent = track.title;
  edition.textContent = track.edition;
  duration.textContent = clock(track.duration);
  seek.max = String(track.duration);
  seek.disabled = false;
  tell("");
  audio.src = track.url;
  updateTime();
  syncControls();
}

function start() {
  const activeSelection = selection;
  // Call play directly within the user gesture, including immediately after
  // a source switch. Browser metadata and actual playback arrive separately.
  audio.play().catch((error) => {
    if (activeSelection !== selection || error.name === "AbortError") return;
    tell("Playback could not start. Check that the local WAV is still beside the library.");
    syncControls();
  });
}

function togglePlayback() {
  if (audio.paused || audio.ended) {
    tell("");
    if (audio.error) audio.load();
    start();
  } else {
    audio.pause();
  }
}

for (const button of trackButtons) {
  button.addEventListener("click", () => {
    const track = tracks[button.dataset.track];
    if (track.key === selected.key) {
      togglePlayback();
    } else {
      select(track);
      start();
    }
  });
}

transportPlay.addEventListener("click", togglePlayback);
seek.addEventListener("input", () => setPosition(Number(seek.value)));
volume.addEventListener("input", () => {
  audio.volume = Number(volume.value);
  audio.muted = false;
});
mute.addEventListener("click", () => { audio.muted = !audio.muted; });

audio.addEventListener("loadedmetadata", () => {
  seek.max = String(trackDuration());
  duration.textContent = clock(trackDuration());
  if (pendingSeek !== null) setPosition(pendingSeek);
  updateTime();
  if (Math.abs(audio.duration - selected.duration) > 0.1) {
    tell("The local audio length has changed. Refresh the library to recheck this release.");
  }
});
audio.addEventListener("timeupdate", updateTime);
for (const event of ["play", "playing", "pause", "ended", "volumechange"]) {
  audio.addEventListener(event, syncControls);
}
audio.addEventListener("error", () => {
  tell("Cannot read the local WAV. Check that the release files are in their original folders.");
  syncControls();
});

document.addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey ||
      event.target.closest("a, button, input, select, textarea, summary, [contenteditable]")) return;
  if (event.code === "Space" && !event.repeat) {
    event.preventDefault();
    togglePlayback();
  } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    const offset = event.key === "ArrowLeft" ? -5 : 5;
    setPosition((pendingSeek === null ? audio.currentTime : pendingSeek) + offset);
  } else if (event.key.toLowerCase() === "m" && !event.repeat) {
    audio.muted = !audio.muted;
  }
});

audio.volume = Number(volume.value);
select(selected);
