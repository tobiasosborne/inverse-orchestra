"use strict";

(() => {
  const clamp = (x, low, high) => Math.min(high, Math.max(low, x));

  function barAt(cuts, second) {
    let low = 0, high = cuts.length - 1;
    while (low + 1 < high) {
      const middle = Math.floor((low + high) / 2);
      if (cuts[middle] <= second) low = middle;
      else high = middle;
    }
    return low;
  }

  function spanOf(cuts, duration, first, last = first) {
    if (first < 0 || last < first || last >= cuts.length - 1) return null;
    const start = Math.max(0, cuts[first]);
    const stop = Math.min(duration, cuts[last + 1]);
    return stop > start ? [start, stop] : null;
  }

  function mediaTime(second, sampleRate) {
    // Browser seek positions may be quantized just below the requested barline.
    return second + Math.min(.001, 1 / sampleRate + .000001);
  }

  function translateTime(from, to, time) {
    if (time < from[0]) return to[0] + time - from[0];
    if (time >= from.at(-1)) return to.at(-1) + time - from.at(-1);
    const i = barAt(from, time);
    const fraction = (time - from[i]) / (from[i + 1] - from[i]);
    return to[i] + fraction * (to[i + 1] - to[i]);
  }

  function timeText(value) {
    const t = Math.floor(Math.max(0, value || 0));
    const minutes = Math.floor(t / 60);
    const seconds = String(t % 60).padStart(2, "0");
    if (minutes < 60) return minutes + ":" + seconds;
    return Math.floor(minutes / 60) + ":" + String(minutes % 60).padStart(2, "0") + ":" + seconds;
  }

  function routeOf(hash) {
    const query = new URLSearchParams(hash.replace(/^#/, ""));
    const raw = query.get("bar");
    return {movement: query.get("movement"), bar: raw === null ? null : Number(raw)};
  }

  if (typeof module !== "undefined") module.exports = {barAt, spanOf, mediaTime, translateTime, timeText, routeOf};
  if (typeof document === "undefined") return;

  const $ = id => document.getElementById(id);
  const data = JSON.parse($("desk-data").textContent);
  const audio = $("audio");
  const viewport = $("sheet-viewport");
  const picture = $("sheet");
  const measureField = $("bar");
  const pageField = $("page");
  const seeker = $("seek");
  const state = {
    movement: null, track: null, bar: 0, page: 0, zoom: 1, follow: true, fitPage: false,
    a: null, b: null, loop: false, pending: null, resume: false, frame: 0
  };
  const keyNames = {
    major: ["C♭", "G♭", "D♭", "A♭", "E♭", "B♭", "F", "C", "G", "D", "A", "E", "B", "F♯", "C♯"],
    minor: ["A♭", "E♭", "B♭", "F", "C", "G", "D", "A", "E", "B", "F♯", "C♯", "G♯", "D♯", "A♯"]
  };
  const movementHash = (key, bar) => "#movement=" + key + (bar == null ? "" : "&bar=" + bar);
  const markName = index => state.movement.measures[index].number === 0
    ? "Pickup" : "Measure " + state.movement.measures[index].number;

  function make(tag, text, className) {
    const element = document.createElement(tag);
    if (text !== null && text !== undefined) element.textContent = text;
    if (className) element.className = className;
    return element;
  }

  function message(text = "") {
    $("notice").textContent = text;
    $("notice").hidden = !text;
  }

  function saveLocation() {
    const move = state.movement;
    if (move) history.replaceState(null, "", movementHash(move.key, move.measures[state.bar].number));
  }

  function fileLink(path, label) {
    const link = make("a", label);
    link.href = path;
    link.target = "_blank";
    link.rel = "noopener";
    return link;
  }

  function overview() {
    $("composer").textContent = data.composer;
    $("composer").hidden = !data.composer;
    const cards = data.movements.map(move => {
      const link = make("a", null, "movement-card");
      link.href = movementHash(move.key);
      const cover = make("span", null, "cover-slice");
      const image = make("img");
      image.src = move.pages[0].url;
      image.alt = "";
      image.loading = "lazy";
      cover.append(image);
      const body = make("span", null, "card-text");
      if (move.symbol) body.append(make("span", move.symbol, "card-symbol"));
      const info = make("span");
      info.append(
        make("span", move.title, "card-title"),
        make("span", move.measures.length + " measures · " + timeText(move.tracks[0].duration), "card-meta")
      );
      body.append(info);
      link.append(cover, body);
      return link;
    });
    $("movement-cards").replaceChildren(...cards);
  }

  function roster() {
    const move = state.movement;
    const picks = data.movements.map(item => {
      const link = make("a", item.symbol || item.title);
      link.href = movementHash(item.key);
      link.title = item.title;
      link.setAttribute("aria-label", item.title);
      if (item.key === move.key) link.setAttribute("aria-current", "page");
      return link;
    });
    $("movement-picker").replaceChildren(...picks);
    $("movement-picker").hidden = picks.length < 2;
    const files = [...move.links, ...move.tracks.map(track => ({label: track.label, url: track.url, kind: "WAV"}))];
    $("edition-links").replaceChildren(...files.map(file => {
      const li = make("li");
      li.append(fileLink(file.url, file.label), make("span", file.kind));
      return li;
    }));
    $("parts").replaceChildren(...move.parts.map(part => {
      const li = make("li");
      const links = make("div");
      for (const file of part.links) {
        const link = fileLink(file.url, file.kind);
        link.setAttribute("aria-label", part.label + " " + file.kind);
        links.append(link);
      }
      li.append(make("span", part.label), links);
      return li;
    }));
    $("parts-box").hidden = move.parts.length === 0;
    $("parts-label").textContent = "Player parts · " + move.parts.length;
  }
  function renderPage(scrollBar = null) {
    const move = state.movement;
    const page = move.pages[state.page];
    const next = new URL(page.url, location.href).href;
    if (picture.src !== next) {
      picture.width = page.pixels[0];
      picture.height = page.pixels[1];
      picture.src = page.url;
      viewport.scrollTop = 0;
      viewport.scrollLeft = 0;
      const marks = page.anchors.map(anchor => {
        const id = move.measures[anchor.bar].number;
        const button = make("button", String(id), "anchor " + anchor.kind);
        button.type = "button";
        const title = (anchor.kind === "system" ? "Printed system start" : "Printed rehearsal mark") + " · " + markName(anchor.bar);
        button.title = title;
        button.setAttribute("aria-label", title);
        button.dataset.bar = anchor.bar;
        button.style.left = 100 * anchor.box[0] + "%";
        button.style.top = 50 * (anchor.box[1] + anchor.box[3]) + "%";
        button.addEventListener("click", () => seekBar(anchor.bar));
        return button;
      });
      $("anchors").replaceChildren(...marks);
    }
    for (const mark of $("anchors").children) {
      if (Number(mark.dataset.bar) === state.bar) mark.setAttribute("aria-current", "true");
      else mark.removeAttribute("aria-current");
    }
    picture.alt = move.title + ", printed conductor page " + (state.page + 1);
    $("paper").style.width = (sheetScale(page) * 100) + "%";
    $("fit-page").setAttribute("aria-pressed", String(state.fitPage));
    if (document.activeElement !== pageField) pageField.value = String(state.page + 1);
    $("page-total").textContent = "/ " + move.pages.length;
    $("page-prev").disabled = state.page === 0;
    $("page-next").disabled = state.page === move.pages.length - 1;
    $("follow").setAttribute("aria-pressed", String(state.follow));
    $("follow").disabled = move.mapping.every(item => !item);
    if (scrollBar !== null) {
      const mark = page.anchors.find(item => item.bar === scrollBar) ?? systemAt(page, scrollBar);
      if (mark) viewport.scrollTop = Math.max(0, $("paper").offsetHeight * mark.box[1] - 25);
    }
    let range = "Page range unverified";
    if (page.start !== null && page.stop !== null) {
      range = markName(page.start);
      if (page.stop > page.start + 1) range += "–" + move.measures[page.stop - 1].number;
    }
    $("page-caption").textContent = "Page " + (state.page + 1) + " of " + move.pages.length + " · " + range;
  }

  function sheetScale(page) {
    if (!state.fitPage) return state.zoom;
    const style = window.getComputedStyle(viewport);
    const width = viewport.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    const height = Math.min(parseFloat(style.maxHeight), window.innerHeight - viewport.getBoundingClientRect().top - 50);
    const fitted = (height - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom)) * page.width / page.height;
    return clamp(fitted / width, .35, 1);
  }

  function renderMeasure() {
    const move = state.movement;
    const bar = move.measures[state.bar];
    const place = move.mapping[state.bar];
    if (document.activeElement !== measureField) measureField.value = String(bar.number);
    $("bar-prev").disabled = state.bar === 0;
    $("bar-next").disabled = state.bar === move.measures.length - 1;
    const label = bar.number === 0 ? "Pickup · " : "";
    $("measure-meta").textContent = label + bar.meter.join("/") + " · " +
      keyNames[bar.mode][bar.fifths + 7] + " " + bar.mode + " · clock ♩ ≈ " + bar.qpm;
    const reasons = {
      system: "Printed system number", rehearsal: "Printed rehearsal number", range: "Page range",
      between: "Between printed labels", opening: "Draft opening"
    };
    $("mapping-note").textContent = place ? reasons[place.kind] + " · page " + (place.page + 1) : "Page location unverified";
    $("attack-count").textContent = bar.attacks;
    $("confidence").textContent = bar.confidence == null ? "—" : bar.confidence.toFixed(2);
    $("affinity").textContent = bar.affinity == null ? "—" : bar.affinity.toFixed(2);
    $("drift").textContent = bar.p90ms == null ? "—" : Math.round(bar.p90ms) + " ms";
    $("score-evidence-note").textContent = bar.attacks
      ? bar.outside + " of " + bar.attacks + " attacks differ from the draft clock by over " + move.thresholdMs + " ms."
      : "No attacks start in this measure.";
    renderLoop();
  }

  function renderClockExplanation() {
    const track = state.track;
    const labels = {
      rendered: "Conductor clock", hearing: "Approximate clock",
      supplied: "Supplied WAV origin", assumed: "Assumed WAV origin"
    };
    $("sync-label").textContent = labels[track.sync];
    const texts = {
      rendered: "Playback follows the reconstructed conductor clock. Its largest barline adjustment is " +
        track.maxClockAdjustmentMs + " ms. Individual attacks can differ locally.",
      hearing: "This rendering follows measured attacks. The inferred bar clock gives approximate positions.",
      supplied: "This track uses the supplied WAV origin and the inferred score clock.",
      assumed: "This track uses the inferred score clock with an assumed zero-second WAV origin."
    };
    $("clock-evidence").textContent = texts[track.sync] + (track.covered < state.movement.measures.length
      ? " Audio covers " + track.covered + " of " + state.movement.measures.length + " measures." : "");
    const move = state.movement;
    const association = move.verifiedEdition ? "The PDF matches the draft's edition audit." : "The PDF's identity is unverified.";
    $("page-evidence").textContent = association + " Found " + move.systemLabels + " printed system numbers and " +
      move.rehearsalLabels + " rehearsal numbers. Page ranges locate intervening measures; individual barlines inside them are unmarked.";
  }

  function renderLoop() {
    $("loop").setAttribute("aria-pressed", String(state.loop));
    $("loop-info").textContent = state.a === null
      ? "Loop this measure or set a range."
      : markName(state.a) + (state.b === state.a ? "" : "–" + state.movement.measures[state.b].number) +
        (state.loop ? " · repeating" : "");
  }

  function systemAt(page, index) {
    return page.anchors.filter(mark => mark.kind === "system" && mark.bar <= index).at(-1);
  }

  function positionBar(index, scroll) {
    const move = state.movement;
    const next = clamp(index, 0, move.measures.length - 1);
    const changed = next !== state.bar;
    const oldPage = state.page;
    const oldSystem = systemAt(move.pages[oldPage], state.bar);
    state.bar = next;
    const where = move.mapping[next];
    if (state.follow && where && (changed || scroll)) state.page = where.page;
    if (changed || scroll) {
      renderMeasure();
      const newSystem = systemAt(move.pages[state.page], next);
      const followSystem = changed && newSystem && (state.page !== oldPage || newSystem !== oldSystem);
      renderPage(state.follow && (scroll || followSystem) ? next : null);
    }
  }

  function effectiveTime() {
    return state.pending === null ? audio.currentTime : state.pending;
  }

  function refresh(sync = true) {
    if (!state.track) return;
    const t = effectiveTime();
    seeker.value = String(t);
    $("elapsed").textContent = timeText(t);
    $("duration").textContent = timeText(state.track.duration);
    $("play-label").textContent = audio.paused ? "Play" : "Pause";
    $("play-glyph").textContent = audio.paused ? "▶" : "Ⅱ";
    $("play").setAttribute("aria-label", audio.paused ? "Play" : "Pause");
    const cuts = state.track.cuts;
    const located = mediaTime(t, state.track.sampleRate);
    $("audio-state").textContent = located < cuts[0]
      ? "Before first measure" : located >= cuts.at(-1) ? "After final measure" : markName(barAt(cuts, located));
    if (sync && state.pending === null) positionBar(barAt(cuts, located), false);
  }

  function loopSpan() {
    return state.a === null ? null : spanOf(state.track.cuts, state.track.duration, state.a, state.b);
  }

  function applyTime(value, user = false) {
    const t = clamp(value, 0, state.track.duration);
    const span = loopSpan();
    if (user && state.loop && (!span || t < span[0] || t >= span[1])) {
      state.loop = false;
      renderLoop();
    }
    if (audio.readyState > 0) {
      audio.currentTime = t;
      state.pending = null;
    } else state.pending = t;
    refresh(false);
  }

  function seekBar(index) {
    const next = clamp(index, 0, state.movement.measures.length - 1);
    const span = spanOf(state.track.cuts, state.track.duration, next);
    message(span ? "" : markName(next) + " falls outside this track's audio window.");
    state.follow = true;
    positionBar(next, true);
    if (span) applyTime(span[0], true);
    saveLocation();
  }

  function showPage(index) {
    state.page = clamp(index, 0, state.movement.pages.length - 1);
    const page = state.movement.pages[state.page];
    const candidate = page.start ?? page.anchors[0]?.bar;
    if (candidate == null) {
      state.follow = false;
      message("This page has no verified playback cue. Use the measure navigator or browse the PDF.");
      renderPage();
      return;
    }
    seekBar(candidate);
  }

  async function startPlayback() {
    try { await audio.play(); }
    catch { message("This browser could not play the local WAV. Open it from Edition files."); }
  }

  function selectTrack(track, time, resume = false) {
    state.resume = false;
    audio.pause();
    state.track = track;
    state.pending = clamp(time, 0, track.duration);
    state.resume = resume;
    if (state.loop && !loopSpan()) state.loop = false;
    seeker.max = String(track.duration);
    audio.src = track.url;
    audio.load();
    $("track").value = track.id;
    renderClockExplanation();
    renderLoop();
    refresh(false);
  }

  function openMovement(move, requestedBar) {
    if (state.movement === move) {
      if (Number.isInteger(requestedBar)) seekBar(requestedBar - move.measures[0].number);
      return;
    }
    const index = Number.isInteger(requestedBar)
      ? clamp(requestedBar - move.measures[0].number, 0, move.measures.length - 1) : 0;
    Object.assign(state, {
      movement: move, bar: index, page: move.mapping[index]?.page ?? 0, zoom: 1, follow: true,
      fitPage: false,
      a: null, b: null, loop: false
    });
    message("");
    $("overview").hidden = true;
    $("workspace").hidden = false;
    $("movement-title").textContent = (move.symbol ? move.symbol + ". " : "") + move.title;
    $("movement-summary").textContent = move.measures.length + " measures · " + move.pages.length +
      " pages · " + move.chairs + " parts" + (move.verifiedEdition ? "" : " · PDF pairing unverified");
    measureField.min = String(move.measures[0].number);
    measureField.max = String(move.measures.at(-1).number);
    pageField.max = String(move.pages.length);
    $("track").replaceChildren(...move.tracks.map(track => new Option(track.label, track.id)));
    $("track").disabled = move.tracks.length < 2;
    const track = move.tracks[0];
    const span = spanOf(track.cuts, track.duration, index);
    roster();
    selectTrack(track, span?.[0] ?? 0);
    if (!span) message(markName(index) + " falls outside this track's audio window.");
    renderMeasure();
    renderPage(index);
    window.scrollTo(0, 0);
  }

  function route() {
    const address = routeOf(location.hash);
    const target = data.movements.find(item => item.key === address.movement) ??
      (!location.hash && data.movements.length === 1 ? data.movements[0] : null);
    if (target) {
      openMovement(target, address.bar);
    } else {
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
      Object.assign(state, {movement: null, track: null, pending: null, resume: false});
      $("overview").hidden = false;
      $("workspace").hidden = true;
      window.scrollTo(0, 0);
    }
  }

  function setLoopPoint(which) {
    if (which === "start") {
      state.a = state.bar;
      state.b = Math.max(state.a, state.b ?? state.a);
    } else {
      state.b = state.bar;
      state.a = Math.min(state.b, state.a ?? state.b);
    }
    if (state.loop && !loopSpan()) state.loop = false;
    renderLoop();
  }

  function toggleLoop() {
    if (state.a === null) state.a = state.b = state.bar;
    const span = loopSpan();
    if (!span) {
      message("The selected loop is outside this track's audio window.");
      return;
    }
    message("");
    state.loop = !state.loop;
    if (state.loop && (effectiveTime() < span[0] || effectiveTime() >= span[1])) applyTime(span[0]);
    renderLoop();
  }

  function animate() {
    state.frame = 0;
    if (!state.track || audio.paused) return;
    const span = state.loop ? loopSpan() : null;
    if (span && !audio.seeking && audio.currentTime >= span[1]) applyTime(span[0]);
    refresh();
    state.frame = requestAnimationFrame(animate);
  }

  function togglePlay() {
    if (!audio.paused) {
      audio.pause();
      return;
    }
    message("");
    const span = state.loop ? loopSpan() : null;
    if (span && (effectiveTime() < span[0] || effectiveTime() >= span[1])) applyTime(span[0]);
    startPlayback();
  }

  function changeZoom(delta = null) {
    const current = sheetScale(state.movement.pages[state.page]);
    state.fitPage = false;
    state.zoom = delta === null ? 1 : clamp(current + delta, .35, 2.5);
    renderPage();
  }

  function onNumber(field, navigate, fallback) {
    field.addEventListener("change", () => {
      const number = field.valueAsNumber;
      if (Number.isInteger(number)) navigate(number);
      field.value = String(fallback());
    });
    field.addEventListener("keydown", event => {
      if (event.key === "Enter") field.blur();
    });
  }

  audio.addEventListener("loadedmetadata", () => {
    if (!state.track) return;
    const time = state.pending ?? 0;
    const resume = state.resume;
    state.pending = null;
    state.resume = false;
    applyTime(time);
    if (resume) startPlayback();
  });
  audio.addEventListener("play", () => {
    refresh();
    if (!state.frame) state.frame = requestAnimationFrame(animate);
  });
  audio.addEventListener("pause", () => refresh());
  audio.addEventListener("timeupdate", () => refresh());
  audio.addEventListener("ended", () => {
    const span = state.track && state.loop ? loopSpan() : null;
    if (span) {
      applyTime(span[0]);
      startPlayback();
    } else refresh();
  });
  audio.addEventListener("error", () => {
    if (state.track && audio.getAttribute("src")) {
      message("Could not load the local WAV. Check that the source folder still exists.");
    }
  });
  picture.addEventListener("error", () => {
    if (state.movement) message("Could not load this page image. Open the conductor PDF from Edition files.");
  });
  $("track").addEventListener("change", () => {
    const next = state.movement.tracks.find(track => track.id === $("track").value);
    const t = translateTime(state.track.cuts, next.cuts, effectiveTime());
    message("");
    selectTrack(next, t, !audio.paused);
  });
  seeker.addEventListener("input", () => {
    const t = Number(seeker.value);
    message("");
    applyTime(t, true);
    positionBar(barAt(state.track.cuts, t), true);
  });
  seeker.addEventListener("change", saveLocation);
  $("play").addEventListener("click", togglePlay);
  $("page-prev").addEventListener("click", () => showPage(state.page - 1));
  $("page-next").addEventListener("click", () => showPage(state.page + 1));
  $("bar-prev").addEventListener("click", () => seekBar(state.bar - 1));
  $("bar-next").addEventListener("click", () => seekBar(state.bar + 1));
  $("zoom-out").addEventListener("click", () => changeZoom(-.25));
  $("zoom-in").addEventListener("click", () => changeZoom(.25));
  $("zoom-reset").addEventListener("click", () => changeZoom());
  $("fit-page").addEventListener("click", () => {
    state.fitPage = !state.fitPage;
    if (state.fitPage) viewport.scrollTop = 0;
    renderPage();
  });
  $("follow").addEventListener("click", () => {
    state.follow = !state.follow;
    positionBar(state.bar, true);
  });
  $("loop-start").addEventListener("click", () => setLoopPoint("start"));
  $("loop-stop").addEventListener("click", () => setLoopPoint("stop"));
  $("loop").addEventListener("click", toggleLoop);
  onNumber(pageField, n => showPage(n - 1), () => state.page + 1);
  onNumber(measureField, n => seekBar(n - state.movement.measures[0].number), () => state.movement.measures[state.bar].number);
  document.addEventListener("keydown", event => {
    if (!state.movement || event.ctrlKey || event.metaKey || event.altKey || event.defaultPrevented) return;
    if (event.target.closest("input, select, textarea, [contenteditable]")) return;
    if (event.key === " " && event.target.closest("button, a, summary")) return;
    const actions = {
      " ": togglePlay,
      ArrowLeft: () => seekBar(state.bar - 1),
      ArrowRight: () => seekBar(state.bar + 1),
      PageUp: () => showPage(state.page - 1),
      PageDown: () => showPage(state.page + 1),
      "[": () => setLoopPoint("start"),
      "]": () => setLoopPoint("stop"),
      l: toggleLoop
    };
    const action = actions[event.key === "L" ? "l" : event.key];
    if (typeof action === "function") {
      event.preventDefault();
      action();
    }
  });
  window.addEventListener("hashchange", route);
  window.addEventListener("resize", () => {
    if (state.movement && state.fitPage) renderPage();
  });
  overview();
  route();
})();
