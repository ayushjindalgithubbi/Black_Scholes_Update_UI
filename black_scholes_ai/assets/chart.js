/*
 * In-place Plotly charts for Streamlit.
 *
 * st.plotly_chart rebuilds a chart whenever its data changes, which flashes 3D scenes and throws away the reader's
 * camera angle and zoom. This component keeps one Plotly instance alive and moves it to the new figure instead:
 * numbers glide from old to new, and rotation, zoom and pan stay exactly where the reader left them.
 *
 * On a touch screen a finger on a chart scrolls the page, as it does everywhere else. A 2D chart shows its values on a tap,
 * a 3D chart turns after a tap, and full screen opens up zooming and moving.
 *
 * Streamlit calls the default export on mount and again on every data change, always with the same parentElement.
 */

const MORPH_MS = 380;
const PLAYBACK_MS = 7000;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const touch = window.matchMedia("(hover: none), (pointer: coarse)"); // some phones claim they can hover

/* ---------- loading ---------- */

function loadPlotly(src) {
  if (window.Plotly) return Promise.resolve(window.Plotly);
  if (!window.__quantPlotly) {
    window.__quantPlotly = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = src;
      script.onload = () => (window.Plotly ? resolve(window.Plotly) : reject(new Error("The chart library did not start.")));
      script.onerror = () => {
        window.__quantPlotly = null; // allow another attempt on the next update
        script.remove();
        reject(new Error("The chart library could not be loaded."));
      };
      document.head.append(script);
    });
  }
  return window.__quantPlotly;
}

function fontsReady(family) {
  const pause = new Promise((resolve) => setTimeout(resolve, 900));
  return Promise.race([Promise.all([document.fonts.load(`400 13px ${family}`), document.fonts.load(`600 13px ${family}`)]), pause]);
}

/* ---------- decoding: plotly.py sends numeric arrays as base64 ---------- */

const TYPES = { f8: Float64Array, f4: Float32Array, i4: Int32Array, u4: Uint32Array, i2: Int16Array, u2: Uint16Array, i1: Int8Array, u1: Uint8Array };

function decodeArray(spec) {
  const bytes = Uint8Array.from(atob(spec.bdata), (c) => c.charCodeAt(0));
  const flat = Float64Array.from(new TYPES[spec.dtype](bytes.buffer));
  const shape = spec.shape ? String(spec.shape).split(",").map(Number) : [flat.length];
  if (shape.length === 1) return flat;
  const [rows, cols] = shape;
  return Array.from({ length: rows }, (_, i) => flat.subarray(i * cols, (i + 1) * cols));
}

function decode(node) {
  if (Array.isArray(node)) return node.map(decode);
  if (node && typeof node === "object") {
    if (node.bdata !== undefined && node.dtype in TYPES) return decodeArray(node);
    return Object.fromEntries(Object.entries(node).map(([key, value]) => [key, decode(value)]));
  }
  return node;
}

/* ---------- morphing ---------- */

const isVector = (v) => ArrayBuffer.isView(v) || (Array.isArray(v) && v.length > 0 && v.every((n) => typeof n === "number" || n === null));
const isGrid = (v) => Array.isArray(v) && v.length > 0 && v.every((row) => ArrayBuffer.isView(row));
const lerp = (a, b, t) => (a === null || b === null || !Number.isFinite(a) || !Number.isFinite(b) ? b : a + (b - a) * t);

function sameShape(a, b) {
  if (isGrid(a) && isGrid(b)) return a.length === b.length && a[0].length === b[0].length;
  if (isVector(a) && isVector(b)) return a.length === b.length;
  return a === undefined && b === undefined;
}

/** Two figures can morph when they have the same traces with the same amount of numeric data. */
function canMorph(from, to) {
  return from.data.length === to.data.length && to.data.every((trace, i) => {
    const old = from.data[i];
    return old.type === trace.type && ["x", "y", "z"].every((key) => sameShape(old[key], trace[key]));
  });
}

function mix(a, b, t) {
  if (typeof b === "number") return typeof a === "number" ? lerp(a, b, t) : b;
  if (isGrid(b)) return b.map((row, i) => Float64Array.from(row, (value, j) => lerp(a[i][j], value, t)));
  if (isVector(b)) return isVector(a) && a.length === b.length ? Array.from(b, (value, i) => lerp(a[i], value, t)) : b;
  return b;
}

function pick(source, target, keys, t) {
  const out = { ...target };
  for (const key of keys) if (target[key] !== undefined && source?.[key] !== undefined) out[key] = mix(source[key], target[key], t);
  return out;
}

/** Move the axis ranges. Axes the target does not have are left out: Plotly rejects an axis set to undefined. */
function mixAxes(from, to, names, t) {
  const axes = {};
  for (const name of names) if (to?.[name]) axes[name] = pick(from?.[name], to[name], ["range"], t);
  return axes;
}

function blend(from, to, t) {
  const data = to.data.map((trace, i) => pick(from.data[i], trace, ["x", "y", "z", "cmin", "cmax"], t));
  const layout = { ...to.layout, ...mixAxes(from.layout, to.layout, ["xaxis", "yaxis"], t) };
  if (to.layout.scene) layout.scene = { ...to.layout.scene, ...mixAxes(from.layout.scene, to.layout.scene, ["xaxis", "yaxis", "zaxis"], t) };
  const place = ["x", "y", "x0", "x1", "y0", "y1"];
  for (const list of ["shapes", "annotations"]) {
    const [old, next] = [from.layout[list] ?? [], to.layout[list] ?? []];
    if (next.length && old.length === next.length) layout[list] = next.map((item, i) => pick(old[i], item, place, t));
  }
  return { data, layout };
}

const axisNames = (layout) => Object.keys(layout).filter((key) => /^[xy]axis\d*$/.test(key));

/** A zoom belongs to the ranges it was made in. When an update moves one of them, the zoom is dropped as a whole. */
function tieZoomToRange(layout) {
  const names = axisNames(layout);
  const revision = [layout.uirevision, ...names.map((name) => layout[name].range ?? "auto")].join(" ");
  for (const name of names) layout[name].uirevision = revision;
}

/** Plotly writes zooms and other interactions into the layout it is given. Hand it a copy, so the figure Python sent stays
 * as it was: morphs then start from the right ranges, and the reader's zoom survives an update that does not move them. */
const react = (state, { data, layout }) => window.Plotly.react(state.plot, data, forDevice(state, layout));

/** Fit a layout to this screen. The legend keeps its distance in pixels at any height. On a touch screen, dragging and
 * zooming belong to the full-screen view, because inside the page they would steal the scroll. */
function forDevice(state, layout) {
  const copy = structuredClone(layout);
  const gap = copy.meta?.legendGap;
  if (gap) copy.legend.y = 1 + gap / Math.max(state.plot.clientHeight - copy.margin.t - 50, 40);
  if (!touch.matches || copy.scene) return copy;
  copy.dragmode = state.open ? "pan" : false;
  for (const name of axisNames(copy)) copy[name].fixedrange = !state.open;
  return copy;
}

const ease = (t) => 1 - (1 - t) ** 3;
const nextFrame = () => new Promise((resolve) => requestAnimationFrame(resolve));

/* ---------- export and full screen ---------- */

const ICON_SAVE = { width: 24, height: 24, path: "M12 3v10.2l3.6-3.6L17 11l-5 5-5-5 1.4-1.4 2.6 2.6V3h1zM5 18h14v2H5z" };
const ICON_RESET = { width: 24, height: 24, path: "M12 5V1L7 6l5 5V7a5 5 0 1 1-5 5H5a7 7 0 1 0 7-7z" };
const ICON_EXPAND = { width: 24, height: 24, path: "M4 4h6v2H6v4H4V4zm10 0h6v6h-2V6h-4V4zM4 14h2v4h4v2H4v-6zm14 0h2v6h-6v-2h4v-4z" };

const HEADING = 84; // room for the title and caption that exported images carry

function savePng(state) {
  const { plot, info } = state;
  const caption = [info.subtitle, info.source].filter(Boolean).join("   ");
  const margin = { ...plot.layout.margin };
  const layout = {
    ...plot.layout,
    title: { text: `<b>${info.title}</b><br><span style="font-size:12px">${caption}</span>`, x: 0, xanchor: "left", y: 1, yanchor: "top", pad: { t: 32, l: 24 }, font: { size: 17 } },
    margin: { ...margin, t: (margin.t ?? 20) + HEADING, l: Math.max(margin.l ?? 0, 48), r: Math.max(margin.r ?? 0, 24), b: Math.max(margin.b ?? 0, 44) },
  };
  if (layout.scene) layout.scene = { ...layout.scene, camera: plot._fullLayout.scene?._scene?.getCamera?.() ?? layout.scene.camera };
  const size = { width: Math.max(plot.clientWidth, 900), height: Math.max(plot.clientHeight, 460) + HEADING };
  return window.Plotly.downloadImage({ data: plot.data, layout: { ...layout, ...size, autosize: false } }, { format: "png", scale: 2, filename: info.filename, ...size });
}

/** Back to the view the current figure was designed with. Plotly's own reset returns to the first figure this chart ever
 * showed, which may have been another instrument, and in 3D to its stock camera. */
async function resetView(state) {
  const { layout } = state.shown;
  if (layout.scene) {
    await window.Plotly.relayout(state.plot, { "scene.camera": framedCamera(state, state.home) });
    state.camera = null;
    return;
  }
  const change = {};
  for (const name of axisNames(layout)) {
    const { range } = layout[name];
    if (range) change[`${name}.range`] = [...range];
    else change[`${name}.autorange`] = true;
  }
  window.Plotly.relayout(state.plot, change);
}

/* Full screen uses the browser's own mode where it is allowed. iPhones do not have it and some hosts block it for embedded
 * apps, so the fallback is a popover, which covers the page from inside. */
const hasPopover = "showPopover" in HTMLElement.prototype;
const canOpen = () => document.fullscreenEnabled || hasPopover;
const isOpen = (root) => document.fullscreenElement === root || (hasPopover && root.matches(":popover-open"));

async function openFull(state) {
  const { root } = state;
  root.parentElement.style.minHeight = `${root.offsetHeight}px`; // keeps the page from jumping while the chart is away
  try {
    if (!document.fullscreenEnabled) throw new Error("not allowed here");
    await root.requestFullscreen();
  } catch {
    if (!hasPopover) return;
    root.popover = "auto"; // closes with Escape and with the back gesture
    root.showPopover();
  }
}

function closeFull(state) {
  if (document.fullscreenElement === state.root) document.exitFullscreen();
  else if (isOpen(state.root)) state.root.hidePopover();
}

/** Runs after the chart has opened or closed, whichever way that happened. */
async function onOpenChange(state) {
  const open = isOpen(state.root);
  if (open === state.open || state.disposed) return;
  state.open = open;
  state.root.classList.toggle("is-open", open);
  if (!open) {
    state.root.removeAttribute("popover");
    state.root.parentElement.style.minHeight = "";
  }
  await refit(state);
  if (!open && touch.matches && state.shown && !state.shown.layout.scene) await resetView(state); // there is no reset button inside the page
}

/** Fit the chart to a new size: the phone was turned, the sidebar moved, or the chart opened or closed. */
async function refit(state) {
  if (!state.drawn || !state.shown || state.disposed) return;
  const turn = (state.turn = (state.turn ?? 0) + 1);
  await window.Plotly.Plots.resize(state.plot);
  if (turn !== state.turn || state.disposed) return; // another change of size is already on its way
  if (!state.shown.layout.scene) await react(state, state.shown);
  else if (!state.camera) await resetView(state);
  placeTools(state);
}

function plotlyConfig(state) {
  const extra = [
    { name: "reset", title: "Reset view", icon: ICON_RESET, click: () => resetView(state) },
    { name: "png", title: "Download as PNG", icon: ICON_SAVE, click: () => savePng(state) },
  ];
  if (canOpen()) extra.push({ name: "expand", title: "Full screen", icon: ICON_EXPAND, click: () => (state.open ? closeFull(state) : openFull(state)) });
  const modes = state.info.is3d ? ["orbitRotation", "pan3d", "zoom3d"] : touch.matches ? ["zoomIn2d", "zoomOut2d"] : ["zoom2d", "pan2d", "zoomIn2d", "zoomOut2d"];
  return { displaylogo: false, showSendToCloud: false, showTips: false, responsive: false, scrollZoom: state.info.is3d, displayModeBar: touch.matches ? true : "hover", modeBarButtons: [modes, extra], doubleClick: false };
}

/** Give the buttons a row of their own when they would cover the legend or a label, and always on a touch screen. */
function placeTools(state) {
  const plot = state.plot.getBoundingClientRect();
  const bar = state.plot.querySelector(".modebar")?.getBoundingClientRect();
  if (!bar) return;
  const covered = (item) => {
    const box = item.getBoundingClientRect();
    return box.right + 12 > plot.right - bar.width && box.top < plot.top + bar.height && box.bottom > plot.top;
  };
  const clash = [...state.plot.querySelectorAll(".legend, .annotation")].some(covered);
  state.root.classList.toggle("tool-row", state.open || touch.matches || clash);
}

/* ---------- drawing ---------- */

/** Plotly frames a 3D scene by its height, so a narrow chart would cut off the axis titles. Step back to fit. */
function framedCamera(state, camera) {
  const ratio = state.plot.clientWidth / Math.max(state.plot.clientHeight, 1);
  const labels = state.plot.clientWidth < 330 ? 1.14 : 1; // labels keep their size, so they need more of a tiny chart
  const back = Math.min(Math.max(1.5 / ratio, 1.2), 3.2) * labels;
  const { eye } = camera;
  return { ...camera, eye: { x: eye.x * back, y: eye.y * back, z: eye.z * back } };
}

function fitScene(state, { data, layout }) {
  if (!layout.scene?.camera) return;
  if (state.plot.clientWidth < 520) {
    // Very narrow: name the vertical axis in the corner and drop the colour bar, whose scale that axis shows already.
    const { zaxis } = layout.scene;
    data[0].showscale = false;
    layout.annotations = [{ text: `Height: ${zaxis.title.text}`, x: 0, y: 1, xref: "paper", yref: "paper", xanchor: "left", yanchor: "top", showarrow: false, font: zaxis.title.font }];
    layout.scene.zaxis = { ...zaxis, title: { text: "" } };
  }
  // Keep the angle the reader chose, for as long as the same view is on screen.
  if (state.view !== layout.uirevision) [state.view, state.camera] = [layout.uirevision, null];
  state.home = layout.scene.camera;
  layout.scene.camera = state.camera ?? framedCamera(state, state.home);
}

async function draw(state, job) {
  const Plotly = await loadPlotly(job.src);
  if (!state.drawn) await fontsReady("Commissioner");
  if (state.disposed) return;
  const target = decode(JSON.parse(job.figure));
  tieZoomToRange(target.layout);
  fitScene(state, target);
  state.playback = job.playback ? { ...job.playback, z: decode(job.playback.z), at: 0 } : null;

  if (!state.drawn) {
    await Plotly.newPlot(state.plot, target.data, forDevice(state, target.layout), plotlyConfig(state));
    state.plot.on("plotly_relayout", (change) => {
      if (change["scene.camera"]) state.camera = change["scene.camera"];
    });
    state.plot.on("plotly_doubleclick", () => resetView(state));
    state.drawn = true;
    state.root.classList.add("is-ready");
    state.observer.observe(state.root);
  } else if (!reducedMotion.matches && !document.hidden && job.morph && canMorph(state.shown, target)) {
    const from = state.shown;
    const start = performance.now();
    for (let t = 0; t < 1 && !state.next && !state.disposed; t = (performance.now() - start) / MORPH_MS) {
      if (t > 0) {
        state.shown = blend(from, target, ease(t));
        await react(state, state.shown);
      }
      await nextFrame();
    }
    // A newer figure arrived mid-way: leave the chart where it is and start the next morph from there.
    if (state.next || state.disposed) return;
    await react(state, target);
  } else {
    await react(state, target);
  }
  state.shown = target;
  placeTools(state);
  drawPlayback(state);
}

/** Handle one figure at a time. While one is on screen only the newest waiting figure matters. */
async function pump(state) {
  if (state.busy) return;
  state.busy = true;
  while (state.next && !state.disposed) {
    const job = state.next;
    state.next = null;
    try {
      await draw(state, job);
      state.message.hidden = true;
    } catch (error) {
      console.error(error);
      state.message.textContent = `${error.message} Reload the page to try again.`;
      state.message.hidden = false;
      state.root.classList.add("is-ready");
    }
  }
  state.busy = false;
}

/* ---------- playback: scrub a surface through a precomputed sequence, without a server round trip ---------- */

function drawPlayback(state) {
  state.bar?.remove();
  state.bar = null;
  cancelAnimationFrame(state.ticking);
  const film = state.playback;
  if (!film) return;

  const bar = document.createElement("div");
  bar.className = "qc-playback";
  const button = Object.assign(document.createElement("button"), { type: "button" });
  const slider = Object.assign(document.createElement("input"), { type: "range", min: 0, max: film.z.length - 1, step: 0.01, value: 0 });
  const readout = document.createElement("output");
  slider.setAttribute("aria-label", film.label);
  bar.append(button, slider, readout);
  state.root.append(bar);
  state.bar = bar;

  const count = (days) => `${Math.round(days)} ${film.unit[Math.round(days) === 1 ? 0 : 1]}`;
  const show = (at) => {
    const i = Math.min(Math.floor(at), film.z.length - 2);
    const t = at - i;
    const grid = film.z[i].map((row, r) => Float64Array.from(row, (value, c) => lerp(value, film.z[i + 1][r][c], t)));
    const days = lerp(film.values[i], film.values[i + 1], t);
    readout.textContent = count(days);
    slider.setAttribute("aria-valuetext", readout.textContent);
    slider.style.setProperty("--fill", `${(at / (film.z.length - 1)) * 100}%`);
    if (film.point) {
      const height = lerp(film.point[i], film.point[i + 1], t); // traces 1 and 2: the head of the pin and its stem
      window.Plotly.restyle(state.plot, { z: [grid, [height + film.lift], [height, height + film.lift]] }, [0, 1, 2]);
    } else window.Plotly.restyle(state.plot, { z: [grid] }, [0]);
  };
  const setPlaying = (on) => {
    film.playing = on;
    button.textContent = on ? "Pause" : "Play";
    button.setAttribute("aria-pressed", String(on));
  };
  const tick = (now) => {
    if (!film.playing || state.disposed || state.playback !== film) return;
    film.at = Math.min(film.at + ((now - film.last) / PLAYBACK_MS) * (film.z.length - 1), film.z.length - 1);
    film.last = now;
    slider.value = film.at;
    show(film.at);
    if (film.at >= film.z.length - 1) return setPlaying(false);
    state.ticking = requestAnimationFrame(tick);
  };
  button.onclick = () => {
    if (film.playing) return setPlaying(false);
    if (film.at >= film.z.length - 1) film.at = 0;
    setPlaying(true);
    film.last = performance.now();
    state.ticking = requestAnimationFrame(tick);
  };
  slider.oninput = () => {
    setPlaying(false);
    film.at = Number(slider.value);
    show(film.at);
  };
  setPlaying(false);
  readout.textContent = count(film.values[0]);
  slider.style.setProperty("--fill", "0%");
}

/* ---------- mount ---------- */

function setUp(root) {
  const state = {
    root,
    plot: root.querySelector(".qc-plot"),
    message: root.querySelector(".qc-message"),
    lock: root.querySelector(".qc-lock"),
    drawn: false, busy: false, disposed: false, next: null, shown: null, playback: null, bar: null, ticking: 0, info: {}, view: null, camera: null, home: null, open: false,
  };
  let width = 0, height = 0;
  state.observer = new ResizeObserver(() => {
    if (!state.drawn || state.disposed) return;
    const box = state.plot.getBoundingClientRect();
    if (Math.abs(box.width - width) < 1 && Math.abs(box.height - height) < 1) return;
    [width, height] = [box.width, box.height];
    if (width > 0) refit(state);
  });
  const changed = () => onOpenChange(state);
  document.addEventListener("fullscreenchange", changed);
  root.addEventListener("toggle", changed);
  root.querySelector(".qc-close").onclick = () => closeFull(state);
  state.cleanUp = [() => document.removeEventListener("fullscreenchange", changed), guardScene(state)];
  return state;
}

/** On a touch screen a 3D chart sits under a clear button, so a swipe over it scrolls the page. A tap lifts the button and
 * lets the chart turn. It comes back after a touch anywhere else, or once the chart has scrolled away. */
function guardScene({ root, lock }) {
  const set = (locked) => (lock.hidden = !locked);
  const outside = (event) => !root.contains(event.target) && set(root.classList.contains("is-3d"));
  const away = new IntersectionObserver(([entry]) => !entry.isIntersecting && set(root.classList.contains("is-3d")));
  lock.onclick = () => set(false);
  document.addEventListener("pointerdown", outside);
  away.observe(root);
  return () => {
    document.removeEventListener("pointerdown", outside);
    away.disconnect();
  };
}

export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".qc");
  const state = (root.__chart ??= setUp(root));
  if (!state.drawn) state.lock.hidden = !data.info.is3d;
  state.info = data.info;
  root.classList.toggle("is-3d", data.info.is3d);
  root.style.setProperty("--qc-height", `${data.info.height}px`);
  root.querySelector(".qc-title").textContent = data.info.title;
  state.plot.setAttribute("role", "figure");
  state.plot.setAttribute("aria-label", data.info.alt);
  state.next = data;
  pump(state);

  return () => {
    state.disposed = true;
    state.observer.disconnect();
    state.cleanUp.forEach((undo) => undo());
    cancelAnimationFrame(state.ticking);
    if (state.drawn) window.Plotly?.purge(state.plot);
    root.__chart = undefined;
  };
}
