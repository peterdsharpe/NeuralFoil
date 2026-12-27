// The live airfoil on the front page: the sliders, the picture, the polar and the numbers.
// NeuralFoil itself is in neuralfoil.js, and new shapes come from design.js. This file has three
// parts: `view` turns the state of the sliders into texts and SVG paths, `html` is the markup with
// these, and `start` keeps the markup up to date in the browser. test.mjs writes the first view
// into the page, as the still picture.
import { getAero, loadModel } from "./neuralfoil.js";
import { constrain, drag, reduceDrag, surfaceY } from "./design.js";

// `shape` is null for the airfoil of the picker, else a shape of the visitor's: {kulfan, tilt}.
// `ghost` is the state that the dashed lines show, where a search or a drag started.
export const firstState = {
  airfoil: "naca4412", alpha: 8, logRe: 5.5, thickness: 100, camber: 100, shape: null, ghost: null,
};

const LOW_CONFIDENCE = 0.5;
const SEPARATED = 4; // The shape factor H above which the air at the surface flows backward
const POLAR_ANGLES = Array.from({ length: 21 }, (_, i) => i * 1.5 - 10);
const SIDES = [0, 1]; // Upper, lower
const PYTHON_START = "import neuralfoil as nf\naero = nf.";
const HINT = "Drag the surface of the airfoil to change its shape.";

/* ---- What the page shows for a state ---- */

let polar = {}; // The last one. It stays the same while only the angle changes.
let ghostPolar = {};

/** The shape of a state: its 18 Kulfan numbers, and the angle of its chord line at zero angle of attack */
export function shapeOf(model, state) {
  const base = state.shape ?? model.airfoils[state.airfoil];
  return {
    kulfan: deform(base.kulfan, state.thickness / 100, state.camber / 100),
    tilt: (base.tilt * state.camber) / 100,
  };
}

/** Texts and paths for the page. With `later`, the polar may be an old one, and `isOld` tells so. */
export function view(model, state, later = false) {
  const { kulfan, tilt } = shapeOf(model, state);
  const Re = reynolds(state);
  const { alpha } = state;

  const start = performance.now();
  const aero = getAero(model, kulfan, alpha + tilt, Re, { boundaryLayer: true });
  const conditions = [...kulfan, Re].join();
  const isOld = polar.conditions !== conditions && later;
  const isNew = polar.conditions !== conditions && !later;
  if (isNew) {
    const cases = POLAR_ANGLES.map((angle) => getAero(model, kulfan, angle + tilt, Re));
    polar = { conditions, cases };
  }
  const time = performance.now() - start;
  const ghost = state.ghost && shapeOf(model, state.ghost);
  const ghostConditions = ghost && [...ghost.kulfan, Re].join();
  if (ghost && ghostPolar.conditions !== ghostConditions) {
    const isSame = ghostConditions === polar.conditions && ghost.tilt === tilt; // As at the start of a search
    const cases = isSame ? polar.cases : POLAR_ANGLES.map((angle) => getAero(model, ghost.kulfan, angle + ghost.tilt, Re));
    ghostPolar = { conditions: ghostConditions, cases };
  }

  const shape = SIDES.map((side) => surface(kulfan, side));
  const [upper, lower] = shape;
  const thickness = 100 * Math.max(...upper.map(({ y }, i) => y - lower[i].y));
  const camber = 100 * Math.max(
    ...upper.map(({ x, y }, i) => (y + lower[i].y) / 2 + (1 - x) * Math.tan((tilt * Math.PI) / 180)));
  const symmetric = state.camber > 0 && camber < 0.05; // So there is no camber to scale
  const low = aero.confidence < LOW_CONFIDENCE;
  return {
    ...picture(shape, aero, alpha + tilt),
    ...charts(polar.cases, aero, alpha, ghost && ghostPolar.cases),
    ghost: ghost ? outline(ghost.kulfan, alpha + ghost.tilt) : "M0 0",
    alpha: `${number(alpha, 1)}°`,
    Re: Re.toLocaleString("en-US"),
    flyer: Re < 5e4 ? "paper airplane" : Re < 4e5 ? "model airplane" : Re < 3e6 ? "glider" : "light airplane",
    thickness: `${number(thickness, 1)}%`,
    camber: symmetric ? "symmetric" : `${number(camber, 1)}%`,
    CL: number(aero.CL, 2),
    CD: number(aero.CD, 4),
    LD: number(aero.CL / aero.CD, 0),
    confidence: `${number(aero.confidence * 100, 0)}%`,
    trust: low ? "don’t trust this" : aero.confidence < 0.9 ? "check with XFoil" : "close to XFoil",
    time: time < 0.05 ? "< 1 ms" : `${number(time, 1)} ms`, // Some browsers only count whole milliseconds
    cases: isNew ? `for ${POLAR_ANGLES.length + 1} cases` : "for one case",
    upper: describe(aero, 0),
    lower: describe(aero, 1),
    python: python(model, state, kulfan, tilt, Re),
    low,
    symmetric,
    isOld,
    isSlow: isNew ? time > 25 : undefined, // Milliseconds for a new polar
  };
}

/** The Reynolds number of the slider, with two digits */
const reynolds = (state) => Number((10 ** state.logRe).toPrecision(2));

/** Scale the thickness and the camber, which are linear in the weights. */
function deform(kulfan, thickness, camber) {
  const mean = (i) => ((kulfan[i] + kulfan[i + 8]) / 2) * camber;
  const half = (i) => ((kulfan[i] - kulfan[i + 8]) / 2) * thickness;
  const eight = [0, 1, 2, 3, 4, 5, 6, 7];
  return [
    ...eight.map((i) => mean(i) + half(i)),
    ...eight.map((i) => mean(i) - half(i)),
    kulfan[16] * camber,
    kulfan[17] * thickness,
  ];
}

/** Points of one side from the leading to the trailing edge, close together at both. */
function surface(kulfan, side) {
  const n = 48;
  return Array.from({ length: n + 1 }, (_, k) => {
    const x = (1 - Math.cos((Math.PI * k) / n)) / 2;
    return { x, y: surfaceY(kulfan, side, x) };
  });
}

/** A value at x/c between the 32 stations of the boundary layer */
function at(profile, x) {
  const position = Math.min(Math.max(x * 32 - 0.5, 0), 31.5);
  const i = Math.min(Math.floor(position), 30);
  return profile[i] + (position - i) * (profile[i + 1] - profile[i]);
}

/** Where one side turns turbulent, and where the flow leaves it: for good, or for a short bubble */
function describe({ transition, H }, side) {
  const events = [];
  if (transition[side] < 0.99) events.push([transition[side], "turbulent"]);
  const isSeparated = [...H[side]].map((h) => h > SEPARATED);
  const [first, last] = [isSeparated.indexOf(true), isSeparated.lastIndexOf(false) + 1];
  if (last < 32) events.push([(last + 0.5) / 32, "separates"]);
  else if (first >= 0) events.push([(first + 0.5) / 32, "bubble"]);
  const texts = events.sort(([a], [b]) => a - b).map(([x, name]) => `${name} at ${Math.round(x * 100)}%`);
  return transition[side] < 0.99 ? texts.join(", ") : ["laminar", ...texts].join(", ");
}

function python(model, state, kulfan, tilt, Re) {
  const number = Re.toExponential().replace("+", "");
  const rest = `Re=${number}, model_size="${model.modelSize}")`;
  if (!state.shape && state.thickness === 100 && state.camber === 100) {
    return `${PYTHON_START}get_aero_from_airfoil("${state.airfoil}", alpha=${state.alpha}, ${rest}`;
  }
  const list = (start) => `[${kulfan.slice(start, start + 8).map((w) => +w.toFixed(4)).join(", ")}]`;
  return (
    `${PYTHON_START}get_aero_from_kulfan_parameters({"upper_weights": ${list(0)}, ` +
    `"lower_weights": ${list(8)}, "leading_edge_weight": ${+kulfan[16].toFixed(4)}, ` +
    `"TE_thickness": ${+kulfan[17].toFixed(5)}}, alpha=${+(state.alpha + tilt).toFixed(3)}, ${rest}` +
    (tilt ? `  # ${+tilt.toFixed(3)}° is the tilt of its chord line` : "")
  );
}

/** Fixed digits, and a real minus sign */
const number = (value, digits) => value.toFixed(digits).replace(/^-(0\.?0*)$/, "$1").replace("-", "−");

/* ---- The picture, in thousandths of the chord ---- */

/** Turn a point around the quarter chord by the angle of attack. The wind stays horizontal. */
function turn({ x, y }, angle) {
  const [cosine, sine] = [Math.cos, Math.sin].map((f) => f((angle * Math.PI) / 180));
  return { x: 0.25 + (x - 0.25) * cosine + y * sine, y: y * cosine - (x - 0.25) * sine };
}

/** The point of the airfoil that is drawn at a point of the picture: the turn backward */
const unturn = ({ x, y }, angle) => turn({ x, y }, -angle);

/** The outline of a shape, as in the picture */
const outline = (kulfan, angle) =>
  `${line([...surface(kulfan, 0).toReversed(), ...surface(kulfan, 1)].map((point) => turn(point, angle)))}Z`;

function picture(shape, aero, angle) {
  const walls = shape.map((points) => points.map((point) => turn(point, angle)));

  // The displacement thickness on top of the surface: so far, the slow air pushes the flow outward
  const layers = SIDES.map((side) => {
    const wall = walls[side];
    return wall.map((point, i) => {
      const { x } = shape[side][i];
      const [a, b] = [wall[Math.max(i - 1, 0)], wall[Math.min(i + 1, wall.length - 1)]];
      const outward = (side ? -1 : 1) / Math.hypot(b.x - a.x, b.y - a.y);
      const thickness = at(aero.H[side], x) * at(aero.theta[side], x);
      return {
        x: point.x - (b.y - a.y) * outward * thickness,
        y: point.y + (b.x - a.x) * outward * thickness,
        kind: (x < aero.transition[side] ? "laminar" : "turbulent") +
          (at(aero.H[side], x) > SEPARATED ? "Separated" : ""),
      };
    });
  });
  const bands = { laminar: "", turbulent: "", laminarSeparated: "", turbulentSeparated: "" };
  for (const side of SIDES) {
    const layer = layers[side];
    for (let i = 0, j; i < layer.length - 1; i = j) {
      for (j = i + 1; j < layer.length - 1 && layer[j].kind === layer[i].kind; ) j++;
      const there = walls[side].slice(i, j + 1);
      bands[layer[i].kind] += `${line([...there, ...layer.slice(i, j + 1).reverse()])}Z`;
    }
  }
  return {
    airfoil: `${line([...walls[0].toReversed(), ...walls[1]])}Z`,
    ...bands,
    flow: streamlines(walls, aero, shape).map(line).join(""),
  };
}

/**
 * Lines along the flow around the airfoil. The surface acts as a sheet of vortices, as strong as
 * the velocity `ue` that the network gives, and of sources, where the boundary layer grows.
 */
function streamlines(walls, aero, shape) {
  const parts = []; // For each piece of the surface: x, y, vortex, source, blur
  for (const side of SIDES) {
    const states = shape[side].map(({ x }) => {
      const nose = 0.5 + 0.5 * Math.sqrt(Math.min(x * 64, 1)); // From one side to the other
      const [ue, opposite] = [side, 1 - side].map((s) => at(aero.ue_over_vinf[s], x));
      const thickness = at(aero.H[side], x) * at(aero.theta[side], x);
      return { ue: nose * ue + (1 - nose) * opposite, flux: Math.abs(ue) * thickness };
    });
    for (let i = 1; i < states.length; i++) {
      const [a, b, p, q] = [walls[side][i - 1], walls[side][i], states[i - 1], states[i]];
      const length = Math.hypot(b.x - a.x, b.y - a.y);
      const vortex = ((p.ue + q.ue) / 2) * length;
      const source = q.flux - p.flux;
      parts.push((a.x + b.x) / 2, (a.y + b.y) / 2, vortex / (2 * Math.PI), source / (2 * Math.PI), length ** 2 / 4);
    }
  }
  const numbers = Float64Array.from(parts);
  const direction = (x, y) => {
    let u = 1, v = 0;
    for (let i = 0; i < numbers.length; i += 5) {
      const dx = x - numbers[i], dy = y - numbers[i + 1];
      const vortex = numbers[i + 2], source = numbers[i + 3];
      const r2 = dx * dx + dy * dy + numbers[i + 4];
      u += (vortex * dy + source * dx) / r2;
      v += (source * dy - vortex * dx) / r2;
    }
    const speed = Math.sqrt(u * u + v * v);
    return { x: u / speed, y: v / speed };
  };
  const step = 0.03;
  return Array.from({ length: 17 }, (_, k) => {
    const points = [{ x: -0.4, y: (k - 8.5) * 0.07 }];
    for (let i = 0, p = points[0]; i < 70 && p.x < 1.4; i++) {
      const half = direction(p.x, p.y);
      const { x, y } = direction(p.x + (half.x * step) / 2, p.y + (half.y * step) / 2);
      p = { x: p.x + x * step, y: p.y + y * step };
      points.push(p);
    }
    return points;
  });
}

const line = (points) =>
  `M${points.map(({ x, y }) => `${(x * 1000).toFixed(0)} ${(-y * 1000).toFixed(0)}`).join("L")}`;

/** Smooth curves from each point to the next one (Catmull-Rom splines) */
function curves(points) {
  const at = (i) => points[Math.min(Math.max(i, 0), points.length - 1)];
  return points.slice(1).map((end, i) => {
    const [before, start, after] = [at(i - 1), at(i), at(i + 2)];
    const controls = [
      start.map((value, k) => value + (end[k] - before[k]) / 6),
      end.map((value, k) => value - (after[k] - start[k]) / 6),
    ];
    return `C${[...controls, end].flat().map((value) => value.toFixed(1)).join(" ")}`;
  });
}

/* ---- Lift, and lift-to-drag ratio, over the angle ---- */

/** Height in a chart, for a part of the largest value: there is some space below zero. */
const part = (fraction) => (fraction + 0.45) / 1.5;
const CHART = { left: 32, width: 288, height: 120, tops: [24, 180] };

function charts(polar, aero, alpha, ghost) {
  const ratios = polar.map(({ CL, CD }) => CL / CD);
  const highest = Math.max(...ratios.filter((_, i) => polar[i].confidence > LOW_CONFIDENCE), aero.CL / aero.CD);
  const top = [30, 60, 90, 120, 150, 200, 300, 400].find((value) => value >= highest) ?? 600;
  const result = { ratioTop: top, ratioMiddle: top / 2 };
  const lift = ({ CL }) => CL;
  const glide = ({ CL, CD }) => CL / CD;
  [["lift", 2.5, lift], ["glide", top, glide]].forEach(([name, max, quantity], chart) => {
    const point = (angle, value) => {
      const x = CHART.left + ((angle + 10) / 30) * CHART.width;
      const y = CHART.tops[chart] + (1 - part(value / max)) * CHART.height;
      return [x, Math.min(Math.max(y, -999), 999)];
    };
    const points = polar.map((result, i) => point(POLAR_ANGLES[i], quantity(result)));
    result[`${name}All`] = `M${points[0]}${curves(points).join("")}`;
    result[`${name}Sure`] = sureParts(points, polar);
    result[`${name}Now`] = `translate(${point(alpha, quantity(aero))})`;
    result[`${name}Ghost`] = ghost ? sureParts(ghost.map((result, i) => point(POLAR_ANGLES[i], quantity(result))), ghost) : "M0 0";
  });
  return result;
}

/** The curve through the points, where the network is confident */
function sureParts(points, polar) {
  const sure = polar.map(({ confidence }) => confidence >= LOW_CONFIDENCE);
  return curves(points).map((piece, i) => (sure[i] && sure[i + 1] ? `M${points[i]}${piece}` : "")).join("") || "M0 0";
}

/* ---- The page ---- */

/** The markup. `data-bind="d:flow"` says: the attribute `d` is `view.flow`. */
export function html(model, state = firstState) {
  const v = { ...view(model, state), time: "… ms" }; // Only the browser knows its time
  const text = (key) => `data-bind="text:${key}">${v[key]}`;
  const path = (key, name = key) => `<path class="${name}" data-bind="d:${key}" d="${v[key]}"/>`;
  const slider = (key, label, min, max, step, after = "") => `
    <label><span>${label} <output data-bind="text:${key === "logRe" ? "Re" : key}">${v[key === "logRe" ? "Re" : key]}</output></span>
      <input type="range" name="${key}" min="${min}" max="${max}" step="${step}" value="${state[key]}">${after}</label>`;
  const chart = (index, title, name, ticks) => {
    const top = CHART.tops[index];
    const right = CHART.left + CHART.width;
    const y = (fraction) => top + (1 - part(fraction)) * CHART.height;
    return `<text class="title" x="0" y="${top - 9}">${title}</text>
      ${ticks.map(([fraction, label]) => `<path class="grid" d="M${CHART.left} ${y(fraction)}H${right}"/><text class="tick" x="${CHART.left - 6}" y="${y(fraction) + 4}" ${label}</text>`).join("")}
      <svg x="0" y="${top}" width="${right + 6}" height="${CHART.height}" viewBox="0 ${top} ${right + 6} ${CHART.height}">
      ${path(`${name}Ghost`, "ghost")}${path(`${name}All`, "all")}${path(`${name}Sure`, "sure")}
      <circle r="5.5" data-bind="transform:${name}Now" transform="${v[`${name}Now`]}"/></svg>`;
  };
  const value = (key, label, hint) => `<div class="${key}"><dt>${label}</dt><dd ${text(key)}</dd><dd class="hint" ${hint}</dd></div>`;
  return `<div class="live" role="group" aria-label="Live airfoil">
  <figure class="wind">
    <svg viewBox="-275 -450 1550 950" preserveAspectRatio="xMidYMid slice" role="img" aria-label="The airfoil in the wind, with its boundary layer">
      <defs><pattern id="live-hatch" width="16" height="16" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0V16"/></pattern></defs>
      ${path("flow")}${path("flow", "flow moving")}
      ${path("laminar")}${path("laminarSeparated", "laminar separated")}
      ${path("turbulent")}${path("turbulentSeparated", "turbulent separated")}
      <path class="hatch" fill="url(#live-hatch)" data-bind="d:turbulentSeparated" d="${v.turbulentSeparated}"/>
      ${path("airfoil")}${path("ghost")}<circle class="grip" r="12"/>
    </svg>
    <div class="design">
      <p><button type="button" class="optimize">Optimize for drag</button><button type="button" class="undo" title="Back to the dashed shape" disabled>Undo</button></p>
      <p class="status" role="status">${HINT}</p>
    </div>
    <figcaption><i class="laminar"></i>laminar <i class="turbulent"></i>turbulent <i class="separated"></i>separated
      <dl><dt>Upper side</dt><dd ${text("upper")}</dd><dt>Lower side</dt><dd ${text("lower")}</dd></dl></figcaption>
  </figure>
  <form>
    ${slider("alpha", "Angle of attack", -10, 20, 0.1)}
    ${slider("logRe", "Reynolds number", 4, 7, 0.05, `<small ${text("flyer")}</small>`)}
    <label><span>Airfoil</span><select name="airfoil">${Object.entries(model.airfoils)
      .map(([name, { title }]) => `<option value="${name}"${name === state.airfoil ? " selected" : ""}>${title}</option>`).join("")}</select></label>
    ${slider("thickness", "Thickness", 50, 150, 5)}
    ${slider("camber", "Camber", 0, 150, 5)}
  </form>
  <dl class="numbers">
    ${value("CL", "Lift <i>C<sub>L</sub></i>", ">coefficient")}
    ${value("CD", "Drag <i>C<sub>D</sub></i>", ">coefficient")}
    ${value("LD", "Lift / drag", ">higher is better")}
    ${value("confidence", "Confidence", text("trust"))}
    ${value("time", "Computed in", text("cases"))}
  </dl>
  <svg class="polar" viewBox="0 0 336 322" role="img" aria-label="Lift coefficient and lift-to-drag ratio over the angle of attack">
    ${chart(0, "Lift coefficient", "lift", [[0.8, ">2"], [0.4, ">1"], [0, ">0"]])}
    ${chart(1, "Lift / drag", "glide", [[1, text("ratioTop")], [0.5, text("ratioMiddle")], [0, ">0"]])}
    ${[-10, 0, 10, 20].map((angle) => `<text class="tick angle" x="${CHART.left + ((angle + 10) / 30) * CHART.width}" y="316">${angle < 0 ? "−10" : angle}°</text>`).join("")}
  </svg>
  <p class="python"><code tabindex="0" ${text("python")}</code><button type="button" title="Copy" aria-label="Copy"><i class="bi bi-copy"></i></button></p>
</div>
<noscript><style>.live form, .live .python button, .live .time, .live .design { display: none !important; }</style></noscript>`;
}

async function start(live) {
  const form = live.querySelector("form");
  let model;
  try {
    const answer = await fetch(new URL("live.json", import.meta.url));
    model = loadModel(await answer.json());
  } catch (error) {
    console.error(error);
    form.outerHTML = '<p class="error">The live airfoil could not load, so this is only a picture. Please load the page again.</p>';
    live.querySelector(".time").remove();
    live.querySelector(".design").remove();
    return;
  }
  const bound = [...live.querySelectorAll("[data-bind]")].map((element) => [element, ...element.dataset.bind.split(":")]);
  const state = { ...firstState };
  const picture = live.querySelector(".wind svg");
  const [optimizeButton, undoButton] = live.querySelectorAll(".design button");
  const status = live.querySelector(".status");
  const say = (text) => (status.textContent = text);

  // Slow phones draw the polar when the slider rests, so that the airfoil can follow it
  let waiting, timer, isSlow, search;
  const update = (later = false) => {
    waiting = false;
    clearTimeout(timer);
    const v = view(model, state, later);
    if (v.isOld && !search) timer = setTimeout(update, 100);
    isSlow = v.isSlow ?? isSlow;
    for (const [element, attribute, key] of bound) {
      if (attribute === "text") element.textContent = v[key];
      else element.setAttribute(attribute, v[key]);
    }
    for (const [name, key] of Object.entries({ alpha: "alpha", logRe: "Re", thickness: "thickness", camber: "camber" })) {
      form.elements[name].setAttribute("aria-valuetext", v[key]);
    }
    form.elements.camber.disabled = v.symmetric;
    live.classList.toggle("low", v.low);
    undoButton.disabled = !state.ghost;
    showPicker();
    placeGrip();
  };
  const schedule = () => {
    if (!waiting) requestAnimationFrame(() => update(isSlow)); // At most one update for each frame
    waiting = true;
  };
  const setSliders = () => ["alpha", "thickness", "camber"].forEach((name) => (form.elements[name].value = state[name]));

  // The picker names the airfoil, or says that the visitor changed it
  const picker = form.elements.airfoil;
  const changed = Object.assign(new Option("", "changed"), { disabled: true, hidden: true });
  function showPicker() {
    if (!state.shape) {
      changed.remove();
      picker.value = state.airfoil;
      return;
    }
    changed.text = `${model.airfoils[state.airfoil].title.split(",")[0]}, changed`;
    if (!changed.parentNode) picker.prepend(changed);
    changed.selected = true;
  }

  form.addEventListener("input", ({ target }) => {
    const { value } = target; // Before stop(), which puts the controls back to the state
    stop();
    if (status.textContent !== HINT) say(""); // What a search found holds only where it was
    if (target.name === "airfoil") {
      Object.assign(state, { airfoil: value, thickness: 100, camber: 100, shape: null, ghost: null });
      setSliders();
      say(HINT);
    } else state[target.name] = Number(value);
    schedule();
  });
  // A thumb that scrolls the page over a slider moves it first: put it back
  let touched;
  form.addEventListener("pointerdown", ({ target }) => (touched = [target, target.value]));
  form.addEventListener("pointercancel", () => {
    const [slider, value] = touched;
    if (slider.type !== "range") return;
    slider.value = value;
    state[slider.name] = Number(value);
    update();
  });

  /** Make the shape the visitor's own, with the thickness and camber sliders at 100% */
  function ownShape() {
    state.shape = shapeOf(model, state);
    state.thickness = state.camber = 100;
    setSliders();
  }
  /** Remember the state for the dashed lines and the undo button */
  const remember = () => (state.ghost = { ...state, ghost: null });

  undoButton.addEventListener("click", () => {
    stop();
    Object.assign(state, state.ghost, { logRe: state.logRe });
    setSliders();
    say(HINT);
    update();
  });

  /* ---- Dragging the surface ---- */

  const angle = () => state.alpha + shapeOf(model, state).tilt;
  /** Where the pointer is, in chords, along and across the chord line */
  function toAirfoil({ clientX, clientY }) {
    const { x, y } = new DOMPoint(clientX, clientY).matrixTransform(picture.getScreenCTM().inverse());
    return unturn({ x: x / 1000, y: -y / 1000 }, angle());
  }
  /** The point of the surface nearest to the pointer, if within reach. Fingers reach farther than mice. */
  function nearest(event) {
    const reach = event.pointerType === "mouse" ? 14 : 24; // Pixels
    const pixels = picture.getScreenCTM().a * 1000; // For one chord
    const { kulfan } = shapeOf(model, state);
    const pointer = toAirfoil(event);
    let best = null;
    for (const side of SIDES) {
      for (let i = 0; i <= 80; i++) {
        const x = 0.012 + (0.95 * (1 - Math.cos((Math.PI * i) / 80))) / 2;
        const y = surfaceY(kulfan, side, x);
        const distance = Math.hypot(x - pointer.x, y - pointer.y) * pixels;
        if (distance < (best?.distance ?? reach)) best = { side, x, distance, offset: y - pointer.y };
      }
    }
    return best;
  }

  // A mark on the surface where the mouse can grab it, or where it holds it
  let hover = null, grab = null;
  const grip = live.querySelector(".grip");
  function placeGrip() {
    const at = grab ?? hover;
    grip.classList.toggle("shown", Boolean(at));
    picture.style.cursor = grab ? "grabbing" : hover ? "grab" : "";
    if (!at) return;
    const point = turn({ x: at.x, y: surfaceY(shapeOf(model, state).kulfan, at.side, at.x) }, angle());
    grip.setAttribute("transform", `translate(${point.x * 1000} ${-point.y * 1000})`);
    grip.setAttribute("r", (grab ? 8 : 6) / picture.getScreenCTM().a);
  }

  picture.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button) return;
    const at = nearest(event);
    if (!at) return;
    stop();
    say("");
    if (!state.ghost) remember();
    ownShape();
    grab = { ...at, id: event.pointerId, kulfan: state.shape.kulfan };
    picture.setPointerCapture(event.pointerId);
    update();
  });
  picture.addEventListener("pointermove", (event) => {
    if (!grab) {
      hover = event.pointerType === "touch" ? null : nearest(event);
      picture.style.touchAction = hover ? "none" : ""; // Else a pen that touches down would scroll the page
      return placeGrip();
    }
    if (event.pointerId !== grab.id) return;
    const target = toAirfoil(event).y + grab.offset;
    const kulfan = constrain(drag(grab.kulfan, grab.side, grab.x, target), grab.side, grab.kulfan);
    state.shape = { ...state.shape, kulfan };
    schedule();
  });
  const release = () => {
    if (!grab) return;
    grab = null;
    update();
  };
  picture.addEventListener("pointerup", release);
  picture.addEventListener("pointercancel", release);
  picture.addEventListener("pointerleave", () => {
    hover = null;
    picture.style.touchAction = "";
    placeGrip();
  });
  // A finger on the surface reshapes it; anywhere else it scrolls the page
  picture.addEventListener("touchstart", (event) => {
    if (event.touches.length === 1 && nearest(event.touches[0])) event.preventDefault();
  }, { passive: false });

  /* ---- The search for less drag ---- */

  function optimize() {
    if (search) return stop("stopped");
    remember();
    ownShape();
    const { kulfan, tilt } = state.shape;
    const Re = reynolds(state);
    const before = getAero(model, kulfan, state.alpha + tilt, Re);
    search = { steps: reduceDrag(model, kulfan, state.alpha + tilt, Re), before, Re, calls: 0, ms: 0 };
    optimizeButton.textContent = "Stop";
    status.setAttribute("aria-busy", "true"); // Screen readers wait for the result
    say("Searching…");
    update();
    requestAnimationFrame(searchFrame);
  }
  /** One step of the search for each frame, or a part of one: no frame waits long for it */
  function searchFrame() {
    if (!search) return;
    const begin = performance.now();
    let step;
    do step = search.steps.next();
    while (!step.done && !step.value && performance.now() - begin < 8);
    search.ms += performance.now() - begin;
    search.calls = step.value?.calls ?? search.calls;
    if (step.done) return stop("done");
    if (step.value) {
      state.shape = { ...state.shape, kulfan: step.value.kulfan };
      state.alpha = step.value.alpha - state.shape.tilt; // The angle that keeps the lift
      form.elements.alpha.value = state.alpha;
      const saved = saving(); // Can be below zero at first
      say(saved > 0 ? `Searching: ${saved}% less drag so far` : "Searching…");
      update(true); // The polar follows at the end
    }
    requestAnimationFrame(searchFrame);
  }
  const saving = () => {
    const { kulfan, tilt } = state.shape;
    return Math.round(100 * (1 - getAero(model, kulfan, state.alpha + tilt, search.Re).CD / search.before.CD));
  };
  /**
   * End the search. When it is "done" or "stopped" by its button, say what it found, and go back if
   * that is no better. Else the visitor changed something, and what it found no longer holds.
   */
  function stop(how) {
    if (!search) return;
    const effort = `${search.calls.toLocaleString("en-US")} analyses in ${(search.ms / 1000).toFixed(1)} s`;
    const saved = saving();
    if (how && saved < 1) {
      Object.assign(state, state.ghost, { ghost: null, logRe: state.logRe });
      setSliders();
    }
    say(!how ? ""
      : saved < 1 ? (how === "done" ? `No shape with less drag nearby, after ${effort}.` : `Stopped before it found less drag, after ${effort}.`)
      : search.before.confidence < LOW_CONFIDENCE ? `A shape near yours that NeuralFoil is more confident about, after ${effort}. Dashed: yours.`
      : search.Re < 1e5 ? `NeuralFoil estimates ${saved}% less drag at the same lift, after ${effort}. At Reynolds numbers this low, XFoil may disagree. Dashed: where it started.`
      : `${saved}% less drag at the same lift, after ${effort}. Dashed: where it started.`);
    search = null;
    optimizeButton.textContent = "Optimize for drag";
    status.setAttribute("aria-busy", "false");
    update();
  }
  optimizeButton.addEventListener("click", optimize);

  const button = live.querySelector(".python button");
  button.addEventListener("click", async () => {
    await navigator.clipboard.writeText(button.previousElementSibling.textContent);
    button.firstElementChild.className = "bi bi-check2";
    setTimeout(() => (button.firstElementChild.className = "bi bi-copy"), 1500);
  });
  // Browsers compile code that runs often, so the first times would look too long
  for (let i = 0; i < 5; i++) view(model, { ...state, logRe: 5 + i / 10 });
  update();
}

if (globalThis.document) document.querySelectorAll(".live").forEach(start);
