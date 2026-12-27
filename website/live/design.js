// New shapes for the live airfoil: by hand (`drag`, then `constrain`), and by a search for less
// drag (`reduceDrag`). A shape is NeuralFoil's 18 Kulfan numbers: 8 weights of the upper side, 8 of
// the lower side, the leading-edge weight and the trailing-edge thickness. Side 0 is the upper one.
// Functions never change their arguments.
import { getAero } from "./neuralfoil.js";

const BINOMIAL = [1, 7, 21, 35, 35, 21, 7, 1];
const bernstein = (i, x) => BINOMIAL[i] * x ** i * (1 - x) ** (7 - i);
const classFunction = (x) => Math.sqrt(x) * (1 - x);

/** Height of one side at x, in chords */
export function surfaceY(kulfan, side, x) {
  let sum = 0;
  for (let i = 0; i < 8; i++) sum += kulfan[8 * side + i] * bernstein(i, x);
  const trailingEdge = ((side ? -1 : 1) * kulfan[17] * x) / 2;
  return classFunction(x) * sum + kulfan[16] * x * (1 - x) ** 8.5 + trailingEdge;
}

/* ---- By hand ---- */

// While the pointer is down, the page keeps the shape from the moment it went down and computes
// constrain(drag(grabbed, side, x, pointerY), side, grabbed) from it. So the shape depends only on
// where the pointer is, and moving back gives back the airfoil exactly.

/**
 * The shape whose `side` passes through targetY at x. Of all the changes of weights that do so, this
 * is the smallest one when weight i costs exp(((p_i - x) / REACH)^2), where p_i = (i + 1/2) / 8.5 is
 * where that weight moves the surface most. The result is one smooth bump around x, of one sign.
 */
const REACH = 0.22;
export function drag(kulfan, side, x, targetY) {
  const dy = targetY - surfaceY(kulfan, side, x);
  // At the ends no weight can move the surface, so there the bump is that of the nearest movable point
  const xc = Math.min(Math.max(x, 0.01), 0.97);
  const change = [];
  let atX = 0;
  for (let i = 0; i < 8; i++) {
    const effect = classFunction(xc) * bernstein(i, xc);
    change[i] = effect * Math.exp(-((((i + 0.5) / 8.5 - xc) / REACH) ** 2));
    atX += effect * change[i];
  }
  return kulfan.map((w, j) => (j >= 8 * side && j < 8 * side + 8 ? w + (change[j - 8 * side] * dy) / atX : w));
}

// The shapes that constrain() allows. The weights stay within NeuralFoil's training data (mean ± 2.7
// standard deviations), and the first ones, which set the radius of the nose, keep their sign. The
// thickness is sqrt(x) (1 - x) T(x), with T between the limits below: NACA 0012 has T near 0.3.
const WEIGHT_MIN = [0.05, -0.27, -0.29, -0.6, -0.51, -0.8, -0.35, -0.59, -0.38, -0.56, -0.68, -0.85, -1.04, -0.92, -0.75, -0.7];
const WEIGHT_MAX = [0.46, 0.67, 0.8, 0.95, 1.1, 1.08, 0.87, 0.9, -0.05, 0.34, 0.55, 0.77, 0.78, 0.99, 0.56, 0.82];
const T_LIMITS = [0.06, 0.9];
const STATIONS = Array.from({ length: 21 }, (_, k) => BINOMIAL.map((_, i) => bernstein(i, k / 20))); // Where T is held
const thicknessAt = (kulfan, row) => row.reduce((sum, b, i) => sum + b * (kulfan[i] - kulfan[i + 8]), 0);

/**
 * The nearest shape within the limits, widened to take in the shape `around` (the slider may have
 * made it thinner). With `side` given, only that side gives way, so that a dragged side stops at
 * the other one instead of pushing it. This is the projection onto a convex set: shapes within the
 * limits come back unchanged, and the result never moves farther than the input did.
 */
export function constrain(kulfan, side, around = kulfan) {
  const out = [...kulfan];
  const moves = [side !== 1 ? 1 : 0, side !== 0 ? 1 : 0]; // Upper, lower
  const min = WEIGHT_MIN.map((limit, i) => Math.min(limit, around[i]));
  const max = WEIGHT_MAX.map((limit, i) => Math.max(limit, around[i]));
  const tMin = STATIONS.map((row) => Math.min(T_LIMITS[0], thicknessAt(around, row)));
  const tMax = STATIONS.map((row) => Math.max(T_LIMITS[1], thicknessAt(around, row)));

  // Hildreth's method: sweep over the limits, each with a multiplier (low and high in one signed number)
  const weightMultipliers = new Array(16).fill(0);
  const thicknessMultipliers = new Array(STATIONS.length).fill(0);
  for (let sweep = 0; sweep < 300; sweep++) {
    let moved = 0;
    STATIONS.forEach((row, k) => {
      const norm = row.reduce((sum, b) => sum + b * b, 0) * (moves[0] + moves[1]);
      const free = thicknessAt(out, row) - thicknessMultipliers[k] * norm;
      const next = (Math.min(Math.max(free, tMin[k]), tMax[k]) - free) / norm;
      const step = next - thicknessMultipliers[k];
      thicknessMultipliers[k] = next;
      moved = Math.max(moved, Math.abs(step));
      for (let i = 0; i < 8; i++) {
        out[i] += moves[0] * step * row[i];
        out[i + 8] -= moves[1] * step * row[i];
      }
    });
    for (let i = 0; i < 16; i++) {
      if (!moves[i < 8 ? 0 : 1]) continue;
      const free = out[i] - weightMultipliers[i];
      const next = Math.min(Math.max(free, min[i]), max[i]);
      moved = Math.max(moved, Math.abs(next - out[i]));
      out[i] = next;
      weightMultipliers[i] = next - free;
    }
    if (moved < 1e-8) break;
  }
  return out;
}

/* ---- By search ---- */

// Less drag at the same lift and pitching moment, for as thick a shape. The unknowns are the first 17
// numbers. The gradients are finite differences, because an analysis takes only a fraction of a
// millisecond, and the search direction is that of BFGS, so the cost falls at every step.
const N = 17;
const SPREAD = 1.5; // Degrees. The drag counts here too, so that it cannot fall at one angle only
const STEP = 1e-4; // Of the weights, for the finite differences
const KEEP = [[0.1, 0.85], [0.3, 1], [0.5, 0.9], [0.7, 0.8], [0.9, 0.8]]; // [x, part of the thickness that stays]
const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
const thickness = (kulfan, x) => surfaceY(kulfan, 0, x) - surfaceY(kulfan, 1, x);
const wiggle = (kulfan) => {
  let sum = 0;
  for (const i of [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14]) sum += (kulfan[i - 1] - 2 * kulfan[i] + kulfan[i + 1]) ** 2;
  return sum;
};

/**
 * Yields null after each analysis of a shape, so that the page can spread the work over frames, and
 * {kulfan, alpha, calls} after each step of the search, until the cost stops falling. `alpha` is the
 * angle of the chord line that gives the starting lift. Returns {calls}.
 */
export function* reduceDrag(model, start, alpha0, Re, maxSteps = 90) {
  let calls = 0;
  const run = (kulfan, alpha) => {
    calls += 3;
    return [alpha - SPREAD, alpha, alpha + SPREAD].map((angle) => getAero(model, kulfan, angle, Re));
  };
  const first = run(start, alpha0)[1];
  const thickness0 = KEEP.map(([x]) => thickness(start, x));
  const wiggle0 = wiggle(start) + 0.05;
  const shape = (v) => [...v, start[17]];

  function* evaluate(v, guess) {
    const kulfan = shape(v);
    const [below, here, above] = run(kulfan, guess);
    // The angle that keeps the lift, from the slope of the lift
    const slope = Math.max((above.CL - below.CL) / (2 * SPREAD), 0.04);
    const alpha = guess - Math.min(Math.max((here.CL - first.CL) / slope, -1), 1);
    const p = run(kulfan, alpha);
    let f = 60 * (p[1].CL - first.CL) ** 2 + 800 * Math.max(0, Math.abs(p[1].CM - first.CM) - 0.004) ** 2;
    f += 0.6 * Math.max(0, wiggle(kulfan) / wiggle0 - 1);
    p.forEach(({ CD, confidence }, k) => {
      f += (k === 1 ? 0.5 : 0.25) * Math.log(CD) + 20 * Math.max(0, 0.92 - confidence) ** 2;
    });
    KEEP.forEach(([x, part], i) => (f += 150 * Math.max(0, part - thickness(kulfan, x) / thickness0[i]) ** 2));
    yield null;
    return { f, alpha, guess };
  }

  let x = start.slice(0, N);
  let now = yield* evaluate(x, alpha0);
  function* gradient() {
    now = yield* evaluate(x, now.alpha); // From the same guess as its neighbors below, or the difference would show the guess
    const g = [];
    for (let i = 0; i < N; i++) {
      const y = [...x];
      y[i] += STEP;
      g.push(((yield* evaluate(y, now.guess)).f - now.f) / STEP);
    }
    return g;
  }
  const identity = () => Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => (i === j ? 0.004 : 0)));
  let H = null, g = null, idle = 0;
  for (let k = 0; k < maxSteps; k++) {
    g ??= yield* gradient();
    H ??= identity();
    let d = H.map((row) => -dot(row, g));
    if (dot(d, g) >= 0) {
      H = null;
      d = g.map((v) => -0.004 * v);
    }
    // Backtrack until the cost falls enough. No weight moves more than 0.03 at once.
    let s = Math.min(1, 0.03 / Math.max(...d.map(Math.abs)));
    let next = null, y = null;
    for (let j = 0; j < 9; j++, s *= 0.45) {
      y = constrain(shape(x.map((v, i) => v + s * d[i])), undefined, start).slice(0, N);
      next = yield* evaluate(y, now.alpha);
      if (next.f < now.f + 1e-4 * s * dot(d, g)) break;
      next = null;
    }
    if (!next) {
      if (!H || ++idle > 1) break;
      H = null;
      continue;
    }
    const fall = now.f - next.f;
    const dx = y.map((v, i) => v - x[i]);
    const old = g;
    x = y;
    now = next;
    yield { kulfan: shape(x), alpha: now.alpha, calls };
    idle = fall < 2e-4 ? idle + 1 : 0;
    if (idle > 5) break;
    g = yield* gradient();
    const dg = g.map((v, i) => v - old[i]);
    const sy = dot(dx, dg);
    if (H && sy > 1e-10) { // The BFGS update of the inverse Hessian
      const Hy = H.map((row) => dot(row, dg));
      const yHy = dot(dg, Hy);
      for (let i = 0; i < N; i++) {
        for (let j = 0; j < N; j++) H[i][j] += ((1 + yHy / sy) * dx[i] * dx[j] - dx[i] * Hy[j] - Hy[i] * dx[j]) / sy;
      }
    }
  }
  return { calls };
}
