// Compare the network in JavaScript with the Python package, check the new shapes of design.js,
// then write live.html, the first view of the live airfoil for the front page. Run it after
// live.py, with the Python that has NeuralFoil: `node test.mjs <python>`
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { constrain, drag, reduceDrag, surfaceY } from "./design.js";
import { firstState, html, shapeOf, view } from "./live.js";
import { getAero, loadModel } from "./neuralfoil.js";

const read = (name) => JSON.parse(readFileSync(new URL(name, import.meta.url)));
const model = loadModel(read("live.json"));
const { kulfan, conditions, results, byName } = read("live-test.json");

// Largest differences that are allowed: much less than the page shows, and than NeuralFoil's own error
const limits = {
  CD: 0.002, theta: 0.01, H: 0.005, // Relative
  CL: 0.001, CM: 0.0005, confidence: 0.005, transition: 0.002, ue_over_vinf: 0.005, // Absolute
};
const relative = ["CD", "theta", "H"];
const largest = Object.fromEntries(Object.keys(limits).map((key) => [key, 0]));
const compare = (key, ours, theirs) => {
  const a = [ours].flat().flatMap((x) => (x.length ? [...x] : x));
  const b = [theirs].flat(2);
  if (a.length !== b.length) throw new Error(`${key}: ${a.length} values instead of ${b.length}`);
  b.forEach((value, i) => {
    const difference = Math.abs(a[i] - value) / (relative.includes(key) ? Math.abs(value) : 1);
    if (!(difference <= largest[key])) largest[key] = difference; // Also keeps NaN
  });
};

kulfan.forEach((shape, i) => {
  const c = Object.fromEntries(Object.entries(conditions).map(([key, values]) => [key, values[i]]));
  const options = { mach: c.mach, nCrit: c.n_crit, xtrUpper: c.xtr_upper, xtrLower: c.xtr_lower };
  const aero = getAero(model, shape, c.alpha, c.Re, { ...options, boundaryLayer: true });
  for (const key in limits) compare(key, aero[key], results[key][i]);
});

// The airfoils by name, as in the line of Python on the page
for (const [name, [CL, CD]] of Object.entries(byName)) {
  const { kulfan, tilt } = model.airfoils[name];
  const aero = getAero(model, kulfan, 5 + tilt, 1e6);
  compare("CL", aero.CL, CL);
  compare("CD", aero.CD, CD);
}

console.log(`Largest differences to NeuralFoil ${model.version} in ${kulfan.length} cases:`);
let failed = false;
for (const [key, limit] of Object.entries(limits)) {
  const ok = largest[key] <= limit;
  failed ||= !ok;
  const kind = relative.includes(key) ? "relative" : "absolute";
  console.log(`${ok ? "ok    " : "FAILED"} ${key.padEnd(13)} ${largest[key].toExponential(1)} (${kind}, allowed ${limit})`);
}

// Dragging keeps every shape valid, however wild the pointer: its thickness is sqrt(x) (1 - x) T(x)
// plus that of the trailing edge, and T stays well above zero
let thinnest = Infinity;
let seed = 1;
const random = () => ((seed = (seed * 48271) % 2147483647) / 2147483647);
for (const { kulfan } of Object.values(model.airfoils)) {
  for (const side of [0, 1]) {
    for (let i = 0; i < 20; i++) {
      const x = 0.01 + 0.96 * random();
      const target = surfaceY(kulfan, side, x) + (random() - 0.5) * (i < 10 ? 0.1 : 2);
      const shape = constrain(drag(kulfan, side, x, target), side, kulfan);
      for (let k = 1; k < 200; k++) {
        const along = k / 200;
        const thickness = surfaceY(shape, 0, along) - surfaceY(shape, 1, along) - along * shape[17];
        thinnest = Math.min(thinnest, thickness / (Math.sqrt(along) * (1 - along)));
      }
    }
  }
}
const isValid = thinnest > 0.03; // The limit, 0.06, holds at 21 stations, and between them T dips a little
console.log(`${isValid ? "ok    " : "FAILED"} dragged shapes: T is never below ${thinnest.toFixed(3)}`);
failed ||= !isValid;

// The search finds less drag at the same lift for each airfoil of the picker, at the first state
const thickest = (kulfan) => Math.max(...Array.from({ length: 99 }, (_, i) => surfaceY(kulfan, 0, (i + 1) / 100) - surfaceY(kulfan, 1, (i + 1) / 100)));
const searched = [];
const Re = Number((10 ** firstState.logRe).toPrecision(2));
for (const name of Object.keys(model.airfoils)) {
  const state = { ...firstState, airfoil: name };
  const { kulfan, tilt } = shapeOf(model, state);
  let last;
  for (const step of reduceDrag(model, kulfan, state.alpha + tilt, Re)) last = step ?? last;
  const [before, after] = [[kulfan, state.alpha + tilt], [last.kulfan, last.alpha]].map(([k, a]) => getAero(model, k, a, Re));
  const ok = after.CD < 0.97 * before.CD && Math.abs(after.CL - before.CL) < 0.01 && thickest(last.kulfan) > 0.9 * thickest(kulfan);
  failed ||= !ok;
  console.log(`${ok ? "ok    " : "FAILED"} search, ${name.padEnd(8)} drag ${(100 * (after.CD / before.CD - 1)).toFixed(0)}%, lift ${(after.CL - before.CL).toFixed(4)}, thickness ${(100 * (thickest(last.kulfan) / thickest(kulfan) - 1)).toFixed(0)}%`);
  searched.push({ ...state, shape: { kulfan: last.kulfan, tilt }, alpha: last.alpha - tilt });
}

// The line of Python on the page gives the numbers that it shows, after a search, and its rounded
// weights change them by less than their last digit
const views = searched.map((state) => view(model, state));
const python = `
import json, sys
results = []
for line in json.load(sys.stdin):
    space = {}
    exec(line, space)
    results.append([float(space["aero"][key]) for key in ("CL", "CD", "analysis_confidence")])
print(json.dumps(results))`;
const answers = JSON.parse(execFileSync(process.argv[2] ?? "python3", ["-c", python], { input: JSON.stringify(views.map((v) => v.python)) }));
const digits = { CL: 0.01, CD: 0.0001, confidence: 0.01 };
let worst = { python: 0, rounding: 0 };
views.forEach((v, i) => {
  Object.entries(digits).forEach(([key, digit], k) => {
    const shown = Number(v[key].replace("%", "")) / (key === "confidence" ? 100 : 1);
    worst.python = Math.max(worst.python, Math.abs(answers[i][k] - shown) / digit);
  });
  const line = v.python;
  if (!line.includes("get_aero_from_kulfan_parameters({")) return (worst.rounding = Infinity); // A changed shape has no name
  const rounded = JSON.parse(line.slice(line.indexOf("({") + 1, line.indexOf("}, alpha=") + 1));
  const kulfan = [...rounded.upper_weights, ...rounded.lower_weights, rounded.leading_edge_weight, rounded.TE_thickness];
  const alpha = Number(line.match(/alpha=([-0-9.]+)/)[1]);
  const { kulfan: exact, tilt } = shapeOf(model, searched[i]);
  const [ofLine, ofPage] = [getAero(model, kulfan, alpha, Re), getAero(model, exact, searched[i].alpha + tilt, Re)];
  for (const [key, digit] of Object.entries(digits)) {
    worst.rounding = Math.max(worst.rounding, Math.abs(ofLine[key] - ofPage[key]) / digit);
  }
});
const isRight = worst.python <= 1 && worst.rounding < 0.5;
console.log(`${isRight ? "ok    " : "FAILED"} Python's results for the lines on the page differ by ${worst.python.toFixed(2)} of the last digit shown, the rounding in them by ${worst.rounding.toFixed(2)}`);
failed ||= !isRight;

if (failed) process.exit(1);
writeFileSync(new URL("live.html", import.meta.url), html(model));
