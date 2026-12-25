// Compare the network in JavaScript with the Python package, then write live.html, the first view of
// the live airfoil for the front page. Run it after live.py: `node test.mjs`
import { readFileSync, writeFileSync } from "node:fs";
import { html } from "./live.js";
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
if (failed) process.exit(1);
writeFileSync(new URL("live.html", import.meta.url), html(model));
