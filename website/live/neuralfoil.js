// NeuralFoil's network in JavaScript, for the live airfoil on the front page.
// The same computation as neuralfoil/_core.py, one case at a time. live.py writes the
// weights (live.json), and test.mjs compares the results with those of the Python package.

const degrees = Math.PI / 180;

/** Unpack the content of live.json. */
export function loadModel(data) {
  const layers = data.layers.map((layer) => {
    const scale = decode(layer.scale, Float32Array); // One for each column
    const integers = decode(layer.weight, Int16Array);
    const biases = decode(layer.bias, Float32Array);
    // `linear` takes four rows at a time, so fill up the last four with zeros
    const nRows = Math.ceil(biases.length / 4) * 4;
    const weight = new Float64Array(nRows * scale.length);
    const bias = new Float64Array(nRows);
    weight.set(integers.map((value, i) => value * scale[i % scale.length]));
    bias.set(biases);
    return { weight, bias };
  });
  const [mean, whitener] = [data.mean, data.whitener].map((text) => decode(text, Float32Array));
  return { ...data, layers, mean, whitener };
}

function decode(base64, Type) {
  const bytes = Uint8Array.from(atob(base64), (character) => character.charCodeAt(0));
  return Float64Array.from(new Type(bytes.buffer));
}

/**
 * Lift, drag, moment, transition, confidence and boundary layer of one airfoil.
 * `kulfan` has 18 numbers: 8 upper weights, 8 lower weights, leading edge, trailing edge.
 */
export function getAero(model, kulfan, alpha, Re, options = {}) {
  const { mach = 0, nCrit = 9, xtrUpper = 1, xtrLower = 1, boundaryLayer = false } = options;
  const s = model.spec;
  const cosine = Math.cos(alpha * degrees);
  const x = Float64Array.of(
    ...kulfan.slice(0, 17),
    limit(kulfan[17] * s.TE_THICKNESS_SCALE, s.LIMIT_WIDTH, 0),
    Math.sin(2 * alpha * degrees), cosine, 1 - cosine ** 2,
    (Math.log(Re) - s.LN_RE_CENTER) / s.LN_RE_SCALE,
    mach,
    limit((nCrit - s.N_CRIT_CENTER) / s.N_CRIT_SCALE, s.LIMIT_WIDTH, -s.N_CRIT_CENTER / s.N_CRIT_SCALE),
    limit(xtrUpper, s.LIMIT_WIDTH, 0, 1), limit(xtrLower, s.LIMIT_WIDTH, 0, 1),
  );

  // The average over the airfoil and its mirror image, which makes the symmetry exact
  const [inputIndices, inputSigns] = model.inputFlip;
  const mirrored = x.map((_, i) => inputSigns[i] * x[inputIndices[i]]);
  const nOutputs = boundaryLayer ? 200 : 8; // Without the boundary layer, only 6 of them matter
  const y = network(model.layers, x, nOutputs);
  const other = network(model.layers, mirrored, nOutputs);
  const [indices, signs] = model.outputFlip;
  for (let i = 0; i < nOutputs; i++) y[i] = (y[i] + signs[i] * other[indices[i]]) / 2;

  // Less confidence far away from the training data, and where the sides cross
  const distance = squaredDistance(model, x) + squaredDistance(model, mirrored);
  const excessMach = Math.max(mach - s.MAX_MACH, 0) / s.MACH_STANDARD_DEVIATION;
  const factor = Math.exp(-(excessMach ** 2)) * crossingFactor(s, x);
  const aero = {
    confidence: factor / (1 + Math.exp(distance / (4 * x.length) - y[0])),
    CL: y[1] / s.CL_SCALE,
    CD: Math.exp((y[2] - s.LN_CD_SHIFT) * s.LN_CD_SCALE),
    CM: y[3] / s.CM_SCALE,
    transition: [y[4], y[5]].map((value) => limit(value, s.LIMIT_WIDTH, 0, 1, true)),
  };
  if (!boundaryLayer) return aero;

  // Each side, first the upper one, has 32 values of theta, H, and ue/Vinf
  const profile = (side, quantity) => y.subarray(6 + 32 * (3 * side + quantity)).subarray(0, 32);
  aero.ue_over_vinf = [0, 1].map((side) => profile(side, 2));
  aero.H = [0, 1].map((side) => profile(side, 1).map((value) => s.H_REF * Math.exp(value)));
  aero.theta = [0, 1].map((side) =>
    profile(side, 0).map((value, i) =>
      (10 ** value - s.RET_OFFSET) / (Math.hypot(aero.ue_over_vinf[side][i], model.thetaFloor) * Re)));
  return aero;
}

/**
 * `neuralfoil._core.limit()`: x within [lower, upper], joined by a cubic over `width` so that the
 * slopes stay continuous. Inputs blend outside the limit, the transition outputs inside it.
 */
function limit(x, width, lower, upper, inside = false) {
  const atLeast = (x, lower) => {
    const u = x - lower;
    if (inside) return u >= width ? x : u < 0 ? lower : lower + u * u * (2 / width - u / width ** 2);
    return u >= 0 ? x : u < -width ? lower : lower + (u * (u + width) ** 2) / width ** 2;
  };
  if (lower !== undefined) x = atLeast(x, lower);
  if (upper !== undefined) x = -atLeast(-x, -upper);
  return x;
}

const BINOMIALS = [1, 7, 21, 35, 35, 21, 7, 1];

/** `neuralfoil._core.crossing_factor()`: below 1 where the sides cross, from the network's inputs */
function crossingFactor(s, x) {
  let excess = 0;
  for (let i = 0; i < 32; i++) {
    const station = (i + 0.5) / 32; // Those of the boundary layer
    let shapes = 0;
    for (let j = 0; j < 8; j++) {
      shapes += BINOMIALS[j] * station ** j * (1 - station) ** (7 - j) * (x[j] - x[8 + j]);
    }
    const thickness = Math.sqrt(station) * (1 - station) * shapes + (station * x[17]) / s.TE_THICKNESS_SCALE;
    const crossing = -(thickness + s.CROSSING_TOLERANCE); // Beyond the tolerance
    if (crossing > s.CROSSING_ONSET / 600) excess += crossing ** 2 * Math.exp(-s.CROSSING_ONSET / crossing);
  }
  return 1 / (1 + excess / s.CROSSING_SCALE ** 2);
}

/** The residual network */
function network(layers, input, nOutputs) {
  let x = squareplus(linear(layers[0], input));
  for (let i = 1; i < layers.length - 1; i += 2) {
    const branch = squareplus(linear(layers[i], i === 1 ? x : squareplus(x)));
    const change = linear(layers[i + 1], branch);
    for (let j = 0; j < x.length; j++) change[j] += x[j];
    x = change;
  }
  return linear(layers.at(-1), x, nOutputs);
}

function linear({ weight, bias }, x, nRows = bias.length) {
  const n = x.length;
  const y = new Float64Array(nRows);
  // Four rows at a time: twice as fast as one
  for (let row = 0; row < nRows; row += 4) {
    let a = bias[row], b = bias[row + 1], c = bias[row + 2], d = bias[row + 3];
    for (let i = 0, k = row * n; i < n; i++, k++) {
      const value = x[i];
      a += weight[k] * value;
      b += weight[k + n] * value;
      c += weight[k + 2 * n] * value;
      d += weight[k + 3 * n] * value;
    }
    y[row] = a;
    y[row + 1] = b;
    y[row + 2] = c;
    y[row + 3] = d;
  }
  return y;
}

function squareplus(x) {
  const y = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = (x[i] + Math.sqrt(x[i] * x[i] + 1)) / 2;
  return y;
}

/** Squared Mahalanobis distance to the training data */
function squaredDistance({ mean, whitener }, x) {
  const n = x.length;
  let sum = 0;
  for (let row = 0; row < n; row++) {
    let value = 0;
    for (let i = 0; i < n; i++) value += whitener[row * n + i] * (x[i] - mean[i]);
    sum += value * value;
  }
  return sum;
}
