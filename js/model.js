// Combines the features into a score, and the scores over time into a verdict.

import { BIAS, CENTERS, SCALES, WEIGHTS } from "./weights.js";

const START = [BIAS, ...WEIGHTS]; // the leading 1 in each input pairs with the bias
const PRIOR_STRENGTH = 2; // higher = more examples needed to move the learned weights
const STEPS = 500;

const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);

// Raw feature values -> clamped, comparable numbers.
export const normalize = (raw) =>
  raw.map((x, i) => Math.max(-3, Math.min(3, (x - CENTERS[i]) / SCALES[i])));

// Above 0 sounds like an ad, below 0 like a show. Takes normalized features.
export const score = (weights, x) => dot(weights, [1, ...x]);

// Adjusts the learned weights to fit the user's own examples: [{ x: normalized, ad: boolean }].
// They move only as far as the examples justify.
export function train(examples) {
  const weights = [...START];
  if (!examples.length) return weights;

  // Balance the classes so labelling mostly one kind doesn't bias every answer.
  const ads = examples.filter((e) => e.ad).length;
  const shows = examples.length - ads;
  const balance = (count) => (ads && shows ? examples.length / (2 * count) : 1);
  const rows = examples.map(({ x, ad }) => ({
    x: [1, ...x],
    y: ad ? 1 : 0,
    importance: balance(ad ? ads : shows),
  }));

  // Step size from the curvature bound, so gradient descent cannot diverge.
  const curvature = rows.reduce((sum, r) => sum + (r.importance * dot(r.x, r.x)) / 4, 0);
  const rate = 1 / (PRIOR_STRENGTH + curvature);

  for (let step = 0; step < STEPS; step++) {
    const gradient = weights.map((w, i) => PRIOR_STRENGTH * (w - START[i]));
    for (const { x, y, importance } of rows) {
      const error = importance * (sigmoid(dot(weights, x)) - y);
      for (let i = 0; i < x.length; i++) gradient[i] += error * x[i];
    }
    for (let i = 0; i < weights.length; i++) weights[i] -= rate * gradient[i];
  }
  return weights;
}

const TYPICAL_SHOW = 420; // seconds between breaks
const TYPICAL_BREAK = 130;
const LONGEST = 1500;
const EVIDENCE_WEIGHT = 0.35; // successive scores share most of their audio
const MAX_SCORE = 3; // never let one second count as proof

// Chance that a stretch ends at each age in seconds, given that it has lasted that long.
// Lengths follow a bell curve on a log scale around the typical one.
function endChances(typical, spread) {
  const lengths = Array.from({ length: LONGEST }, (_, i) => {
    const seconds = i + 1;
    return Math.exp(-0.5 * (Math.log(seconds / typical) / spread) ** 2) / seconds;
  });
  let left = lengths.reduce((a, b) => a + b);
  return lengths.map((x) => {
    const chance = x / left;
    left -= x;
    return Math.min(0.5, Math.max(1e-5, chance));
  });
}

// Tracks how likely it is that a show or a break is on, and for how long it has been. A break
// that just started is expected to last a couple of minutes, and a show that just came back is
// expected to stay a while.
export class Decision {
  constructor() {
    this.ends = { show: endChances(TYPICAL_SHOW, 0.7), ad: endChances(TYPICAL_BREAK, 0.45) };
    // Listening can start at any point, so spread the odds over all plausible ages.
    const spread = (total, typical) =>
      Float64Array.from({ length: LONGEST }, (_, age) => (age < typical ? total / typical : 0));
    this.show = spread(0.8, TYPICAL_SHOW);
    this.ad = spread(0.2, TYPICAL_BREAK);
    this.state = "unsure";
  }

  get probability() {
    return this.ad.reduce((a, b) => a + b);
  }

  // Call once a second.
  update(score) {
    const [show, showEnding] = this.#age("show");
    const [ad, adEnding] = this.#age("ad");
    show[0] += adEnding;
    ad[0] += showEnding;

    const capped = Math.max(-MAX_SCORE, Math.min(MAX_SCORE, score));
    const evidence = Math.exp(EVIDENCE_WEIGHT * capped);
    const total = show.reduce((a, b) => a + b) + evidence * ad.reduce((a, b) => a + b);
    this.show = show.map((p) => p / total);
    this.ad = ad.map((p) => (p * evidence) / total);

    if (this.probability > 0.6) this.state = "ad";
    else if (this.probability < 0.4) this.state = "show";
    return this.state;
  }

  // One second passes: returns the stretches that continue and the share that ends.
  #age(kind) {
    const next = new Float64Array(LONGEST);
    let ending = 0;
    this[kind].forEach((p, age) => {
      const ends = p * this.ends[kind][age];
      ending += ends;
      next[Math.min(LONGEST - 1, age + 1)] += p - ends;
    });
    return [next, ending];
  }
}
