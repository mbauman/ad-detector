// Logistic regression that starts from hand-picked weights and moves away from them
// only as far as the labelled examples justify.

import { FEATURES } from "./features.js";

// The leading 1 in each input pairs with this bias: ads are the minority of airtime.
const PRIOR = [-0.8, ...FEATURES.map((f) => f.weight)];
const PRIOR_STRENGTH = 2; // higher = more examples needed to overrule the starting guess
const STEPS = 500;

const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);

// Probability that normalized features x came from an ad.
export const predict = (weights, x) => sigmoid(dot(weights, [1, ...x]));

// examples: [{ x: normalized features, ad: boolean }]
export function train(examples) {
  const weights = [...PRIOR];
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
    const gradient = weights.map((w, i) => PRIOR_STRENGTH * (w - PRIOR[i]));
    for (const { x, y, importance } of rows) {
      const error = importance * (sigmoid(dot(weights, x)) - y);
      for (let i = 0; i < x.length; i++) gradient[i] += error * x[i];
    }
    for (let i = 0; i < weights.length; i++) weights[i] -= rate * gradient[i];
  }
  return weights;
}

// Smooths per-second probabilities and only changes its mind on clear evidence.
export class Decision {
  constructor() {
    this.probability = null;
    this.state = "unsure";
  }

  update(p) {
    this.probability = this.probability === null ? p : this.probability + 0.3 * (p - this.probability);
    if (this.probability > 0.65) this.state = "ad";
    else if (this.probability < 0.35) this.state = "show";
    return this.state;
  }
}
