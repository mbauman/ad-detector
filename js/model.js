// Logistic regression that starts from hand-picked weights and moves away from them
// only as far as the labelled examples justify.

import { FEATURES } from "./features.js";

// The leading 1 in each input pairs with this bias. It is neutral because Decision
// already accounts for ads being the minority of airtime.
const PRIOR = [0, ...FEATURES.map((f) => f.weight)];
const PRIOR_STRENGTH = 2; // higher = more examples needed to overrule the starting guess
const STEPS = 500;

const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);

// Score from 0 (show) to 1 (ad) for normalized features x, judged on sound alone.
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

// Typical lengths, in seconds, of a stretch of show and of an ad break.
const SHOW_SECONDS = 12 * 60;
const BREAK_SECONDS = 3 * 60;
// Successive 10-second windows share 90% of their audio, so they are far from independent
// evidence. Lower is steadier but slower to notice a change.
const EVIDENCE_WEIGHT = 0.2;
const MAX_CERTAINTY = 0.98; // never let one score count as proof

const logit = (p) => Math.log(p / (1 - p));

// Two-state hidden Markov model (ad or show), updated once a second.
export class Decision {
  constructor() {
    this.probability = BREAK_SECONDS / (BREAK_SECONDS + SHOW_SECONDS);
    this.state = "unsure";
    this.started = false;
  }

  // score: the classifier's output, or null for a second with nothing to judge.
  update(score) {
    // Predict: a break may have started or ended since the last update.
    const p = this.probability;
    this.probability = p * (1 - 1 / BREAK_SECONDS) + (1 - p) / SHOW_SECONDS;
    if (score === null) return this.state;

    // Update: the first window is all new audio, so it counts in full.
    const weight = this.started ? EVIDENCE_WEIGHT : 1;
    this.started = true;
    const capped = Math.min(MAX_CERTAINTY, Math.max(1 - MAX_CERTAINTY, score));
    this.probability = sigmoid(logit(this.probability) + weight * logit(capped));

    if (this.probability > 0.65) this.state = "ad";
    else if (this.probability < 0.35) this.state = "show";
    return this.state;
  }
}
