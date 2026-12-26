// Checks the maths on synthetic sound. For accuracy on real TV, see tools/train.js.
import test from "node:test";
import assert from "node:assert/strict";
import { Cadence } from "../js/cadence.js";
import { Analyzer, FEATURES, FRAME_SIZE, WARMUP_SECONDS, fft } from "../js/features.js";
import { Decision, normalize, score, train } from "../js/model.js";
import { WEIGHTS, CENTERS, SCALES } from "../js/weights.js";

const RATE = 48000;

// Repeatable noise in -1..1.
let seed = 1;
const noise = () => {
  seed = (seed * 48271) % 2147483647;
  return (2 * seed) / 2147483647 - 1;
};

const talking = (t) => Math.sin(2.1 * t) + Math.sin(3.7 * t) + Math.sin(0.9 * t) > 0;
const speech = (t) => 0.0005 * noise() + (talking(t) ? 0.06 * Math.sin(2 * Math.PI * 300 * t) : 0);

function feed(analyzer, sound, seconds) {
  const frames = Math.ceil((seconds * RATE) / FRAME_SIZE);
  for (let f = 0; f < frames; f++) {
    analyzer.addFrame(Float32Array.from({ length: FRAME_SIZE }, (_, i) => sound((f * FRAME_SIZE + i) / RATE)));
  }
}

const valueOf = (analyzer, key) => analyzer.features()[FEATURES.findIndex((f) => f.key === key)];

test("fft puts a sine in the right bin", () => {
  const re = Float64Array.from({ length: 64 }, (_, i) => Math.cos((2 * Math.PI * 5 * i) / 64));
  const im = new Float64Array(64);
  fft(re, im);
  const power = Array.from(re, (x, i) => Math.hypot(x, im[i]));
  assert.ok(Math.abs(power[5] - 32) < 1e-9);
  assert.ok(power.every((p, i) => i === 5 || i === 59 || p < 1e-9));
});

test("silence is reported as too quiet and doesn't count towards the warm-up", () => {
  const analyzer = new Analyzer(RATE);
  feed(analyzer, () => 0, 30);
  assert.ok(analyzer.tooQuiet);
  assert.equal(analyzer.secondsUntilReady, WARMUP_SECONDS);
  feed(analyzer, speech, 1.1);
  assert.ok(!analyzer.tooQuiet);
});

test("a change of sound shows up against the usual sound", () => {
  const analyzer = new Analyzer(RATE);
  feed(analyzer, speech, 90);
  const before = ["shift", "variety", "louder"].map((key) => valueOf(analyzer, key));
  feed(analyzer, () => 0.3 * noise(), 20);
  const after = ["shift", "variety", "louder"].map((key) => valueOf(analyzer, key));
  after.forEach((x, i) => assert.ok(x > before[i] + 1, `${before[i]} -> ${x}`));
});

test("cadence notices cuts 30 and 15 seconds apart, but not irregular pauses", () => {
  const FPS = RATE / FRAME_SIZE;
  const listen = (dips) => {
    const cadence = new Cadence(FPS);
    const at = new Set(dips.flatMap((s) => [0, 1, 2].map((n) => Math.round(s * FPS) + n)));
    for (let f = 0; f < 200 * FPS; f++) cadence.addFrame(at.has(f) ? -60 : -20 + noise());
    return cadence.probability;
  };
  assert.ok(listen([100, 130, 145, 175, 190]) > 0.7); // the show may be back after any cut
  assert.ok(listen([100, 118, 141, 163, 187]) < 0.3);
});

test("there is one finite weight per feature", () => {
  for (const list of [WEIGHTS, CENTERS, SCALES]) {
    assert.equal(list.length, FEATURES.length);
    assert.ok(list.every(Number.isFinite));
  }
  assert.ok(SCALES.every((s) => s > 0));
  assert.ok(WEIGHTS.some((w) => w !== 0));
});

test("examples can overrule the learned weights", () => {
  const start = train([]);
  const sign = start.slice(1).map(Math.sign);
  const examples = Array.from({ length: 40 }, (_, i) => ({ x: sign.map((s) => (i % 2 ? -s : s)), ad: i % 2 === 1 }));
  assert.ok(score(start, sign) > score(start, sign.map((s) => -s)));
  const weights = train(examples);
  assert.ok(score(weights, sign) < 0);
  assert.ok(score(weights, sign.map((s) => -s)) > 0);
});

test("training stays finite with many extreme examples", () => {
  const examples = Array.from({ length: 500 }, (_, i) => ({ x: FEATURES.map(() => (i % 2 ? 3 : -3)), ad: i % 5 === 0 }));
  assert.ok(train(examples).every(Number.isFinite));
});

test("normalize clamps extreme values", () => {
  assert.ok(normalize(FEATURES.map(() => 1e9)).every((x) => x === 3));
});

test("one odd second does not flip the verdict, but sustained evidence does", () => {
  const decision = new Decision();
  for (let i = 0; i < 200; i++) decision.update(-1.5);
  assert.equal(decision.state, "show");
  assert.equal(decision.update(3), "show");
  let seconds = 1;
  while (decision.update(2) !== "ad") seconds++;
  assert.ok(seconds > 2 && seconds < 20, `took ${seconds} s`);
});

test("without evidence, a break is assumed to end after a few minutes", () => {
  const decision = new Decision();
  for (let i = 0; i < 60; i++) decision.update(3);
  assert.equal(decision.state, "ad");
  for (let i = 0; i < 300; i++) decision.update(0);
  assert.equal(decision.state, "show");
  assert.ok(decision.probability >= 0 && decision.probability <= 1);
});
