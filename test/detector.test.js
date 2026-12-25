// Checks the maths on synthetic sound. This says nothing about accuracy on real TV.
import test from "node:test";
import assert from "node:assert/strict";
import { Analyzer, FEATURES, FRAME_SIZE, fft, normalize } from "../js/features.js";
import { Decision, predict, train } from "../js/model.js";

const RATE = 48000;

// Repeatable noise in -1..1.
let seed = 1;
const noise = () => {
  seed = (seed * 48271) % 2147483647;
  return (2 * seed) / 2147483647 - 1;
};

// Dense and loud, with a 120 bpm beat.
const adLike = (t) => noise() * (0.12 + 0.2 * Math.exp(-12 * (t % 0.5)));
// Low-pitched bursts with irregular gaps over a faint noise floor.
const showLike = (t) => {
  const talking = Math.sin(2.1 * t) + Math.sin(3.7 * t) + Math.sin(0.9 * t) > 0;
  return 0.0005 * noise() + (talking ? 0.06 * Math.sin(2 * Math.PI * 300 * t) : 0);
};

function feed(analyzer, sound, seconds) {
  const frames = Math.ceil((seconds * RATE) / FRAME_SIZE);
  for (let f = 0; f < frames; f++) {
    analyzer.addFrame(Float32Array.from({ length: FRAME_SIZE }, (_, i) => sound((f * FRAME_SIZE + i) / RATE)));
  }
}

function measure(sound) {
  const analyzer = new Analyzer(RATE);
  feed(analyzer, sound, 11);
  return analyzer.summary();
}

test("fft puts a sine in the right bin", () => {
  const re = Float64Array.from({ length: 64 }, (_, i) => Math.cos((2 * Math.PI * 5 * i) / 64));
  const im = new Float64Array(64);
  fft(re, im);
  const power = Array.from(re, (x, i) => Math.hypot(x, im[i]));
  assert.ok(Math.abs(power[5] - 32) < 1e-9);
  assert.ok(power.every((p, i) => i === 5 || i === 59 || p < 1e-9));
});

test("silence is reported as too quiet", () => {
  assert.equal(measure(() => 0), null);
});

test("features separate dense sound from sparse sound", () => {
  const ad = measure(adLike);
  const show = measure(showLike);
  assert.ok(ad.spread < show.spread);
  assert.ok(ad.pauses < show.pauses);
  assert.ok(ad.beat > show.beat);
  assert.ok(ad.brightness > show.brightness);
});

test("level rises when the sound gets louder", () => {
  const analyzer = new Analyzer(RATE);
  feed(analyzer, () => 0.05 * noise(), 11);
  for (let i = 0; i < 5; i++) analyzer.summary();
  feed(analyzer, () => 0.1 * noise(), 11);
  assert.ok(Math.abs(analyzer.summary().level - 6) < 0.5);
});

test("starting weights lean the right way", () => {
  const weights = train([]);
  assert.ok(predict(weights, normalize(measure(adLike))) > 0.65);
  assert.ok(predict(weights, normalize(measure(showLike))) < 0.35);
});

test("examples can overrule the starting weights", () => {
  const ad = normalize(measure(showLike));
  const show = normalize(measure(adLike));
  const examples = Array.from({ length: 20 }, (_, i) => ({ x: i % 2 ? ad : show, ad: i % 2 === 1 }));
  const weights = train(examples);
  assert.ok(predict(weights, ad) > 0.65);
  assert.ok(predict(weights, show) < 0.35);
});

test("training stays finite with many extreme examples", () => {
  const examples = Array.from({ length: 500 }, (_, i) => ({ x: FEATURES.map(() => (i % 2 ? 3 : -3)), ad: i % 5 === 0 }));
  assert.ok(train(examples).every(Number.isFinite));
});

test("one odd second does not flip the verdict, but sustained evidence does", () => {
  const decision = new Decision();
  assert.equal(decision.update(0.1), "show");
  for (let i = 0; i < 300; i++) decision.update(0.1);
  assert.equal(decision.update(1), "show");
  let seconds = 1;
  while (decision.update(0.95) !== "ad") seconds++;
  assert.ok(seconds > 3 && seconds < 20, `took ${seconds} s`);
});

test("without evidence, belief drifts back to the usual share of ads", () => {
  const decision = new Decision();
  for (let i = 0; i < 20; i++) decision.update(1);
  assert.ok(decision.probability > 0.95);
  for (let i = 0; i < 3600; i++) decision.update(null);
  assert.ok(Math.abs(decision.probability - 0.2) < 0.01);
});

test("extreme scores keep the belief finite", () => {
  const decision = new Decision();
  for (let i = 0; i < 5000; i++) decision.update(i < 2500 ? 0 : 1);
  assert.ok(decision.probability > 0.95 && decision.probability < 1);
});
