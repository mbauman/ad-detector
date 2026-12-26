// Learns js/weights.js from recorded broadcasts and reports accuracy.
//
//   node tools/train.js <dir>          leave-one-show-out accuracy, then write the weights
//   node tools/train.js <dir> check    accuracy of the current weights on the CHECK shows
//
// <dir> holds two mono 48 kHz 32-bit float files per show: <name>.f32 straight from the
// recording, and <name>_room.f32 with room echo and background noise added:
//   ffmpeg -i show.mp4 -vn -ac 1 -ar 48000 -f f32le name.f32

import fs from "node:fs";
import { Analyzer, FEATURES, FRAME_SIZE } from "../js/features.js";
import { Decision, normalize, score, train } from "../js/model.js";
import { CHECK, LEARN } from "./recordings.js";

const RATE = 48000;
const LABEL_DELAY = 3.5; // the frames used for labelling show the end of each 5-second slot
const EDGE = 3; // seconds around each change that are left out of the scores
const RIDGE = 0.003;

const [dir, mode] = process.argv.slice(2);
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const seconds = (text) => {
  const [m, s] = text.split(":").map(Number);
  return m * 60 + s && m * 60 + s + LABEL_DELAY;
};
const ranges = (text) => (text ? text.split(" ").map((r) => r.split("-").map(seconds)) : []);

function load(name, show) {
  const file = fs.openSync(`${dir}/${name}.f32`);
  const buffer = new Float32Array(FRAME_SIZE);
  const analyzer = new Analyzer(RATE);
  const ads = ranges(show.ads);
  const unclear = ranges(show.unclear);
  const rows = [];
  for (let n = 1; fs.readSync(file, buffer, 0, buffer.byteLength, null) === buffer.byteLength; n++) {
    const time = (n * FRAME_SIZE) / RATE;
    if (time > seconds(show.end)) break;
    if (!analyzer.addFrame(buffer) || analyzer.secondsUntilReady || analyzer.tooQuiet) continue;
    rows.push({
      time,
      raw: analyzer.features(),
      ad: ads.some(([a, b]) => time >= a && time < b),
      counts: !ads.some(([a, b]) => Math.abs(time - a) < EDGE || Math.abs(time - b) < EDGE) &&
        !unclear.some(([a, b]) => time >= a && time < b),
    });
  }
  fs.closeSync(file);
  return { name, rows, ads };
}

// Weighted logistic regression, every recording counting equally and ads as much as show.
function fit(recordings) {
  const rows = recordings.flatMap(({ rows }) => {
    const used = rows.filter((r) => r.counts);
    const ads = used.filter((r) => r.ad).length;
    return used.map((r) => ({ ...r, share: 1 / (2 * recordings.length * (r.ad ? ads : used.length - ads)) }));
  });
  const columns = FEATURES.map((_, i) => rows.map((r) => r.raw[i]));
  const centers = columns.map(mean);
  const scales = columns.map((c, i) => Math.sqrt(mean(c.map((x) => (x - centers[i]) ** 2))));
  const inputs = rows.map((r) => [1, ...r.raw.map((x, i) => Math.max(-3, Math.min(3, (x - centers[i]) / scales[i])))]);
  let weights = Array(FEATURES.length + 1).fill(0);
  let ahead = weights;
  const rate = 1 / (0.25 * mean(inputs.map((x) => x.reduce((s, v) => s + v * v, 0))) + RIDGE) / 2;
  for (let step = 1; step <= 1000; step++) {
    const gradient = ahead.map((w, i) => (i ? RIDGE * w : 0));
    inputs.forEach((x, n) => {
      const z = x.reduce((s, v, i) => s + v * ahead[i], 0);
      const error = rows[n].share * (1 / (1 + Math.exp(-z)) - (rows[n].ad ? 1 : 0));
      x.forEach((v, i) => (gradient[i] += error * v));
    });
    const next = ahead.map((w, i) => w - rate * gradient[i]);
    ahead = next.map((w, i) => w + ((step - 1) / (step + 2)) * (w - weights[i]));
    weights = next;
  }
  return { centers, scales, weights };
}

const scoreWith = ({ centers, scales, weights }) => (raw) =>
  weights[0] + raw.reduce((s, x, i) => s + weights[i + 1] * Math.max(-3, Math.min(3, (x - centers[i]) / scales[i])), 0);

function evaluate({ name, rows, ads }, toScore) {
  const decision = new Decision();
  const states = rows.map((r) => decision.update(toScore(r.raw)));
  const share = (ad) => {
    const group = rows.map((r, i) => [r, states[i]]).filter(([r]) => r.counts && r.ad === ad);
    return (100 * group.filter(([, s]) => (s === "ad") === ad).length) / group.length;
  };
  const delays = ads.filter(([a, b]) => a > rows[0].time && b - a > 20).map(([a, b]) => {
    const hit = rows.findIndex((r, i) => r.time >= a && r.time < b && states[i] === "ad");
    return hit < 0 ? "missed" : Math.round(rows[hit].time - a);
  });
  const counted = rows.map((r, i) => [r, states[i]]).filter(([r]) => r.counts);
  return {
    name,
    "right %": +((100 * counted.filter(([r, s]) => (s === "ad") === r.ad).length) / counted.length).toFixed(1),
    "ads right %": +share(true).toFixed(1),
    "show right %": +share(false).toFixed(1),
    flips: states.filter((s, i) => i && s !== states[i - 1]).length,
    "true changes": ads.flat().filter((t) => t > rows[0].time && t < rows.at(-1).time).length,
    "seconds to notice": delays.join(" "),
  };
}

function report(results) {
  const average = { name: "average" };
  for (const key of ["right %", "ads right %", "show right %"]) average[key] = +mean(results.map((r) => r[key])).toFixed(1);
  console.table([...results, average]);
}

const loadAll = (shows) =>
  Object.entries(shows).flatMap(([name, show]) => [load(name, show), load(`${name}_room`, show)]);
const showOf = (name) => name.replace("_room", "");

if (mode === "check") {
  const weights = train([]);
  report(loadAll(CHECK).map((r) => evaluate(r, (raw) => score(weights, normalize(raw)))));
} else {
  const recordings = loadAll(LEARN);
  report(
    Object.keys(LEARN).flatMap((held) => {
      const toScore = scoreWith(fit(recordings.filter((r) => showOf(r.name) !== held)));
      return recordings.filter((r) => showOf(r.name) === held).map((r) => evaluate(r, toScore));
    }),
  );
  const { centers, scales, weights } = fit(recordings);
  const list = (xs) => `[${xs.map((x) => +x.toFixed(4)).join(", ")}]`;
  fs.writeFileSync(
    new URL("../js/weights.js", import.meta.url),
    `// Written by tools/train.js. One entry per feature, in the order of FEATURES.
export const CENTERS = ${list(centers)};
export const SCALES = ${list(scales)};
export const WEIGHTS = ${list(weights.slice(1))};
export const BIAS = ${+weights[0].toFixed(4)};
`,
  );
}
