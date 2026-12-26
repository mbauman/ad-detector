// Turns raw audio into a handful of numbers describing the sound right now, mostly relative to
// how this programme usually sounds. No browser APIs here, so it can be tested on its own.

import { Cadence } from "./cadence.js";

export const FRAME_SIZE = 2048;
export const WARMUP_SECONDS = 20;
const HISTORY_SECONDS = 300; // what counts as "usual"
const QUIET_DB = -70;
const BANDS = 24;
const TONE_BANDS = 8; // coarser bands for comparing tone colour

// The order here matches the learned weights in weights.js.
export const FEATURES = [
  { key: "shift", label: "Different from the usual sound" },
  { key: "variety", label: "Keeps changing character" },
  { key: "busy", label: "Busy sound" },
  { key: "busier", label: "Busier than usual" },
  { key: "gaps", label: "Gaps between sounds" },
  { key: "swings", label: "Swings in volume" },
  { key: "bassier", label: "More bass than usual" },
  { key: "louder", label: "Louder than usual" },
  { key: "cadence", label: "Cuts every 15 or 30 seconds" },
];

const db = (power) => 10 * Math.log10(power + 1e-12);
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const rms = (xs) => Math.sqrt(mean(xs.map((x) => x * x)));

function median(xs) {
  const sorted = Float64Array.from(xs).sort();
  return sorted[Math.round((sorted.length - 1) / 2)];
}

function deviation(xs) {
  const average = mean(xs);
  return rms(xs.map((x) => x - average));
}

// Average tone colour over some seconds, and the difference between two of them in dB.
const averageTone = (seconds) => seconds[0].tone.map((_, i) => mean(seconds.map((s) => s.tone[i])));
const toneDistance = (a, b) => rms(a.map((x, i) => x - b[i]));

// In-place radix-2 FFT.
export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let size = 2; size <= n; size *= 2) {
    const half = size / 2;
    for (let k = 0; k < half; k++) {
      const angle = (-2 * Math.PI * k) / size;
      const c = Math.cos(angle);
      const s = Math.sin(angle);
      for (let a = k; a < n; a += size) {
        const b = a + half;
        const tr = re[b] * c - im[b] * s;
        const ti = re[b] * s + im[b] * c;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
      }
    }
  }
}

const HANN = Float64Array.from(
  { length: FRAME_SIZE },
  (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FRAME_SIZE),
);

export class Analyzer {
  constructor(sampleRate) {
    this.framesPerSecond = Math.round(sampleRate / FRAME_SIZE);
    this.cadence = new Cadence(sampleRate / FRAME_SIZE);
    this.previousBands = null;
    this.frames = []; // the second being collected
    this.history = []; // finished seconds, oldest first; silent ones are left out
    this.silentSeconds = 0;

    // Log-spaced bands from 60 Hz to 8 kHz (or as high as the microphone goes).
    this.binHz = sampleRate / FRAME_SIZE;
    const top = Math.min(8000, sampleRate / 2);
    this.bandOfBin = Array.from({ length: FRAME_SIZE / 2 }, (_, bin) => {
      const hz = bin * this.binHz;
      if (hz < 60 || hz >= top) return -1;
      return Math.floor((BANDS * Math.log(hz / 60)) / Math.log(top / 60));
    });
  }

  // Returns true each time another second is complete.
  addFrame(samples) {
    const re = Float64Array.from(samples, (x, i) => x * HANN[i]);
    const im = new Float64Array(FRAME_SIZE);
    fft(re, im);

    const bandPower = new Float64Array(BANDS);
    let total = 1e-12;
    let bass = 0;
    for (let bin = 1; bin < this.bandOfBin.length; bin++) {
      const band = this.bandOfBin[bin];
      if (band < 0) continue;
      const power = (re[bin] ** 2 + im[bin] ** 2) / FRAME_SIZE ** 2;
      bandPower[band] += power;
      total += power;
      if (bin * this.binHz < 200) bass += power;
    }
    const bands = Array.from(bandPower, db);
    const previous = this.previousBands ?? bands;
    this.previousBands = bands;

    const level = db(mean(Array.from(samples, (x) => x * x)));
    this.cadence.addFrame(level);
    this.frames.push({
      bands,
      level,
      bass: db(bass / total),
      onset: mean(bands.map((x, i) => Math.max(x - previous[i], 0))),
    });
    if (this.frames.length < this.framesPerSecond) return false;
    this.#finishSecond();
    return true;
  }

  #finishSecond() {
    const { frames } = this;
    this.frames = [];
    const levels = frames.map((f) => f.level);
    if (Math.max(...levels) < QUIET_DB) {
      this.silentSeconds++;
      return;
    }
    this.silentSeconds = 0;

    const width = BANDS / TONE_BANDS;
    const tone = Array.from({ length: TONE_BANDS }, (_, i) =>
      mean(frames.map((f) => mean(f.bands.slice(i * width, (i + 1) * width)))),
    );
    const overall = mean(tone);
    this.history.push({
      tone: tone.map((x) => x - overall), // so loudness doesn't count as tone
      level: mean(levels),
      range: Math.max(...levels) - Math.min(...levels),
      busy: mean(frames.map((f) => f.onset)),
      bass: mean(frames.map((f) => f.bass)),
    });
    if (this.history.length > HISTORY_SECONDS) this.history.shift();
  }

  get secondsUntilReady() {
    return Math.max(0, WARMUP_SECONDS - this.history.length);
  }

  get tooQuiet() {
    return this.silentSeconds >= 5;
  }

  // Raw feature values, in the order of FEATURES. Needs WARMUP_SECONDS of sound first.
  features() {
    const { history } = this;
    const last10 = history.slice(-10);
    const last30 = history.slice(-30);
    const usual = (key) => median(history.map((s) => s[key]));
    const average = (seconds, key) => mean(seconds.map((s) => s[key]));

    // Tone colour of each 10-second block over the last minute, newest first.
    const blocks = [];
    for (let end = history.length; end >= 10 && blocks.length < 6; end -= 10) {
      blocks.push(averageTone(history.slice(end - 10, end)));
    }

    const chance = this.cadence.probability;
    const values = {
      shift: toneDistance(blocks[0], averageTone(history)),
      variety: mean(blocks.slice(1).map((block, i) => toneDistance(block, blocks[i]))),
      busy: average(last30, "busy"),
      busier: average(last10, "busy") - usual("busy"),
      gaps: average(last30, "range"),
      swings: deviation(last30.map((s) => s.level)),
      bassier: average(last10, "bass") - usual("bass"),
      louder: average(last30, "level") - usual("level"),
      cadence: Math.log((chance + 1e-4) / (1 - chance + 1e-4)),
    };
    return FEATURES.map(({ key }) => values[key]);
  }
}
