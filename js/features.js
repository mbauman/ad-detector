// Turns raw audio into a handful of numbers describing the last WINDOW_SECONDS.
// No browser APIs here, so it can be tested on its own.

export const FRAME_SIZE = 2048;
export const WINDOW_SECONDS = 10;
const BASELINE_SECONDS = 300;
const QUIET_DB = -70;
const BANDS = 24;

// center/scale map a raw value to roughly -1..1. weight is the starting guess at how
// strongly the cue suggests an ad; model.js adjusts the weights from labelled examples.
export const FEATURES = [
  { key: "level", label: "Louder than usual", center: 0, scale: 3, weight: 0.9 },
  { key: "spread", label: "Changes in volume", center: 14, scale: 5, weight: -1.0 },
  { key: "pauses", label: "Pauses", center: 0.15, scale: 0.1, weight: -0.8 },
  { key: "beat", label: "Steady beat", center: 0.25, scale: 0.15, weight: 0.6 },
  { key: "brightness", label: "Bright, crisp sound", center: 0, scale: 0.7, weight: 0.4 },
  { key: "bass", label: "Bass", center: -12, scale: 6, weight: 0.2 },
  { key: "activity", label: "Fast-changing sound", center: 4, scale: 1.5, weight: 0.2 },
];

const db = (power) => 10 * Math.log10(power + 1e-12);
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

function quantile(xs, q) {
  const sorted = Float64Array.from(xs).sort();
  return sorted[Math.round(q * (sorted.length - 1))];
}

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
    this.framesPerSecond = sampleRate / FRAME_SIZE;
    this.windowFrames = Math.round(WINDOW_SECONDS * this.framesPerSecond);
    this.frames = [];
    this.levels = []; // one level per summary() call, i.e. per second

    // Log-spaced bands from 60 Hz to 8 kHz (or as high as the microphone goes).
    this.binHz = sampleRate / FRAME_SIZE;
    const top = Math.min(8000, sampleRate / 2);
    this.bandOfBin = Array.from({ length: FRAME_SIZE / 2 }, (_, bin) => {
      const hz = bin * this.binHz;
      if (hz < 60 || hz >= top) return -1;
      return Math.floor((BANDS * Math.log(hz / 60)) / Math.log(top / 60));
    });
  }

  addFrame(samples) {
    const re = Float64Array.from(samples, (x, i) => x * HANN[i]);
    const im = new Float64Array(FRAME_SIZE);
    fft(re, im);

    const bands = new Float64Array(BANDS);
    let total = 1e-12;
    let bass = 0;
    let weightedHz = 0;
    for (let bin = 1; bin < this.bandOfBin.length; bin++) {
      const band = this.bandOfBin[bin];
      if (band < 0) continue;
      const power = (re[bin] ** 2 + im[bin] ** 2) / FRAME_SIZE ** 2;
      const hz = bin * this.binHz;
      bands[band] += power;
      total += power;
      weightedHz += power * hz;
      if (hz < 200) bass += power;
    }

    const bandDb = Array.from(bands, db);
    const previous = this.frames.at(-1)?.bandDb ?? bandDb;
    const changes = bandDb.map((x, i) => x - previous[i]);
    this.frames.push({
      bandDb,
      level: db(mean(Array.from(samples, (x) => x * x))),
      brightness: Math.log2(Math.max(weightedHz / total, 60) / 1500),
      bass: db(bass / total),
      activity: mean(changes.map(Math.abs)),
      onset: mean(changes.map((x) => Math.max(x, 0))),
    });
    if (this.frames.length > this.windowFrames) this.frames.shift();
  }

  // Fraction of the window collected so far.
  get progress() {
    return this.frames.length / this.windowFrames;
  }

  // Call once a second. Returns raw feature values, or null if it is too quiet to judge.
  // Assumes at least one full window has been collected.
  summary() {
    const levels = this.frames.map((f) => f.level);
    const loud = quantile(levels, 0.9);
    if (loud < QUIET_DB) return null;

    const level = db(mean(levels.map((x) => 10 ** (x / 10))));
    this.levels.push(level);
    if (this.levels.length > BASELINE_SECONDS) this.levels.shift();

    // Spectral shape only means something while there is sound.
    const audible = this.frames.filter((f) => f.level > loud - 20);
    return {
      level: level - quantile(this.levels, 0.5),
      spread: loud - quantile(levels, 0.1),
      pauses: levels.filter((x) => x < loud - 15).length / levels.length,
      beat: this.#beat(),
      brightness: mean(audible.map((f) => f.brightness)),
      bass: mean(audible.map((f) => f.bass)),
      activity: mean(audible.map((f) => f.activity)),
    };
  }

  // Strength (0..1) of the best repeating pattern of onsets between 60 and 200 bpm.
  #beat() {
    const average = mean(this.frames.map((f) => f.onset));
    const onsets = this.frames.map((f) => f.onset - average);
    const energy = onsets.reduce((sum, x) => sum + x * x, 0);
    if (energy < 1e-9) return 0;
    let best = 0;
    const longest = Math.ceil(this.framesPerSecond);
    for (let lag = Math.floor(0.3 * this.framesPerSecond); lag <= longest; lag++) {
      let sum = 0;
      for (let i = lag; i < onsets.length; i++) sum += onsets[i] * onsets[i - lag];
      best = Math.max(best, sum / energy);
    }
    return best;
  }
}

// Raw feature values -> clamped, comparable numbers for the model.
export function normalize(raw) {
  return FEATURES.map(({ key, center, scale }) =>
    Math.max(-3, Math.min(3, (raw[key] - center) / scale)),
  );
}
