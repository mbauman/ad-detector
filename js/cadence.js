// Listens for the rhythm of an ad break: spots last 15 or 30 seconds almost to the frame,
// with a brief dip in sound at each cut. Ordinary pauses don't line up that way.
//
// It weighs "in a show" against "in an ad spot that began N steps ago". An ad spot should end
// with a dip at one of the usual lengths; a show has dips at its own background rate.

const STEP_FRAMES = 4;
const LONGEST_SPOT = 62; // seconds
const SPOT_LENGTHS = { 10: 0.06, 15: 0.38, 20: 0.05, 30: 0.38, 45: 0.02, 60: 0.04 };
const ANY_LENGTH = 0.07; // chance that a spot has some other length
const LENGTH_TOLERANCE = 2.5; // steps
const BREAK_RATE = 1 / 600; // breaks per second of show
const LAST_SPOT = 0.2; // chance that the show returns after a spot
const MISSED_CUT = 0.2; // chance that a cut has no audible dip
const MIN_DIP = 8; // dB
const DIP_BIN = 3; // dB
const DIP_BINS = 12;
const BEFORE = 60; // frames of context on each side of a dip
const AFTER = 20;
const NEIGHBOURS = 10;

function quantile(xs, q) {
  const sorted = Float64Array.from(xs).sort();
  return sorted[Math.round(q * (sorted.length - 1))];
}

export class Cadence {
  constructor(framesPerSecond) {
    const stepSeconds = STEP_FRAMES / framesPerSecond;
    const ages = Math.ceil(LONGEST_SPOT / stepSeconds);

    // Chance that a spot ends at each age, given that it has lasted that long.
    const lengths = new Float64Array(ages).fill(ANY_LENGTH / ages);
    for (const [seconds, share] of Object.entries(SPOT_LENGTHS)) {
      const center = seconds / stepSeconds;
      const near = lengths.map((_, age) => Math.max(0, 1 - Math.abs(age - center) / LENGTH_TOLERANCE));
      const total = near.reduce((a, b) => a + b);
      near.forEach((x, age) => (lengths[age] += (share * x) / total));
    }
    let left = lengths.reduce((a, b) => a + b);
    this.endChance = lengths.map((x) => {
      const chance = Math.min(1, x / left);
      left -= x;
      return chance;
    });
    this.endChance[ages - 1] = 1;

    this.breakChance = BREAK_RATE * stepSeconds;
    this.show = 0.85;
    this.spots = new Float64Array(ages).fill(0.15 / ages); // by age in steps

    // How often this programme produces dips of each depth, starting from a rough guess.
    this.dipCounts = Array.from({ length: DIP_BINS }, (_, bin) => Math.exp(-bin / 2));
    this.steps = 15 / stepSeconds;

    this.levels = [];
    this.pending = 0;
  }

  get probability() {
    return 1 - this.show;
  }

  addFrame(level) {
    this.levels.push(level);
    if (this.levels.length > BEFORE + STEP_FRAMES + AFTER) this.levels.shift();
    if (++this.pending < STEP_FRAMES) return;
    this.pending = 0;
    if (this.levels.length === BEFORE + STEP_FRAMES + AFTER) this.#step(this.#deepestDip());
  }

  // Depth in dB of the deepest dip in the step that now has enough context after it.
  #deepestDip() {
    const { levels } = this;
    let deepest = 0;
    for (let i = BEFORE; i < BEFORE + STEP_FRAMES; i++) {
      const level = levels[i];
      const isLowest = levels
        .slice(i - NEIGHBOURS, i + NEIGHBOURS + 1)
        .every((x, j) => (j < NEIGHBOURS ? x > level : x >= level));
      if (!isLowest) continue;
      const before = quantile(levels.slice(i - BEFORE, i - 3), 0.6);
      const after = quantile(levels.slice(i + 4, i + AFTER), 0.6);
      deepest = Math.max(deepest, Math.min(before, after) - level);
    }
    return deepest;
  }

  #step(dip) {
    // How much likelier this moment is at a cut between spots than at any other time.
    let evidence;
    if (dip > MIN_DIP) {
      const bin = Math.min(DIP_BINS - 1, Math.floor((dip - MIN_DIP) / DIP_BIN));
      let count = 0;
      let total = 0;
      this.dipCounts.forEach((n, other) => {
        const near = Math.exp(-0.5 * (other - bin) ** 2);
        count += near * n;
        total += near;
      });
      const background = Math.max(count / total / this.steps, 1e-5);
      evidence = (1 - MISSED_CUT) / DIP_BINS / background;
      this.dipCounts[bin]++;
    } else {
      const dipRate = this.dipCounts.reduce((a, b) => a + b) / this.steps;
      evidence = MISSED_CUT / (1 - dipRate);
    }
    this.steps++;

    const next = new Float64Array(this.spots.length);
    let ending = 0;
    this.spots.forEach((p, age) => {
      const ends = p * this.endChance[age];
      ending += ends;
      if (age + 1 < next.length) next[age + 1] = p - ends;
    });
    next[0] = evidence * (this.show * this.breakChance + ending * (1 - LAST_SPOT));
    const show = this.show * (1 - this.breakChance) + evidence * ending * LAST_SPOT;
    const total = next.reduce((a, b) => a + b, show);
    this.show = show / total;
    this.spots = next.map((p) => p / total);
  }
}
