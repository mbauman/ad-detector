// Runs on the audio thread: collects samples into frames and posts them to the page.
// A worklet keeps running in background tabs, where timers would be throttled.
class Capture extends AudioWorkletProcessor {
  constructor({ processorOptions }) {
    super();
    this.frame = new Float32Array(processorOptions.frameSize);
    this.filled = 0;
  }

  process([input]) {
    const samples = input[0];
    if (!samples) return true;
    // Frame size is a multiple of the 128-sample render quantum, so this never overruns.
    this.frame.set(samples, this.filled);
    this.filled += samples.length;
    if (this.filled === this.frame.length) {
      this.port.postMessage(this.frame);
      this.filled = 0;
    }
    return true;
  }
}

registerProcessor("capture", Capture);
