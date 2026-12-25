import { Analyzer, FEATURES, FRAME_SIZE, WINDOW_SECONDS, normalize } from "./features.js";
import { Decision, predict, train } from "./model.js";

const STORAGE_KEY = "ad-detector-examples-v1";
const MAX_EXAMPLES = 500;
const VERDICTS = {
  ad: "It’s an ad",
  show: "It’s the show",
  unsure: "Not sure yet",
};

const $ = (id) => document.getElementById(id);

let examples = loadExamples();
let weights = train(examples);
let session = null; // { context, stream, analyzer, decision, frames, x } while listening

function loadExamples() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY)) ?? [];
    return saved.filter((e) => e.x.length === FEATURES.length);
  } catch {
    return [];
  }
}

function setExamples(next) {
  examples = next;
  weights = train(examples);
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(examples));
  } catch {
    // Storage may be blocked; the examples still work until the page closes.
  }
  renderExamples();
}

async function start() {
  $("listen").disabled = true;
  let context;
  let stream;
  try {
    if (!navigator.mediaDevices) throw new DOMException("", "SecurityError");
    // The browser's voice-call processing would flatten the very differences we measure.
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    });
    context = new AudioContext();
    await context.audioWorklet.addModule(new URL("capture-worklet.js", import.meta.url));
    const capture = new AudioWorkletNode(context, "capture", {
      channelCount: 1,
      channelCountMode: "explicit",
      processorOptions: { frameSize: FRAME_SIZE },
    });
    context.createMediaStreamSource(stream).connect(capture);
    capture.connect(context.destination); // outputs silence; keeps the node running
    await context.resume();

    session = {
      context,
      stream,
      analyzer: new Analyzer(context.sampleRate),
      decision: new Decision(),
      frames: 0,
      x: null,
    };
    capture.port.onmessage = ({ data }) => onFrame(data);
    stream.getAudioTracks()[0].onended = () => stop("The microphone was disconnected.");
    $("listen").textContent = "Stop listening";
    show("unsure", "Listening…", "");
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    context?.close();
    show("off", "Can’t listen", explain(error));
  } finally {
    $("listen").disabled = false;
  }
}

function explain(error) {
  switch (error.name) {
    case "NotAllowedError":
      return "Microphone access is blocked. Allow it in your browser’s site settings, then try again.";
    case "NotFoundError":
      return "No microphone found. Connect one, then try again.";
    case "SecurityError":
      return "Browsers only allow the microphone on https:// or localhost pages.";
    default:
      return `The microphone couldn’t be started: ${error.message}`;
  }
}

function stop(reason = "Put this device near your TV, then start listening.") {
  if (!session) return;
  session.stream.getTracks().forEach((track) => track.stop());
  session.context.close();
  session = null;
  $("listen").textContent = "Start listening";
  show("off", "Not listening", reason);
  renderCues(null);
}

function onFrame(samples) {
  if (!session) return; // a last frame can arrive after stopping
  const { analyzer, decision } = session;
  analyzer.addFrame(samples);

  session.frames++;
  if (session.frames % Math.round(analyzer.framesPerSecond) !== 0) return;

  if (analyzer.progress < 1) {
    const left = Math.ceil(WINDOW_SECONDS * (1 - analyzer.progress));
    show("unsure", "Listening…", `First answer in about ${left} s.`);
    return;
  }

  const raw = analyzer.summary();
  session.x = raw && normalize(raw);
  renderCues(session.x);
  if (!session.x) {
    decision.update(null);
    show("unsure", "Too quiet", "Turn the TV up or move this device closer.");
    return;
  }
  const state = decision.update(predict(weights, session.x));
  const percent = Math.round(decision.probability * 100);
  show(state, VERDICTS[state], `Ad score: ${percent} out of 100`, decision.probability);
}

function mark(ad) {
  if (!session?.x) return;
  setExamples([...examples, { x: session.x, ad }].slice(-MAX_EXAMPLES));
}

function show(state, verdict, detail, probability = 0) {
  document.body.dataset.state = state;
  // Only touch the live region on change, so screen readers aren't told every second.
  if ($("verdict").textContent !== verdict) $("verdict").textContent = verdict;
  $("detail").textContent = detail;
  $("meter-fill").style.transform = `scaleX(${probability})`;
}

function renderCues(x) {
  $("mark-ad").disabled = $("mark-show").disabled = !x;
  $("cues").replaceChildren(
    ...FEATURES.map(({ label }, i) => {
      const push = x ? weights[i + 1] * x[i] : 0;
      const lean = push > 0.25 ? "ad" : push < -0.25 ? "show" : "none";
      const item = document.createElement("li");
      const value = document.createElement("span");
      item.dataset.lean = lean;
      value.textContent = !x ? "–" : { ad: "suggests an ad", show: "suggests the show", none: "neutral" }[lean];
      item.append(label, value);
      return item;
    }),
  );
}

function renderExamples() {
  const ads = examples.filter((e) => e.ad).length;
  const shows = examples.length - ads;
  $("examples").textContent = examples.length
    ? `Examples saved: ${ads} ad, ${shows} show.`
    : "No examples yet, so it’s using general rules of thumb.";
  $("forget").hidden = !examples.length;
}

$("listen").addEventListener("click", () => (session ? stop() : start()));
$("mark-ad").addEventListener("click", () => mark(true));
$("mark-show").addEventListener("click", () => mark(false));
$("forget").addEventListener("click", () => {
  if (confirm("Forget all examples and go back to the starting rules?")) setExamples([]);
});

renderExamples();
renderCues(null);
