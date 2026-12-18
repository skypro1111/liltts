// The speaking side of the page: loads the runtime, the model and the stress dictionary, then turns each text it
// is sent into audio, one utterance at a time. After loading nothing here touches the network.
//
// Messages in: {type: "load"}, {type: "speak", id, text, voice, speed, style, strength}. The text may carry speed
// tags, [speed=0.8]...[/speed]: a tag's factor multiplies the speed for the words it encloses.
// Messages out: stage, ready, sentence, done, error.
"use strict";

const RUNTIME_FOLDER = new URL("vendor/ort-1.20.1/", self.location.href).href;
const RUNTIME_BINARY = "ort-wasm-simd-threaded.wasm";
const RUNTIME_BINARY_BYTES = 11246032;                    // that file in release 1.20.1
const CACHE_NAME = "liltts";
const SESSION_OPTIONS = { executionProviders: ["wasm"] };
const PROGRESS_INTERVAL = 100;                            // ms between progress messages of one stage
const SYMBOL_MARGIN = 12;                                 // the Python long-text layer cuts at the same length
const PEAK = 0.99;
const NOTHING_TO_READ = "У цьому тексті немає нічого, що можна прочитати українською.";
const SPEED_RANGE = [0.25, 4];
const STRAY_CLOSING_TAG = "У тексті є [/speed] без [speed=…] перед ним.";
const SPEED_OUT_OF_RANGE = "Темп у тегу [speed=…] має бути від 0.25 до 4.";

// The smallest model there is: one Identity node from "x" to "y", both float32 of shape [1] (IR version 8,
// operator set 17). Creating a session over it makes the runtime download and start its binary before the
// real model takes up memory.
const TINY_MODEL = "CAg6NwoQCgF4EgF5IghJZGVudGl0eRIBZ1oPCgF4EgoKCAgBEgQKAggBYg8KAXkSCgoICAESBAoCCAFCAhAR";

importScripts(RUNTIME_FOLDER + "ort.wasm.min.js", "uk-frontend.js?v=2");

let config = null;
let session = null;

const post = (message, transfer) => self.postMessage(message, transfer || []);

// --- loading -------------------------------------------------------------------------------------------------------

function stage(key, state, details) {
  post(Object.assign({ type: "stage", key, state }, details));
}

// Bytes so far of a stage's download. Rare enough not to flood the page, but the last count always gets through.
const lastProgress = {};
function progress(key, received, total) {
  const now = performance.now(), finished = total > 0 && received >= total;
  if (!finished && key in lastProgress && now - lastProgress[key] < PROGRESS_INTERVAL) return;
  lastProgress[key] = now;
  stage(key, "run", total > 0 ? { received, total } : { received });
}

// The runtime fetches its binary by itself. To show that download, its response body is passed through a
// counter. Status and headers are kept: the runtime compiles while streaming and needs the content type.
function countRuntimeDownload() {
  const plainFetch = self.fetch;
  self.fetch = async function (...request) {
    const response = await plainFetch.apply(self, request);
    try {
      const target = request[0];
      const address = String(target && typeof target === "object" && "url" in target ? target.url : target);
      if (!address.split(/[?#]/)[0].endsWith(RUNTIME_BINARY) || !response.ok || !response.body) return response;
      let received = 0;
      const counter = new TransformStream({
        transform(part, controller) {
          received += part.byteLength;
          progress("engine", received, RUNTIME_BINARY_BYTES);
          controller.enqueue(part);
        },
      });
      const { status, statusText, headers } = response;
      return new Response(response.body.pipeThrough(counter), { status, statusText, headers });
    } catch (error) {
      return response;
    }
  };
}

function threadCount() {
  if (!self.crossOriginIsolated) return 1;                // no shared memory without isolation
  const asked = Number(new URLSearchParams(self.location.search).get("threads"));
  if (asked) return asked;
  return Math.min(4, (self.navigator && self.navigator.hardwareConcurrency) || 1);
}

async function startRuntime() {
  ort.env.wasm.wasmPaths = RUNTIME_FOLDER;
  ort.env.wasm.numThreads = threadCount();
  countRuntimeDownload();
  const tiny = Uint8Array.from(atob(TINY_MODEL), (char) => char.charCodeAt(0));
  await (await ort.InferenceSession.create(tiny, SESSION_OPTIONS)).release();
}

// The whole body as one array, counted while it arrives. It is read into a single buffer of the expected size,
// so that a 60 MB model is never held twice; the buffer grows only if more comes than was promised.
async function readBody(response, expected, report) {
  if (!response.body || !response.body.getReader) {
    const whole = new Uint8Array(await response.arrayBuffer());
    report(whole.length);
    return whole;
  }
  const reader = response.body.getReader();
  let bytes = new Uint8Array(expected || Number(response.headers.get("Content-Length")) || 1 << 20);
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.length > bytes.length) {
      const larger = new Uint8Array(Math.max(bytes.length * 2, received + value.length));
      larger.set(bytes.subarray(0, received));
      bytes = larger;
    }
    bytes.set(value, received);
    received += value.length;
    report(received);
  }
  return received === bytes.length ? bytes : bytes.slice(0, received);
}

// model.onnx or stress.bin.gz: from Cache Storage when it is there, else from the network and into the cache.
// The version in the address makes a new export miss every cache.
async function modelFile(name, key, expected) {
  const address = `model/${name}?v=${config.version}`;
  const report = (received) => progress(key, received, expected);
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
    const kept = await cache.match(address);
    if (kept) {
      const bytes = new Uint8Array(await kept.arrayBuffer());
      report(bytes.length);
      return bytes;
    }
  } catch (error) {
    cache = null;                                         // no cache storage here (insecure context, private mode)
  }
  const response = await fetch(address);
  if (!response.ok) throw new Error(`${address}: ${response.status}`);
  const bytes = await readBody(response, expected, report);
  if (cache) {
    try {
      for (const entry of await cache.keys()) {           // the same file of earlier versions
        if (entry.url.includes(`/${name}?v=`) && !entry.url.endsWith(`?v=${config.version}`)) await cache.delete(entry);
      }
      Promise.resolve(cache.put(address, new Response(bytes))).catch(() => {});     // not waited for
    } catch (error) { /* the cache is a convenience */ }
  }
  return bytes;
}

async function unpack(gzipped) {
  return new Uint8Array(await new Response(new Response(gzipped).body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
}

// The largest allocations come one after another so that their peaks do not add up, and the runtime starts
// before the model is in memory: the other order ran out of memory on phones.
async function load() {
  const started = performance.now();
  const answer = await fetch("model/config.json", { cache: "no-store" });
  if (!answer.ok) throw new Error(`немає model/config.json (${answer.status}): спершу зробіть вебекспорт моделі`);
  config = await answer.json();
  const sizes = config.files || {};

  stage("engine", "run", { total: RUNTIME_BINARY_BYTES });
  await startRuntime();
  stage("engine", "done");

  stage("model", "run", sizes["model.onnx"] ? { total: sizes["model.onnx"] } : {});
  let graph = await modelFile("model.onnx", "model", sizes["model.onnx"]);
  stage("model", "done");

  stage("start", "run", { phase: "start" });
  const created = await ort.InferenceSession.create(graph, SESSION_OPTIONS);
  graph = null;
  stage("start", "done");

  stage("dictionary", "run", sizes["stress.bin.gz"] ? { total: sizes["stress.bin.gz"] } : {});
  const gzipped = await modelFile("stress.bin.gz", "dictionary", sizes["stress.bin.gz"]);
  stage("dictionary", "run", { phase: "start" });
  UkFrontend.install(await unpack(gzipped));
  const symbols = config.symbols || [];
  if (symbols.length !== UkFrontend.SYMBOLS.length || UkFrontend.SYMBOLS.some((symbol, id) => symbol !== symbols[id])) {
    throw new Error("фонемізатор сторінки не відповідає моделі (інший набір символів)");
  }
  UkFrontend.phonemize("О 7 ранку вже світає.");           // a front end that cannot work should fail the load, not a request
  stage("dictionary", "done");

  session = created;
  post({
    type: "ready", styles: config.styles || [], voices: config.voices, sampleRate: config.sample_rate,
    parameters: config.parameters, files: config.files, step: config.step,
    styleMix: (config.inputs || []).includes("style_weights"),
    loadTime: performance.now() - started, threads: ort.env.wasm.numThreads,
  });
}

// --- from text to utterances ---------------------------------------------------------------------------------------
// The same rules as the Python long-text layer, with JavaScript's character classes: \s here, and "letter" and
// "number" by Unicode category.

const CAPITAL = "A-ZА-ЯІЇЄҐ";
const HAS_LETTER_OR_NUMBER = /[\p{L}\p{N}]/u;
// A space after a closing mark (and maybe one closing quote or bracket), before a capital letter or a digit
// (and maybe one opening quote or bracket).
const SENTENCE_BREAK = new RegExp(`(?:(?<=[.!?…])|(?<=[.!?…]["')\\]])) (?=["'(\\[]?[${CAPITAL}0-9])`, "u");
// A full stop after an abbreviation or an initial does not end a sentence.
const ABBREVIATIONS = ["проф", "акад", "доц", "вул", "просп", "ім", "напр", "див", "св", "мр", "dr", "mr", "mrs", "prof",
                       "e\\.g", "a\\.m", "p\\.m"];
const OPEN_END = new RegExp(`(?<![\\p{L}\\p{N}_'])(?:${ABBREVIATIONS.join("|")}|[${CAPITAL}])\\.$`, "iu");
const LAUGH = /^х[ае]?(?:-х[ае]?)*$/iu;
const NOT_LETTERS_AT_THE_ENDS = /^\P{L}+|\P{L}+$/gu;

// A text that just stops gets a full stop, so that its last sentence ends with a falling voice.
function withFinalMark(text) {
  const core = text.replace(/\s+$/, "");
  if (!core) return text;
  const tail = core.split(/\s+/).pop();
  const closed = HAS_LETTER_OR_NUMBER.test(tail)
    ? /[.!?…,;:]$/.test(tail.replace(/["'”’)\]»]+$/, ""))
    : /[.!?…]/.test(tail) || tail === "," || tail === ";" || tail === ":";
  return closed ? text : core + ".";
}

function isLaughter(sentence) {
  const words = sentence.split(" ").map((word) => word.replace(NOT_LETTERS_AT_THE_ENDS, "")).filter(Boolean);
  return words.length > 0 && words.every((word) => LAUGH.test(word));
}

function splitSentences(text) {
  text = text.replace(/\s+/g, " ").replace(/^ | $/g, "");
  let sentences = [], pending = "";
  for (const piece of text.split(SENTENCE_BREAK)) {
    pending = pending ? pending + " " + piece : piece;
    if (!OPEN_END.test(pending)) {
      sentences.push(pending);
      pending = "";
    }
  }
  if (pending) sentences.push(pending);
  sentences = sentences.filter((sentence) => HAS_LETTER_OR_NUMBER.test(sentence));

  // Written laughter is never spoken alone: it leans on the sentence before it and pulls the next one in; at
  // the very start it leans on the first real sentence.
  const results = [];
  let prefix = "", joinNext = false;
  for (const sentence of sentences) {
    if (isLaughter(sentence)) {
      if (results.length) {
        results[results.length - 1] += " " + sentence;
        joinNext = true;
      } else {
        prefix = prefix ? prefix + " " + sentence : sentence;
      }
    } else if (joinNext) {
      results[results.length - 1] += " " + sentence;
      joinNext = false;
    } else {
      results.push(prefix ? prefix + " " + sentence : sentence);
      prefix = "";
    }
  }
  return results.length || !prefix ? results : [prefix];
}

// --- speed tags ----------------------------------------------------------------------------------------------------
// As in the Python layer: a change of speed is [number of non-space characters before it, factor from there on].

class PlainError extends Error {}                         // a message for the visitor, shown as it is

const squeezed = (text) => text.replace(/\s+/g, "");

function readSpeedTags(text) {
  const tag = /\[(?:speed=([0-9]*\.?[0-9]+)|(\/speed))\]/giu, changes = [], stack = [1];
  let plain = "", seen = 0, last = 0, found;
  while ((found = tag.exec(text)) !== null) {
    const between = text.slice(last, found.index);
    plain += between;
    seen += squeezed(between).length;
    last = found.index + found[0].length;
    if (found[2]) {
      if (stack.length === 1) throw new PlainError(STRAY_CLOSING_TAG);
      stack.pop();
    } else {
      const factor = Number(found[1]);
      if (!(factor >= SPEED_RANGE[0] && factor <= SPEED_RANGE[1])) throw new PlainError(SPEED_OUT_OF_RANGE);
      stack.push(factor);
    }
    changes.push([seen, stack[stack.length - 1]]);
  }
  return { text: plain + text.slice(last), changes };
}

// The piece with a mark at every change inside it, the factor at its start and the factors after the marks.
function withMarks(piece, first, changes) {
  const stop = first + squeezed(piece).length, inside = changes.filter(([at]) => first < at && at < stop);
  let factor = 1, marked = "", count = 0, next = 0;
  for (const [at, value] of changes) if (at <= first) factor = value;
  for (const char of piece) {
    if (!/\s/.test(char)) {
      while (next < inside.length && inside[next][0] - first === count) {
        marked += UkFrontend.MARK;
        next += 1;
      }
      count += 1;
    }
    marked += char;
  }
  return { marked, factor, later: inside.map(([, value]) => value) };
}

// The utterances of a piece of text, each at most `cap` symbols long. A piece that is too long is cut after
// commas and the like, or else in half between words; one word that is too long by itself is left out.
// `first` is the number of non-space characters of the whole text in front of the piece; every utterance comes
// back with `factors`, the speed factor of each of its symbols, when it has more than one, else with `factor`.
function utterances(piece, cap, first = 0, changes = []) {
  const { marked, factor, later } = changes.length ? withMarks(piece, first, changes) : { marked: piece, factor: 1, later: [] };
  let phonemes;
  try {
    phonemes = UkFrontend.phonemize(marked);
  } catch (error) {
    if (error instanceof UkFrontend.NothingToPronounce) return [];
    throw error;
  }
  if (phonemes.ids.length <= cap) {
    phonemes.factor = factor;
    if (later.length) {
      const steps = [0, ...phonemes.marks, phonemes.ids.length];
      phonemes.factors = [];
      [factor, ...later].forEach((value, index) => {
        for (let at = steps[index]; at < steps[index + 1]; at++) phonemes.factors.push(value);
      });
    }
    return [phonemes];
  }
  let parts = piece.split(/(?<=[,;:—])\s+/);
  if (parts.length < 2) {
    const words = piece.split(" ").filter(Boolean);
    if (words.length < 2) return [];
    const half = Math.ceil(words.length / 2);
    parts = [words.slice(0, half).join(" "), words.slice(half).join(" ")];
  }
  let at = first;
  return parts.flatMap((part) => {
    const made = utterances(part, cap, at, changes);
    at += squeezed(part).length;
    return made;
  });
}

// --- speaking ------------------------------------------------------------------------------------------------------

function feeds(phonemes, request) {
  const row = (values) => new ort.Tensor("int64", BigInt64Array.from(values, (value) => BigInt(value)), [1, values.length]);
  const whole = (value) => new ort.Tensor("int64", BigInt64Array.of(BigInt(value)), [1]);
  const real = (value) => new ort.Tensor("float32", Float32Array.of(value), [1]);
  const paced = (factor) => Math.min(Math.max(request.speed * factor, SPEED_RANGE[0]), SPEED_RANGE[1]);
  const speed = phonemes.factors                          // one speed for the utterance, or one for every symbol
    ? new ort.Tensor("float32", Float32Array.from(phonemes.factors, paced), [phonemes.factors.length])
    : real(phonemes.factor === undefined || phonemes.factor === 1 ? request.speed : paced(phonemes.factor));
  const feed = {
    tokens: row(phonemes.ids), stress: row(phonemes.stress), voice: whole(request.voice), speed,
    pitch_shift: real(0), pitch_range: real(1),
  };
  if (config.inputs.includes("style")) {                  // a model without styles has neither input
    feed.style = whole(request.style || 0);
    feed.style_strength = real(request.strength === undefined ? 1 : request.strength);
  }
  if (config.inputs.includes("style_weights")) {
    const count = (config.styles || []).length + 1;
    const weights = new Float32Array(count);
    if (Array.isArray(request.styleWeights)) {
      for (let i = 1; i < Math.min(count, request.styleWeights.length); i++) {
        const value = Number(request.styleWeights[i]);
        if (Number.isFinite(value)) weights[i] = value;
      }
    }
    feed.style_weights = new ort.Tensor("float32", weights, [1, count]);
  }
  return feed;
}

// Scales the samples down, in place, when the loudest exceeds the limit; never up. Compared as float32, the
// type of the samples (as the Python layer does), so a peak of exactly 0.99 is left alone.
function limitPeak(samples) {
  let loudest = 0;
  for (let i = 0; i < samples.length; i++) {
    const size = Math.abs(samples[i]);
    if (size > loudest) loudest = size;
  }
  if (loudest > Math.fround(PEAK)) {
    const factor = PEAK / loudest;
    for (let i = 0; i < samples.length; i++) samples[i] *= factor;
  }
  return samples;
}

const phonemeLine = (phonemes) => phonemes.symbols.map((symbol, i) => (phonemes.stress[i] ? "ˈ" + symbol : symbol)).join(" ");

async function speak(request) {
  const arrived = performance.now();
  if (!session) throw new Error("модель ще не завантажено");
  const sampleRate = config.sample_rate, cap = config.model.max_tokens - SYMBOL_MARGIN;
  // Speed tags are read by every export; only a graph that takes a speed for every symbol can follow them.
  const tagged = readSpeedTags(String(request.text === undefined ? "" : request.text));
  const changes = config.speed_per_symbol ? tagged.changes : [];
  const whole = withFinalMark(tagged.text), flat = squeezed(whole);
  const sentences = splitSentences(whole);
  const chunks = [];
  let phonemeTime = 0, modelTime = 0, after = 0;

  // A sentence is cut completely before its first chunk is made; the next one waits until this one is out.
  for (let index = 0; index < sentences.length; index++) {
    let clock = performance.now();
    const core = squeezed(sentences[index]);
    let first = flat.indexOf(core, after);                // sentences without a letter or a digit were dropped
    if (first < 0) first = after;
    after = first + core.length;
    const pieces = utterances(sentences[index], cap, first, changes);
    phonemeTime += performance.now() - clock;
    for (const phonemes of pieces) {
      clock = performance.now();
      const raw = (await session.run(feeds(phonemes, request))).audio.data;
      modelTime += performance.now() - clock;
      chunks.push(raw);
      // Sent ahead so that the page can start playing; limited by itself, the final clip is limited as a whole.
      const audio = limitPeak(Float32Array.from(raw));
      post({ type: "sentence", id: request.id, index, total: sentences.length, phonemes: phonemeLine(phonemes), audio, sampleRate },
           [audio.buffer]);
    }
  }

  if (!chunks.length) {
    post({ type: "error", id: request.id, plain: true, message: NOTHING_TO_READ });
    return;
  }
  const audio = new Float32Array(chunks.reduce((length, chunk) => length + chunk.length, 0));
  let at = 0;
  for (const chunk of chunks) {
    audio.set(chunk, at);
    at += chunk.length;
  }
  limitPeak(audio);
  post({ type: "done", id: request.id, audio, sampleRate, phonemeTime, modelTime, totalTime: performance.now() - arrived },
       [audio.buffer]);
}

// --- messages ------------------------------------------------------------------------------------------------------

async function handle(message) {
  try {
    if (message.type === "load") await load();
    else if (message.type === "speak") await speak(message);
  } catch (error) {
    const report = { type: "error", message: error && typeof error.message === "string" ? error.message : String(error) };
    if (error instanceof PlainError) report.plain = true;
    if (message.id !== undefined) report.id = message.id;
    post(report);
  }
}

// Strictly one after another: a request never overtakes the loading or another request.
let queue = Promise.resolve();
self.onmessage = (event) => {
  queue = queue.then(() => handle(event.data));
};
