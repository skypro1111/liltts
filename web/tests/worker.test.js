// The worker against a stand-in runtime. It is watched only from outside: the scripts it loads, the requests it
// makes, what it asks of the runtime and the messages it posts.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const zlib = require("node:zlib");

const WEB = path.join(__dirname, "..");
const ROOT = path.join(WEB, "..");
const BASE = "https://demo.test/tts/";
const RUNTIME = BASE + "vendor/ort-1.20.1/";
const BINARY_BYTES = 11246032;

// The files of a web export: the dictionary decides the stress ids, so the real one is needed.
const MODEL = [process.env.LILTTS_WEB_MODEL, path.join(WEB, "model"), path.join(ROOT, "local", "web", "model")]
  .find((folder) => folder && fs.existsSync(path.join(folder, "config.json")) && fs.existsSync(path.join(folder, "stress.bin.gz")));
const skip = MODEL ? false : "no web export found (web/model, local/web/model or LILTTS_WEB_MODEL)";

// The stand-in session never reads the graph, so a small file stands for the 60 MB one.
const GRAPH = Uint8Array.from({ length: 300000 }, (_, i) => i % 251);
const GZIPPED = MODEL && fs.readFileSync(path.join(MODEL, "stress.bin.gz"));
const exported = MODEL && JSON.parse(fs.readFileSync(path.join(MODEL, "config.json"), "utf8"));
const CONFIG = MODEL && { ...exported, files: { ...exported.files, "model.onnx": GRAPH.length } };

const frontend = require(path.join(WEB, "uk-frontend.js"));
if (MODEL) frontend.install(new Uint8Array(zlib.gunzipSync(GZIPPED)));
const lineOf = (text) => {
  const found = frontend.phonemize(text);
  return found.symbols.map((symbol, i) => (found.stress[i] ? "ˈ" + symbol : symbol)).join(" ");
};

function inParts(bytes, size) {
  let at = 0;
  return new ReadableStream({
    pull(controller) {
      if (at >= bytes.length) return controller.close();
      controller.enqueue(bytes.subarray(at, at + size));
      at += size;
    },
  });
}

// A Cache Storage that remembers what was asked of it. Entries are kept under absolute addresses, as a browser
// keeps them.
function cacheStorage(entries = {}) {
  const absolute = (address) => new URL(typeof address === "string" ? address : address.url, BASE).href;
  const storage = {
    opened: [], lookups: [], writes: [], deleted: [], pending: [],
    entries: new Map(Object.entries(entries)),
    async open(name) {
      storage.opened.push(name);
      return {
        async match(address) {
          storage.lookups.push(address);
          const bytes = storage.entries.get(absolute(address));
          return bytes && new Response(bytes);
        },
        put(address, response) {
          storage.writes.push(address);
          const stored = response.arrayBuffer().then((buffer) => storage.entries.set(absolute(address), new Uint8Array(buffer)));
          storage.pending.push(stored);
          return stored.then(() => undefined);
        },
        async keys() { return Array.from(storage.entries.keys(), (url) => ({ url })); },
        async delete(entry) {
          storage.deleted.push(absolute(entry));
          return storage.entries.delete(absolute(entry));
        },
      };
    },
  };
  return storage;
}

// Loads worker.js into a fresh global object and returns the handles the tests watch it through.
function startWorker({ query = "?v=2", isolated = true, cores = 8, caches, config = CONFIG, statuses = {}, clock,
                       peaks = [0.25], onCreate } = {}) {
  const seen = { scripts: [], requests: [], messages: [], transfers: [], sessions: [], runs: [], tensors: 0 };

  class Tensor {
    constructor(type, data, dims) { Object.assign(this, { type, data, dims }); seen.tensors += 1; }
  }
  const ort = {
    env: { wasm: {} },
    Tensor,
    InferenceSession: {
      async create(model, options) {
        const record = { bytes: Uint8Array.from(model), options: JSON.parse(JSON.stringify(options)), released: false };
        seen.sessions.push(record);
        if (onCreate) await onCreate(scope, seen.sessions.length);
        return {
          async run(feed) {
            for (const tensor of Object.values(feed)) assert.ok(tensor instanceof Tensor);
            const symbols = feed.tokens.dims[1], peak = peaks[seen.runs.length % peaks.length];
            const audio = Float32Array.from({ length: 64 * symbols }, (_, i) => (i === 5 ? -peak : peak * Math.sin(i / 3) * 0.5));
            seen.runs.push({ feed, raw: Float32Array.from(audio) });
            return { audio: { data: audio, dims: [1, audio.length] }, durations: { data: new BigInt64Array(symbols), dims: [1, symbols] } };
          },
          async release() { record.released = true; },
        };
      },
    },
  };

  const served = {
    "model/config.json": () => new Response(JSON.stringify(config), { headers: { "Content-Type": "application/json" } }),
    "model/model.onnx": () => new Response(inParts(GRAPH, 40000), { headers: { "Content-Length": String(GRAPH.length) } }),
    "model/stress.bin.gz": () => new Response(inParts(GZIPPED, 1 << 20)),
    "vendor/ort-1.20.1/ort-wasm-simd-threaded.wasm": () =>
      new Response(inParts(new Uint8Array(BINARY_BYTES), 1 << 21), { status: 200, headers: { "Content-Type": "application/wasm" } }),
    "vendor/ort-1.20.1/ort-wasm-simd-threaded.mjs": () => new Response("export default 0;", { headers: { "Content-Type": "text/javascript" } }),
  };

  const scope = {
    location: new URL("worker.js" + query, BASE),
    crossOriginIsolated: isolated,
    navigator: cores === null ? {} : { hardwareConcurrency: cores },
    performance: clock || performance,
    console, URL, URLSearchParams, Response, TransformStream, DecompressionStream, TextEncoder, atob,
    importScripts(...addresses) {
      for (const address of addresses) {
        seen.scripts.push(address);
        if (address.endsWith("ort.wasm.min.js")) scope.ort = ort;
        else vm.runInContext(fs.readFileSync(path.join(WEB, address.split("?")[0]), "utf8"), scope, { filename: address });
      }
    },
    async fetch(address, options) {
      const request = { address: String(address), options };
      seen.requests.push(request);
      const name = new URL(request.address, BASE).href.slice(BASE.length).split("?")[0];
      const status = name in statuses ? statuses[name] : name in served ? 200 : 404;
      return (request.response = status === 200 ? served[name]() : new Response("", { status }));
    },
    postMessage(message, transfer) {
      seen.messages.push({ ...message });                 // an object of this realm, as a page would receive it
      seen.transfers.push(transfer);
    },
  };
  scope.self = scope;
  if (caches) scope.caches = caches;
  vm.createContext(scope);
  vm.runInContext(fs.readFileSync(path.join(WEB, "worker.js"), "utf8"), scope, { filename: "worker.js" });

  // Sends a message and waits for the answer that ends its handling.
  async function send(message) {
    const from = seen.messages.length;
    scope.onmessage({ data: message });
    const closing = message.type === "load" ? ["ready", "error"] : ["done", "error"];
    for (let turn = 0; turn < 20000; turn++) {
      const answer = seen.messages.slice(from).find((posted) => closing.includes(posted.type));
      if (answer) return { answer, messages: seen.messages.slice(from), transfers: seen.transfers.slice(from) };
      await new Promise((resolve) => setImmediate(resolve));
    }
    throw new Error("the worker did not answer " + message.type);
  }
  return { seen, scope, ort, send, load: () => send({ type: "load" }) };
}

const brief = (messages) => messages.filter((message) => message.type !== "ready").map((message) =>
  [message.key, message.state, message.phase, message.received === undefined ? undefined : "progress"].filter(Boolean).join(" "));
const numbers = (tensor) => Array.from(tensor.data, Number);

// --- loading -------------------------------------------------------------------------------------------------------

test("loading with an empty cache", { skip }, async () => {
  const caches = cacheStorage();
  const worker = startWorker({ caches });
  const { answer, messages } = await worker.load();
  const { seen } = worker;
  const version = CONFIG.version;

  assert.deepEqual(seen.scripts.slice(0, 1), [RUNTIME + "ort.wasm.min.js"]);
  assert.equal(seen.scripts.length, 2);
  assert.equal(seen.scripts[1].split("?")[0], "uk-frontend.js");

  assert.deepEqual(seen.requests.map((request) => request.address),
                   ["model/config.json", `model/model.onnx?v=${version}`, `model/stress.bin.gz?v=${version}`]);
  assert.equal(seen.requests[0].options.cache, "no-store");
  assert.equal((seen.requests[1].options || {}).cache, undefined);

  assert.deepEqual(caches.opened, ["liltts", "liltts"]);
  assert.deepEqual(caches.lookups, [`model/model.onnx?v=${version}`, `model/stress.bin.gz?v=${version}`]);
  assert.deepEqual(caches.writes, caches.lookups);
  await Promise.all(caches.pending);
  assert.deepEqual(caches.entries.get(`${BASE}model/model.onnx?v=${version}`), GRAPH);
  assert.equal(caches.entries.get(`${BASE}model/stress.bin.gz?v=${version}`).length, GZIPPED.length);

  assert.equal(worker.ort.env.wasm.wasmPaths, RUNTIME);
  assert.equal(worker.ort.env.wasm.numThreads, 4);

  assert.equal(seen.sessions.length, 2);
  for (const created of seen.sessions) assert.deepEqual(created.options, { executionProviders: ["wasm"] });
  assert.ok(seen.sessions[0].bytes.length < 200 && seen.sessions[0].released, "a small model, released at once");
  assert.ok(Buffer.from(seen.sessions[0].bytes).includes("Identity"));
  assert.deepEqual(seen.sessions[1].bytes, GRAPH);
  assert.equal(seen.sessions[1].released, false);

  // The stand-in runtime fetches no binary, so the engine stage shows no byte counts here.
  const expected = ["engine run", "engine done", "model run", "model run progress", "model done", "start run start", "start done",
                    "dictionary run", "dictionary run progress", "dictionary run start", "dictionary done"];
  assert.deepEqual(brief(messages).filter((line, i, all) => !(line.endsWith("progress") && all[i - 1] === line)), expected);
  assert.ok(messages.every((message) => message.type === "stage" || message === answer));
  assert.equal(messages.find((message) => message.key === "engine").total, BINARY_BYTES);
  for (const [key, name] of [["model", "model.onnx"], ["dictionary", "stress.bin.gz"]]) {
    const ofKey = messages.filter((message) => message.key === key);
    assert.equal(ofKey[0].total, CONFIG.files[name]);
    const counts = ofKey.filter((message) => message.received !== undefined);
    assert.ok(counts.every((message, i) => message.total === CONFIG.files[name] && (i === 0 || message.received > counts[i - 1].received)));
    assert.equal(counts.at(-1).received, CONFIG.files[name]);
  }

  assert.equal(messages.at(-1), answer);
  assert.deepEqual(Object.keys(answer).sort(),
                   ["files", "loadTime", "parameters", "sampleRate", "step", "styles", "threads", "type", "voices"]);
  assert.deepEqual({ ...answer, loadTime: 0 },
                   { type: "ready", styles: CONFIG.styles, voices: CONFIG.voices, sampleRate: CONFIG.sample_rate, parameters: CONFIG.parameters,
                     files: CONFIG.files, step: CONFIG.step, loadTime: 0, threads: 4 });
  assert.ok(answer.loadTime > 0);
});

test("loading again takes the files from the cache", { skip }, async () => {
  const caches = cacheStorage();
  await startWorker({ caches }).load();
  await Promise.all(caches.pending);
  caches.writes.length = 0;

  const worker = startWorker({ caches });
  const { answer, messages } = await worker.load();
  assert.equal(answer.type, "ready");
  assert.deepEqual(worker.seen.requests.map((request) => request.address), ["model/config.json"]);
  assert.deepEqual(caches.writes, []);
  assert.deepEqual(worker.seen.sessions[1].bytes, GRAPH);
  // one message reports all the bytes of a file at once
  const counts = messages.filter((message) => message.key === "model" && message.received !== undefined);
  assert.deepEqual(counts.map((message) => message.received), [GRAPH.length]);
});

test("a new version replaces the old files in the cache and leaves other files alone", { skip }, async () => {
  const old = new Uint8Array(8);
  const caches = cacheStorage({
    [BASE + "model/model.onnx?v=1-old"]: old, [BASE + "model/stress.bin.gz?v=1-old"]: old, [BASE + "model/extra.bin?v=1-old"]: old,
  });
  const worker = startWorker({ caches });
  assert.equal((await worker.load()).answer.type, "ready");
  await Promise.all(caches.pending);
  assert.deepEqual(caches.deleted, [BASE + "model/model.onnx?v=1-old", BASE + "model/stress.bin.gz?v=1-old"]);
  assert.deepEqual(Array.from(caches.entries.keys()).sort(),
                   ["extra.bin?v=1-old", `model.onnx?v=${CONFIG.version}`, `stress.bin.gz?v=${CONFIG.version}`].map((name) => BASE + "model/" + name));
});

test("loading without cache storage", { skip }, async () => {
  for (const caches of [undefined, { open: async () => { throw new Error("denied"); } }]) {
    const worker = startWorker({ caches });
    const { answer } = await worker.load();
    assert.equal(answer.type, "ready");
    assert.deepEqual(worker.seen.requests.map((request) => request.address),
                     ["model/config.json", `model/model.onnx?v=${CONFIG.version}`, `model/stress.bin.gz?v=${CONFIG.version}`]);
    assert.deepEqual(worker.seen.sessions[1].bytes, GRAPH);
  }
});

test("failures while loading", { skip }, async () => {
  let worker = startWorker({ statuses: { "model/config.json": 404 } });
  let { messages } = await worker.load();
  assert.deepEqual(messages, [{ type: "error", message: "немає model/config.json (404): спершу зробіть вебекспорт моделі" }]);

  worker = startWorker({ statuses: { "model/model.onnx": 503 } });
  ({ messages } = await worker.load());
  assert.deepEqual(messages.at(-1), { type: "error", message: `model/model.onnx?v=${CONFIG.version}: 503` });
  assert.deepEqual(brief(messages.slice(0, -1)), ["engine run", "engine done", "model run"]);
  // nothing more comes, and a request is answered with an error that carries its id
  const { messages: later } = await worker.send({ type: "speak", id: 1, text: "Привіт.", voice: 0, speed: 1 });
  assert.equal(later.length, 1);
  assert.equal(later[0].type, "error");
  assert.equal(later[0].id, 1);
  assert.equal(later[0].plain, undefined);

  const symbols = CONFIG.symbols.slice();
  [symbols[20], symbols[21]] = [symbols[21], symbols[20]];
  for (const changed of [symbols, CONFIG.symbols.slice(0, -1)]) {
    worker = startWorker({ config: { ...CONFIG, symbols: changed } });
    ({ messages } = await worker.load());
    assert.deepEqual(messages.at(-1), { type: "error", message: "фонемізатор сторінки не відповідає моделі (інший набір символів)" });
    assert.equal(messages.some((message) => message.key === "dictionary" && message.state === "done"), false);
  }

  worker = startWorker({ onCreate: () => { throw new Error("out of memory"); } });
  ({ messages } = await worker.load());
  assert.deepEqual(messages.at(-1), { type: "error", message: "out of memory" });
});

test("the thread rule", { skip }, async () => {
  const rows = [
    [false, "", 8, 1], [true, "", 8, 4], [true, "", 2, 2], [true, "", null, 1],
    [true, "&threads=2", 8, 2], [true, "&threads=7", 2, 7], [true, "&threads=abc", 16, 4], [false, "&threads=3", 8, 1],
  ];
  for (const [isolated, parameter, cores, threads] of rows) {
    const worker = startWorker({ isolated, cores, query: "?v=2" + parameter });
    const { answer } = await worker.load();
    assert.equal(answer.threads, threads, `isolated ${isolated}, "${parameter}", ${cores} cores`);
    assert.equal(worker.ort.env.wasm.numThreads, threads);
  }
});

test("the download of the runtime's binary is counted, at most one message per 100 ms", { skip }, async () => {
  // A clock that moves 30 ms every time it is read.
  const clock = { time: 0, now() { return (this.time += 30); } };
  const got = {};
  const worker = startWorker({
    clock,
    async onCreate(scope, number) {
      if (number !== 1) return;                 // the runtime fetches its files when the first session is made
      got.module = await scope.fetch(RUNTIME + "ort-wasm-simd-threaded.mjs");
      got.binary = await scope.fetch(new URL("ort-wasm-simd-threaded.wasm?import", RUNTIME));
      got.bytes = (await got.binary.arrayBuffer()).byteLength;
    },
  });
  const { answer, messages } = await worker.load();
  assert.equal(answer.type, "ready");
  const [moduleRequest, binaryRequest] = worker.seen.requests.slice(1, 3);
  assert.equal(got.module, moduleRequest.response, "another request is handed back untouched");
  assert.notEqual(got.binary, binaryRequest.response);
  assert.equal(got.binary.status, 200);
  assert.equal(got.binary.headers.get("Content-Type"), "application/wasm");
  assert.equal(got.bytes, BINARY_BYTES);

  const engine = messages.filter((message) => message.key === "engine");
  assert.deepEqual(engine[0], { type: "stage", key: "engine", state: "run", total: BINARY_BYTES });
  assert.deepEqual(engine.at(-1), { type: "stage", key: "engine", state: "done" });
  const counts = engine.slice(1, -1);
  assert.ok(counts.length >= 2 && counts.length < 6, `${counts.length} progress messages for 6 parts`);
  assert.ok(counts.every((message) => message.state === "run" && message.total === BINARY_BYTES));
  assert.equal(counts.at(-1).received, BINARY_BYTES);
  // every stage is throttled by itself: 8 parts of the model, 30 ms apart
  const model = messages.filter((message) => message.key === "model" && message.received !== undefined);
  assert.deepEqual(model.map((message) => message.received), [40000, 200000, 300000]);
});

test("a failed request for the binary is handed back as it is", { skip }, async () => {
  const got = {};
  const worker = startWorker({
    statuses: { "vendor/ort-1.20.1/ort-wasm-simd-threaded.wasm": 500 },
    async onCreate(scope, number) {
      if (number === 1) got.binary = await scope.fetch(RUNTIME + "ort-wasm-simd-threaded.wasm");
    },
  });
  await worker.load();
  assert.equal(got.binary.status, 500);
  assert.equal(got.binary, worker.seen.requests[1].response);
  assert.equal(worker.seen.messages.filter((message) => message.key === "engine").length, 2);
});

// --- speaking ------------------------------------------------------------------------------------------------------

// One loaded worker serves the tests below; `speak` gives what a request made it do.
let shared;
function sharedWorker() {
  shared = shared || (async () => {
    const worker = startWorker();
    await worker.load();
    return worker;
  })();
  return shared;
}
async function speak(text, controls = { voice: 0, speed: 1 }, worker) {
  worker = worker || await sharedWorker();
  const id = (worker.lastId = (worker.lastId || 0) + 1), firstRun = worker.seen.runs.length;
  const request = text === undefined ? { type: "speak", id, ...controls } : { type: "speak", id, text, ...controls };
  const { answer, messages, transfers } = await worker.send(request);
  const runs = worker.seen.runs.slice(firstRun);
  return { id, answer, messages, transfers, runs, sentences: messages.filter((message) => message.type === "sentence"),
           sizes: runs.map((run) => run.feed.tokens.dims[1]) };
}

test("the feeds of one utterance", { skip }, async () => {
  const { runs, sentences, answer, id } = await speak("Добрий день.", { voice: 1, speed: 1.1, style: 3, strength: 0.75 });
  assert.equal(runs.length, 1);
  const { feed } = runs[0];
  assert.deepEqual(Object.keys(feed), ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range", "style", "style_strength"]);
  const shapes = Object.fromEntries(Object.entries(feed).map(([name, tensor]) => [name, [tensor.type, Array.from(tensor.dims), tensor.data.constructor.name]]));
  assert.deepEqual(shapes, {
    tokens: ["int64", [1, 13], "BigInt64Array"], stress: ["int64", [1, 13], "BigInt64Array"], voice: ["int64", [1], "BigInt64Array"],
    speed: ["float32", [1], "Float32Array"], pitch_shift: ["float32", [1], "Float32Array"], pitch_range: ["float32", [1], "Float32Array"],
    style: ["int64", [1], "BigInt64Array"], style_strength: ["float32", [1], "Float32Array"],
  });
  assert.deepEqual(numbers(feed.tokens), [1, 29, 115, 21, 81, 113, 105, 3, 29, 111, 74, 6, 2]);
  assert.deepEqual(numbers(feed.stress), [0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
  assert.deepEqual(numbers(feed.voice), [1]);
  assert.deepEqual(numbers(feed.speed), [Math.fround(1.1)]);
  assert.deepEqual(numbers(feed.pitch_shift), [0]);
  assert.deepEqual(numbers(feed.pitch_range), [1]);
  assert.deepEqual(numbers(feed.style), [3]);
  assert.deepEqual(numbers(feed.style_strength), [0.75]);

  assert.equal(sentences.length, 1);
  assert.equal(sentences[0].phonemes, "<bos> d ˈɔ b r ɪ j <sp> d ˈɛ nʲ . <eos>");
  assert.deepEqual({ ...sentences[0], audio: null },
                   { type: "sentence", id, index: 0, total: 1, phonemes: sentences[0].phonemes, audio: null, sampleRate: CONFIG.sample_rate });
  assert.equal(answer.type, "done");
});

test("style feeds: defaults, and none for a model without styles", { skip }, async () => {
  let { runs } = await speak("Добрий день.", { voice: 0, speed: 1 });
  assert.deepEqual(numbers(runs[0].feed.style), [0]);
  assert.deepEqual(numbers(runs[0].feed.style_strength), [1]);
  ({ runs } = await speak("Добрий день.", { voice: 0, speed: 1, style: 0, strength: 0 }));
  assert.deepEqual(numbers(runs[0].feed.style_strength), [0]);

  const plain = startWorker({ config: { ...CONFIG, styles: [], inputs: CONFIG.inputs.filter((name) => !name.startsWith("style")) } });
  assert.deepEqual((await plain.load()).answer.styles, []);
  ({ runs } = await speak("Добрий день.", { voice: 0, speed: 1, style: 3, strength: 0.75 }, plain));
  assert.deepEqual(Object.keys(runs[0].feed), ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range"]);
});

test("speed tags give every symbol of an utterance its speed", { skip }, async () => {
  const tagged = startWorker({ config: { ...CONFIG, speed_per_symbol: true } });
  await tagged.load();
  const fast = Math.fround(1.2), slow = Math.fround(1.2 * 0.5), plainTokens = [1, 29, 115, 21, 81, 113, 105, 3, 29, 111, 74, 6, 2];
  const speeds = (run) => [Array.from(run.feed.speed.dims), numbers(run.feed.speed)];

  // <bos> d ɔ b r ɪ j | <sp> d ɛ nʲ . | <eos>: a tag holds from the gap before its first word up to the next word,
  // so the mark after its last word is still read at its speed.
  let { runs, sentences } = await speak("Добрий [speed=0.5]день[/speed].", { voice: 0, speed: 1.2 }, tagged);
  assert.deepEqual(numbers(runs[0].feed.tokens), plainTokens);
  assert.deepEqual(speeds(runs[0]), [[13], [...Array(7).fill(fast), ...Array(5).fill(slow), fast]]);
  assert.equal(sentences[0].phonemes, "<bos> d ˈɔ b r ɪ j <sp> d ˈɛ nʲ . <eos>");

  // A tag stays in force across the end of a sentence.
  ({ runs } = await speak("Добрий [speed=0.5]день. Добрий[/speed] день.", { voice: 0, speed: 1.2 }, tagged));
  assert.deepEqual(speeds(runs[0]), [[13], [...Array(7).fill(fast), ...Array(6).fill(slow)]]);
  assert.deepEqual(speeds(runs[1]), [[13], [...Array(7).fill(slow), ...Array(6).fill(fast)]]);

  // One factor for a whole utterance is one value; the product stays inside the limits of the model.
  ({ runs } = await speak("[speed=0.5]Добрий день.[/speed]", { voice: 0, speed: 1.2 }, tagged));
  assert.deepEqual(speeds(runs[0]), [[1], [slow]]);
  ({ runs } = await speak("[speed=4]Добрий день.[/speed]", { voice: 0, speed: 1.4 }, tagged));
  assert.deepEqual(speeds(runs[0]), [[1], [4]]);

  for (const [text, message] of [["Добрий [/speed] день.", /\[\/speed\] без/], ["[speed=9]Добрий день.[/speed]", /від 0\.25 до 4/]]) {
    const { answer, runs: none } = await speak(text, { voice: 0, speed: 1 }, tagged);
    assert.equal(answer.type, "error");
    assert.equal(answer.plain, true);
    assert.match(answer.message, message);
    assert.equal(none.length, 0);
  }

  // A graph that takes one speed only: the tags are read and left out, the text is spoken at the speed of the request.
  const single = startWorker({ config: { ...CONFIG, speed_per_symbol: false } });
  await single.load();
  ({ runs } = await speak("Добрий [speed=0.5]день[/speed].", { voice: 0, speed: 1.2 }, single));
  assert.deepEqual(numbers(runs[0].feed.tokens), plainTokens);
  assert.deepEqual(speeds(runs[0]), [[1], [fast]]);
});

const SLOVO = Array(130).fill("слово").join(" ") + ".";
const LONG = Array(8).fill("Сьогодні зранку ми довго гуляли парком, а потім пішли додому пити чай з варенням;").join(" ") + " і все.";
const A600 = "а".repeat(600);
const CHUNKING = [
  ["привіт", 1, [0], [9]],
  ["Проф. Іваненко прийшов. Він сказав: \"Привіт!\" А потім пішов.", 3, [0, 1, 2], [28, 22, 16]],
  ["Ха-ха-ха! Це смішно. Хе-хе.", 1, [0], [27]],
  ["Це смішно. Ха-ха! Справді?", 1, [0], [26]],
  ["Ха-ха! Хе-хе! Привіт. Як ти?", 2, [0, 1], [21, 9]],
  ["Один. Ха-ха! Два. Три. Хе-хе! Чотири", 2, [0, 1], [17, 19]],
  ["Що?! Ні... Так… Добре", 4, [0, 1, 2, 3], [7, 5, 6, 8]],
  [":) ... !!! Текст", 1, [0], [8]],
  ["Кінець (так.) Далі йде. \"Цитата.\" Ще.", 4, [0, 1, 2, 3], [13, 11, 11, 6]],
  ["перше\n\nдруге речення.\tТретє", 2, [0, 1], [21, 8]],
  ["Привіт. こんにちは、世界。 Як справи?", 1, [0], [20]],
  ["Привіт. 😀 !!! Бувай.", 2, [0, 1], [10, 8]],
  ["Раз. Два.", 2, [0, 1], [6, 6]],
  ["Раз.\u0085Два.", 1, [0], [10]],
  ["Раз.\u001cДва.", 1, [0], [10]],
  ["Привіт. Ха-ха²! Так.", 1, [0], [19]],
  ["Привіт. Ха-ха2! Так.", 1, [0], [23]],
  [SLOVO, 1, [0, 0], [391, 392]],
  [LONG, 1, Array(17).fill(0), [...Array(8).fill([40, 42]).flat(), 8]],
  [`Привіт. ${A600}. Бувай.`, 2, [0, 1], [9, 8]],
];

test("texts are cut into sentences and utterances", { skip }, async () => {
  for (const [text, total, indexes, sizes] of CHUNKING) {
    const label = JSON.stringify(text.slice(0, 40));
    const spoken = await speak(text);
    assert.equal(spoken.answer.type, "done", label);
    assert.deepEqual(spoken.sentences.map((message) => message.index), indexes, label);
    assert.deepEqual(spoken.sentences.map((message) => message.total), indexes.map(() => total), label);
    assert.deepEqual(spoken.sizes, sizes, label);
    assert.equal(spoken.messages.length, indexes.length + 1, label);
    assert.equal(spoken.answer.audio.length, sizes.reduce((sum, size) => sum + 64 * size, 0), label);
  }
});

test("a text with nothing to read gets one plain error", { skip }, async () => {
  for (const text of [A600, "こんにちは", "   ", "", "?!", undefined]) {
    const { messages, runs, id } = await speak(text);
    assert.deepEqual(messages, [{ type: "error", id, plain: true, message: "У цьому тексті немає нічого, що можна прочитати українською." }]);
    assert.equal(runs.length, 0);
  }
});

// How a text that just stops is closed, seen through the phoneme lines: each utterance must read exactly what
// the expected sentence reads.
test("final marks", { skip }, async () => {
  const pairs = [
    ["привіт", "привіт."], ["привіт,", "привіт,"], ["привіт :)", "привіт :)."], ["привіт \"так!\"", "привіт \"так!\""],
    ["привіт »", "привіт »."], ["ок ,", "ок ,"], ["ок ...", "ок ..."], ["ок —", "ок —."], ["слово)", "слово)."],
    ["слово.)  \n", "слово.)"], ["кінець!»", "кінець!»"], ["кінець»", "кінець»."], ["5", "5."], ["так﻿", "так."],
  ];
  for (const [text, closed] of pairs) {
    const { sentences } = await speak(text);
    assert.deepEqual(sentences.map((message) => message.phonemes), [lineOf(closed)], JSON.stringify(text));
  }
});

test("sentences", { skip }, async () => {
  const rows = [
    ["Проф. Іваненко прийшов. Він сказав: \"Привіт!\" А потім пішов.", ["Проф. Іваненко прийшов.", "Він сказав: \"Привіт!\"", "А потім пішов."]],
    ["Ха-ха-ха! Це смішно. Хе-хе.", ["Ха-ха-ха! Це смішно. Хе-хе."]],
    ["Це смішно. Ха-ха! Справді?", ["Це смішно. Ха-ха! Справді?"]],
    ["Ха-ха! Хе-хе! Привіт. Як ти?", ["Ха-ха! Хе-хе! Привіт.", "Як ти?"]],
    ["Ціна 3.5 грн. Наступне речення. маленька літера. Далі", ["Ціна 3.5 грн.", "Наступне речення. маленька літера.", "Далі."]],
    ["А. С. Пушкін народився в 1799 р. У Москві.", ["А. С. Пушкін народився в 1799 р. У Москві."]],
    ["Він сказав «так». Вона ні.", ["Він сказав «так».", "Вона ні."]],
    ["Що?! Ні... Так… Добре", ["Що?!", "Ні...", "Так…", "Добре."]],
    [":) ... !!! Текст", ["Текст."]],
    ["Hello world. This is e.g. a test. Dr. Who came at 5 p.m. Then left.", ["Hello world.", "This is e.g. a test.", "Dr. Who came at 5 p.m. Then left."]],
    ["перше\n\nдруге речення.\tТретє", ["перше друге речення.", "Третє."]],
    ["Кінець (так.) Далі йде. \"Цитата.\" Ще.", ["Кінець (так.)", "Далі йде.", "\"Цитата.\"", "Ще."]],
    ["Ха", ["Ха."]],
    ["х-х. Привіт", ["х-х. Привіт."]],
    ["Знає мр. Іван і ПРОФ. Петро, та вул. Довга. Кінець", ["Знає мр. Іван і ПРОФ. Петро, та вул. Довга.", "Кінець."]],
    ["Сім. Вісім. Так", ["Сім.", "Вісім.", "Так."]],
  ];
  for (const [text, expected] of rows) {
    const { sentences } = await speak(text);
    assert.deepEqual(sentences.map((message) => message.phonemes), expected.map(lineOf), JSON.stringify(text));
    assert.deepEqual(sentences.map((message) => [message.index, message.total]), expected.map((_, i) => [i, expected.length]));
  }
});

test("a piece that is too long is cut after commas, else in half", { skip }, async () => {
  const words = "слово ".repeat(50).trim();                    // 50 words: 301 symbols with the edges
  const check = async (text, expected) => {
    const { sentences } = await speak(text);
    assert.deepEqual(sentences.map((message) => message.phonemes), expected.map(lineOf));
  };
  await check(`${words}, ${words}; ${words}: ${words} — ${words}.`, [`${words},`, `${words};`, `${words}:`, `${words} —`, `${words}.`]);
  await check(`${words} ${words} слово.`, ["слово ".repeat(51).trim(), "слово ".repeat(50).trim() + "."]);
  // a comma without a space after it is no place to cut, so the two halves are made of words
  await check(`${words},${words}.`, [`${words},слово`, "слово ".repeat(49).trim() + "."]);
});

test("every chunk and the whole clip are limited to the peak", { skip }, async () => {
  const worker = startWorker({ peaks: [1.5, 0.5] });
  await worker.load();
  const { answer, sentences, runs, transfers, messages, id } = await speak("Раз. Два. Три.", { voice: 0, speed: 1 }, worker);
  const peak = (samples) => samples.reduce((loudest, sample) => Math.max(loudest, Math.abs(sample)), 0);
  assert.equal(sentences.length, 3);
  assert.equal(peak(sentences[0].audio), Math.fround(0.99));
  assert.deepEqual(Array.from(sentences[0].audio), Array.from(runs[0].raw, (sample) => Math.fround(sample * (0.99 / 1.5))));
  assert.deepEqual(Array.from(sentences[1].audio), Array.from(runs[1].raw));
  assert.equal(peak(sentences[2].audio), Math.fround(0.99));

  const joined = runs.flatMap((run) => Array.from(run.raw));
  assert.equal(answer.audio.length, joined.length);
  assert.deepEqual(Array.from(answer.audio), joined.map((sample) => Math.fround(sample * (0.99 / 1.5))));

  assert.equal(messages.length, 4);
  messages.forEach((message, i) => {
    assert.equal(transfers[i].length, 1);
    assert.equal(transfers[i][0], message.audio.buffer);
    assert.equal(message.audio.constructor.name, "Float32Array");
  });
  assert.deepEqual(Object.keys(answer).sort(), ["audio", "id", "modelTime", "phonemeTime", "sampleRate", "totalTime", "type"]);
  assert.equal(answer.id, id);
  assert.equal(answer.sampleRate, CONFIG.sample_rate);
  for (const name of ["phonemeTime", "modelTime", "totalTime"]) assert.ok(Number.isFinite(answer[name]) && answer[name] >= 0, name);
  assert.ok(answer.totalTime >= answer.modelTime);
});

test("a quiet clip is left as it is", { skip }, async () => {
  const { answer, sentences, runs } = await speak("Раз. Два.");
  assert.deepEqual(Array.from(sentences[0].audio), Array.from(runs[0].raw));
  assert.deepEqual(Array.from(answer.audio), runs.flatMap((run) => Array.from(run.raw)));
});

test("a failure of the runtime is reported with the id of the request", { skip }, async () => {
  const worker = startWorker();
  await worker.load();
  const { messages, id } = await speak("Привіт.", { voice: 0.5, speed: 1 }, worker);     // not an integer: the tensor cannot be made
  assert.equal(messages.length, 1);
  assert.deepEqual({ ...messages[0], message: "" }, { type: "error", id, message: "" });
  assert.ok(messages[0].message.length > 0);
  // the worker goes on with the next request
  assert.equal((await speak("Привіт.", { voice: 0, speed: 1 }, worker)).answer.type, "done");
});
