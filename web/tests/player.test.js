// The player against an audio clock that the test moves by hand.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

// player.js is a classic script: its top level declares the function and touches neither window nor document,
// so an empty global object is all it gets here.
const realm = vm.createContext({});
vm.runInContext(fs.readFileSync(path.join(__dirname, "..", "player.js"), "utf8"), realm, { filename: "player.js" });
const livePlayer = realm.livePlayer;

const RATE = 24000;

class Clock {
  constructor({ time = 0, state = "running", resume = "resolve" } = {}) {
    this.currentTime = time;
    this.state = state;
    this.destination = { name: "destination" };
    this.sources = [];
    this.resumeCalls = 0;
    this.resumeAnswer = resume;
  }

  resume() {
    this.resumeCalls += 1;
    if (this.resumeAnswer === "reject") return Promise.reject(new Error("not allowed"));
    if (this.resumeAnswer === "never") return new Promise(() => {});
    if (this.resumeAnswer === "nothing") return undefined;
    this.state = "running";
    return Promise.resolve();
  }

  createBuffer(channels, length, sampleRate) {
    const data = new Float32Array(length);
    return { channels, length, sampleRate, getChannelData: (channel) => (assert.equal(channel, 0), data) };
  }

  createBufferSource() {
    const source = {
      buffer: null, onended: null, connectedTo: null, startedAt: null, stopped: false, ended: false,
      connect(node) { this.connectedTo = node; },
      start(when) { this.startedAt = when; },
      stop() { this.stopped = true; },
    };
    this.sources.push(source);
    return source;
  }

  // Moves the clock; a source whose buffer has run out ends, as long as the clock is running.
  advance(seconds) {
    this.currentTime += seconds;
    if (this.state !== "running") return;
    for (const source of this.sources) {
      if (source.ended || source.stopped || source.startedAt === null) continue;
      if (source.startedAt + source.buffer.length / source.buffer.sampleRate <= this.currentTime + 1e-9) {
        source.ended = true;
        if (source.onended) source.onended();
      }
    }
  }
}

function chunk(seconds, value = 0.25) {
  return new Float32Array(Math.round(seconds * RATE)).map((_, i) => value * Math.sin(i / 7));
}
const near = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-9, `${actual} is not ${expected}`);
const starts = (clock) => clock.sources.map((source) => source.startedAt);
const settle = () => new Promise((resolve) => setImmediate(resolve));

test("chunks follow each other without a gap", () => {
  const clock = new Clock({ time: 3.25 });
  let changes = 0;
  const player = livePlayer(clock, () => { changes += 1; });
  assert.equal(player.playing, false);
  player.begin();
  assert.equal(player.playing, true);
  assert.equal(changes, 1);

  const first = chunk(1.0), second = chunk(1.5, 0.5), third = chunk(0.5, -0.1);
  player.add(first, RATE);
  clock.advance(0.2);
  player.add(second, RATE);
  clock.advance(0.1);
  player.add(third, RATE);
  [3.30, 4.30, 5.80].forEach((expected, i) => near(starts(clock)[i], expected));

  const before = changes;
  assert.equal(player.end(), true);
  assert.ok(changes > before, "changed is called by end()");
  clock.advance(2.4);                                       // 5.95: the last chunk is still sounding
  assert.equal(player.playing, true);
  const beforeLast = changes;
  clock.advance(0.4);
  assert.equal(player.playing, false);
  assert.ok(changes > beforeLast, "changed is called when the last chunk ends");

  [first, second, third].forEach((samples, i) => {
    const { buffer, connectedTo, stopped } = clock.sources[i];
    assert.equal(buffer.sampleRate, RATE);
    assert.equal(buffer.channels, 1);
    assert.deepEqual(buffer.getChannelData(0), samples);
    assert.equal(connectedTo, clock.destination);
    assert.equal(stopped, false);
  });
});

test("a late chunk starts a moment after it arrives; an empty one creates nothing", () => {
  const clock = new Clock();
  const player = livePlayer(clock);
  player.begin();
  player.add(chunk(1.0), RATE);
  clock.advance(1.5);
  assert.equal(player.playing, true, "more chunks are expected during the gap");
  player.add(chunk(1.0), RATE);
  player.add(new Float32Array(0), RATE);
  assert.equal(clock.sources.length, 2);
  near(starts(clock)[0], 0.05);
  near(starts(clock)[1], 1.55);
});

test("stop silences the request until the next begin", () => {
  const clock = new Clock();
  let changes = 0;
  const player = livePlayer(clock, () => { changes += 1; });
  player.begin();
  player.add(chunk(1.0), RATE);
  player.add(chunk(1.0), RATE);
  clock.advance(0.5);
  const before = changes;
  player.stop();
  assert.equal(changes, before + 1);
  assert.deepEqual(clock.sources.map((source) => source.stopped), [true, true]);
  assert.deepEqual(clock.sources.map((source) => source.onended), [null, null]);
  assert.equal(player.playing, false);
  player.add(chunk(1.0), RATE);
  assert.equal(clock.sources.length, 2, "a chunk after stop is dropped");
  assert.equal(player.end(), true);
  clock.advance(4);
  player.begin();
  player.add(chunk(1.0), RATE);
  near(starts(clock)[2], 4.55);
  assert.equal(player.playing, true);
});

test("stop before the first chunk", () => {
  const clock = new Clock();
  const player = livePlayer(clock);
  player.begin();
  player.stop();
  player.add(chunk(1.0), RATE);
  assert.equal(player.end(), true);
  assert.equal(clock.sources.length, 0);
  assert.equal(player.playing, false);
});

test("a new request cuts what the old one is still playing", () => {
  const clock = new Clock();
  const player = livePlayer(clock);
  player.begin();
  player.add(chunk(2.0), RATE);
  clock.advance(0.5);
  player.begin();
  player.add(chunk(1.0), RATE);
  assert.deepEqual(clock.sources.map((source) => source.stopped), [true, false]);
  near(starts(clock)[0], 0.05);
  near(starts(clock)[1], 0.55);
});

test("a refused context: end() answers false and nothing is left scheduled", async () => {
  const clock = new Clock({ state: "suspended", resume: "reject" });
  const player = livePlayer(clock);
  player.begin();
  await settle();
  player.add(chunk(1.0), RATE);
  player.add(chunk(1.0), RATE);
  assert.equal(player.end(), false);
  assert.equal(clock.resumeCalls, 1);
  assert.deepEqual(clock.sources.map((source) => source.stopped), [true, true]);
  assert.equal(player.playing, false);
});

test("a request without chunks was not heard", () => {
  const clock = new Clock();
  const player = livePlayer(clock);
  player.begin();
  assert.equal(clock.resumeCalls, 0, "a running context is not resumed");
  assert.equal(player.end(), false);
  assert.equal(player.playing, false);
});

test("a context that is slow to resume is not a refusal", async () => {
  const clock = new Clock({ state: "suspended", resume: "never" });
  const player = livePlayer(clock);
  player.begin();
  await settle();
  player.add(chunk(1.0), RATE);
  assert.equal(player.end(), true);
  assert.equal(player.playing, true);
  clock.state = "running";
  clock.advance(1.2);
  assert.equal(clock.sources[0].stopped, false);
  near(starts(clock)[0], 0.05);
  assert.equal(player.playing, false);
});

test("resume() may return nothing, and a source may refuse to stop", () => {
  const clock = new Clock({ state: "suspended", resume: "nothing" });
  const player = livePlayer(clock);
  player.begin();
  player.add(chunk(1.0), RATE);
  clock.sources[0].stop = () => { throw new Error("invalid state"); };
  player.stop();
  assert.equal(player.playing, false);
  assert.equal(player.end(), true);
});
