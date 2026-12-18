// The page's script against a stand-in document and a fake worker. The stand-in is deliberately poor: it offers
// only what a page of this kind may rely on, and throws on anything else, so the script stays inside that set.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const WEB = path.join(__dirname, "..");
const HTML = fs.readFileSync(path.join(WEB, "index.html"), "utf8");

// The page's own script is the last script element, opened by a bare tag; player.js comes before it.
const scripts = Array.from(HTML.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g));
const SCRIPT = scripts.at(-1)[2];

const ELEMENT_MEMBERS = new Set([
  "append", "setAttribute", "getAttribute", "dataset", "style", "hidden", "disabled", "value", "textContent", "className",
  "innerHTML", "insertAdjacentHTML", "querySelector", "querySelectorAll", "firstElementChild", "addEventListener",
  "focus", "pause", "play", "click",
]);
const TEXT_RANGE_MEMBERS = new Set(["setRangeText", "selectionStart", "selectionEnd"]);     // the text area only

const PRODUCTION_STYLES = ["excited", "angry", "happy", "annoyed", "sad", "surprised", "thoughtful", "curious", "whispers",
                           "shouting", "sarcastic", "laughing"];
const EXAMPLE_3 = "Ура, нам нарешті погодили відпустку! Пакуй валізи, завтра їдемо до мо́ря.";

function openPage({ query = "", sound = true, player: playerOptions = {} } = {}) {
  const page = { byId: {}, timers: [], intervals: [], cleared: [], urls: [], revoked: [], blobs: [], clock: 1000, focused: null,
                 contexts: [], players: [] };
  const raws = new WeakMap();                              // what the script holds -> the record behind it

  function element(tag, initial = {}) {
    const raw = {
      tag, children: [], attributes: {}, listeners: {}, dataset: {}, style: {}, hidden: false, disabled: false, value: "",
      textContent: "", className: "", plays: 0, pauses: 0, lastChild: null, ...initial,
      append(...nodes) {
        for (const node of nodes) {
          assert.ok(raws.has(node), "only elements are appended");
          raw.children.push(raws.get(node));
        }
      },
      setAttribute(name, value) { raw.attributes[name] = String(value); },
      getAttribute(name) { return name in raw.attributes ? raw.attributes[name] : null; },
      addEventListener(type, listener) { (raw.listeners[type] = raw.listeners[type] || []).push(listener); },
      querySelectorAll(selector) {
        return raw.children.filter((child) => child.tag === "button" && (!selector.includes("[data-tag]") || "tag" in child.dataset))
          .map((child) => child.proxy);
      },
      querySelector() { return element("span").proxy; },
      focus() { page.focused = raw; },
      pause() { raw.pauses += 1; },
      play() {
        raw.plays += 1;
        if (raw.onplay) raw.onplay();
        return page.playRefused ? Promise.reject(new Error("not allowed")) : undefined;
      },
      click() { if (raw.onclick && !raw.disabled) raw.onclick(); },
      setRangeText(inserted, start, end, mode) {
        assert.equal(mode, "end");
        raw.value = raw.value.slice(0, start) + inserted + raw.value.slice(end);
        raw.selectionStart = raw.selectionEnd = start + inserted.length;
      },
    };
    // A fresh throw-away element on every call: nothing can be read back from it later.
    Object.defineProperty(raw, "firstElementChild", { get: () => (raw.lastChild = element("span")).proxy });
    const allowed = (name) => typeof name === "symbol" || ELEMENT_MEMBERS.has(name) || /^on[a-z]+$/.test(name)
      || (raw.tag === "textarea" && TEXT_RANGE_MEMBERS.has(name));
    raw.proxy = new Proxy(raw, {
      get(target, name) {
        if (!allowed(name)) throw new Error(`the page reads ${tag}.${String(name)}`);
        return target[name];
      },
      set(target, name, value) {
        if (!allowed(name)) throw new Error(`the page sets ${tag}.${String(name)}`);
        target[name] = value;
        return true;
      },
    });
    raws.set(raw.proxy, raw);
    return raw;
  }

  // The elements of the static markup, with their literal attributes.
  for (const [, tag, attributes, inner] of HTML.matchAll(/<([a-z0-9]+)\b([^>]*\bid="[^"]+"[^>]*)>([^<]*)/g)) {
    const id = /\bid="([^"]+)"/.exec(attributes)[1], value = /\bvalue="([^"]*)"/.exec(attributes);
    assert.ok(!(id in page.byId), `id ${id} occurs twice`);
    page.byId[id] = element(tag, {
      hidden: /\shidden\b/.test(attributes), disabled: /\sdisabled\b/.test(attributes),
      value: tag === "textarea" ? inner : value ? value[1] : "", textContent: inner,
    });
  }

  class Worker {
    constructor(address) {
      assert.equal(page.worker, undefined, "one worker");
      page.worker = this;
      this.address = address;
      this.posted = [];
    }
    postMessage(message) { this.posted.push(JSON.parse(JSON.stringify(message))); }
  }
  class AudioContext {
    constructor(options) {
      if (options && page.contextRefusesRate) throw new Error("this rate is not supported");
      this.options = options;
      page.contexts.push(this);
    }
  }
  // A player that only remembers what it was told.
  function livePlayer(context, changed) {
    const player = {
      context, changed, calls: [], chunks: [], isPlaying: false, endAnswer: true, lingers: false, ...playerOptions,
      get playing() { return player.isPlaying; },
      begin() { player.calls.push("begin"); player.isPlaying = true; changed(); },
      add(audio, sampleRate) { player.calls.push("add"); player.chunks.push({ audio, sampleRate }); },
      end() {
        player.calls.push("end");
        if (!player.lingers) player.isPlaying = false;      // else the last chunk is still sounding
        changed();
        return player.endAnswer;
      },
      stop() { player.calls.push("stop"); player.isPlaying = false; changed(); },
    };
    page.players.push(player);
    return player;
  }

  const scope = {
    document: {
      getElementById(id) {
        if (!(id in page.byId)) throw new Error(`no element with the id ${id}`);
        return page.byId[id].proxy;
      },
      createElement: (tag) => element(tag).proxy,
    },
    Worker, URLSearchParams, console, Blob, livePlayer,
    location: { search: query },
    performance: { now: () => page.clock },
    setInterval(action, delay) { page.intervals.push({ action, delay }); return page.intervals.length; },
    clearInterval(id) { page.cleared.push(id); },
    setTimeout(action, delay) { page.timers.push({ action, delay }); return page.timers.length; },
    URL: {
      createObjectURL(blob) { page.blobs.push(blob); page.urls.push(`blob:clip-${page.urls.length + 1}`); return page.urls.at(-1); },
      revokeObjectURL(url) { page.revoked.push(url); },
    },
  };
  if (sound) scope.AudioContext = AudioContext;
  scope.window = scope;
  vm.createContext(scope);
  vm.runInContext(SCRIPT, scope, { filename: "index.html (script)" });

  const get = (id) => page.byId[id];
  const buttons = (id) => get(id).children.filter((child) => child.tag === "button");
  const pressed = (id) => buttons(id).filter((button) => button.attributes["aria-pressed"] === "true").map((button) => button.textContent);
  Object.assign(page, {
    scope, get, buttons, pressed,
    button: (id, label) => buttons(id).find((button) => button.textContent === label),
    receive: (message) => page.worker.onmessage({ data: message }),
    ready(changes = {}) {
      page.receive({ type: "ready", styles: PRODUCTION_STYLES, voices: ["Siren", "Boyd"], sampleRate: 24000, parameters: 14002604,
                     files: { "model.onnx": 60610341, "stress.bin.gz": 5361402 }, step: 208000, loadTime: 12345.6, threads: 4, ...changes });
    },
    speak() {
      const before = page.worker.posted.length;
      get("speak").click();
      assert.ok(page.worker.posted.length <= before + 1);
      return page.worker.posted[before];
    },
    status: () => get("status").textContent,
    barWidth: () => (get("bar").hidden ? null : get("bar").lastChild.style.width),
  });
  return page;
}

test("the shape of the file", () => {
  assert.equal(scripts.at(-1)[1], "", "the page's script is opened by a bare tag");
  assert.equal(scripts.length, 2);
  assert.match(scripts[0][1], /^\s+src="player\.js"$/);
  assert.equal(scripts[0][2], "");
  assert.ok(HTML.trimEnd().endsWith("</script>\n</body>\n</html>"));
  for (const banned of ["classList", "appendChild", "document.querySelector", "document.body"]) assert.ok(!SCRIPT.includes(banned), banned);
});

test("start-up", () => {
  const page = openPage();
  assert.equal(page.worker.address, "worker.js?v=4");
  assert.deepEqual(page.worker.posted, [{ type: "load" }]);
  assert.equal(page.status(), "Завантаження…");
  assert.equal(page.get("bar").hidden, true);

  assert.deepEqual(page.buttons("examples").map((button) => button.textContent),
                   ["Привітання", "Числа", "Відпустка", "Торт", "Лист", "Мої речі", "Обережно!", "Знову дощ", "Діти сплять", "Сміх",
                    "За́мок і замо́к", "Темп"]);
  assert.deepEqual(page.buttons("styles").map((button) => [button.textContent, button.dataset.tag]), [
    ["без емоції", undefined], ["радість", "happy"], ["захват", "excited"], ["сміх", "laughing"], ["подив", "surprised"],
    ["цікавість", "curious"], ["задума", "thoughtful"], ["сум", "sad"], ["роздратування", "annoyed"], ["злість", "angry"],
    ["крик", "shouting"], ["сарказм", "sarcastic"], ["шепіт", "whispers"]]);
  assert.ok(page.buttons("styles").slice(1).every((button) => button.attributes["data-tag"] === button.dataset.tag));
  for (const id of ["examples", "styles"]) {
    for (const button of page.buttons(id)) assert.equal(button.attributes.type, "button");
  }
  assert.ok(page.buttons("examples").every((button) => !("aria-pressed" in button.attributes) && !button.disabled));
  assert.deepEqual(page.buttons("styles").map((button) => button.attributes["aria-pressed"]), ["true", ...Array(12).fill("false")]);
  assert.deepEqual(page.buttons("styles").map((button) => button.disabled), [false, ...Array(12).fill(true)]);
  assert.equal(page.get("strength").disabled, true);
  assert.equal(page.get("speak").disabled, true);
  assert.equal(page.get("voices").hidden, true);
  assert.equal(page.buttons("voices").length, 0);

  // four stage rows, the first already running; a timer redraws the running ones twice a second
  const rows = page.get("stages").children;
  assert.deepEqual(rows.map((row) => row.children.map((cell) => cell.textContent)), [
    ["›", "Рушій моделі", "", "з'єднуюсь… 0 с"], ["·", "Модель", "", "очікує"], ["·", "Запуск моделі", "", "очікує"],
    ["·", "Словник наголосів", "", "очікує"]]);
  assert.deepEqual(page.intervals.map((timer) => timer.delay), [500]);
  page.clock += 3200;
  page.intervals[0].action();
  assert.equal(rows[0].children[3].textContent, "з'єднуюсь… 3 с");
  assert.equal(rows[1].children[3].textContent, "очікує");
});

test("the threads parameter goes on to the worker", () => {
  assert.equal(openPage({ query: "?threads=2" }).worker.address, "worker.js?v=4&threads=2");
  assert.equal(openPage({ query: "?threads=" }).worker.address, "worker.js?v=4");
  assert.equal(openPage({ query: "?other=1" }).worker.address, "worker.js?v=4");
});

test("before the model is ready an example sets its text and no style", () => {
  const page = openPage();
  page.button("examples", "Відпустка").click();
  assert.equal(page.get("text").value, EXAMPLE_3);
  assert.deepEqual(page.pressed("styles"), ["без емоції"]);
  assert.equal(page.get("strength").disabled, true);
  assert.equal(page.get("speak").disabled, true);
  assert.equal(page.focused, page.get("text"));
  assert.equal(page.speak(), undefined);
});

test("two voices: each button sends the place of its name in the model", () => {
  const page = openPage();
  page.ready();
  page.get("text").value = "Привіт";
  page.get("text").oninput();
  assert.equal(page.get("voices").hidden, false);
  assert.deepEqual(page.buttons("voices").map((button) => button.textContent), ["жіночий", "чоловічий"]);
  assert.deepEqual(page.pressed("voices"), ["жіночий"]);
  assert.equal(page.get("f-voices").textContent, "для кожного з двох голосів");
  assert.equal(page.speak().voice, 0);
  page.receive({ type: "error", id: 1, message: "x" });

  page.button("voices", "жіночий").click();
  assert.equal(page.speak().voice, 0);
  assert.deepEqual(page.pressed("voices"), ["жіночий"]);
  page.receive({ type: "error", id: 2, message: "x" });

  page.button("voices", "чоловічий").click();
  assert.equal(page.speak().voice, 1);
  assert.deepEqual(page.pressed("voices"), ["чоловічий"]);
  assert.deepEqual(page.buttons("voices").map((button) => button.attributes["aria-pressed"]), ["false", "true"]);
});

test("the voices in another order, one known voice, no known voice", () => {
  const sent = (page) => {
    page.get("text").value = "Привіт";
    const message = page.speak();
    page.receive({ type: "error", id: message.id, message: "x" });
    return message.voice;
  };

  let page = openPage();
  page.ready({ voices: ["Boyd", "Siren"] });
  assert.deepEqual(page.buttons("voices").map((button) => button.textContent), ["жіночий", "чоловічий"]);
  assert.deepEqual(page.pressed("voices"), ["жіночий"]);
  assert.equal(sent(page), 1);
  page.button("voices", "чоловічий").click();
  assert.equal(sent(page), 0);
  page.button("voices", "жіночий").click();
  assert.equal(sent(page), 1);

  page = openPage();
  page.ready({ voices: ["Alice", "Bill", "Daniel", "Mark", "Matilda", "Siren"] });
  assert.equal(page.get("voices").hidden, true);
  assert.equal(page.get("f-voices").textContent, "для одного голосу");
  assert.equal(sent(page), 5);
  assert.equal(sent(page), 5);

  page = openPage();
  page.ready({ voices: ["Alice", "Bill"] });
  assert.equal(page.get("voices").hidden, true);
  assert.equal(page.buttons("voices").length, 0);
  assert.equal(page.get("f-voices").textContent, "для одного голосу");
  assert.equal(sent(page), 0);
});

test("styles: ids follow the model's list, buttons of missing styles are hidden", () => {
  const page = openPage();
  page.ready();
  page.get("text").value = "Привіт";
  assert.ok(page.buttons("styles").every((button) => !button.disabled && !button.hidden));
  const ids = {};
  for (const button of page.buttons("styles").slice(1)) {
    button.click();
    assert.deepEqual(page.pressed("styles"), [button.textContent]);
    assert.equal(page.get("strength").disabled, false);
    const message = page.speak();
    ids[button.dataset.tag] = message.style;
    page.receive({ type: "error", id: message.id, message: "x" });
  }
  assert.deepEqual(ids, { happy: 3, excited: 1, laughing: 12, surprised: 6, curious: 8, thoughtful: 7, sad: 5, annoyed: 4, angry: 2,
                          shouting: 10, sarcastic: 11, whispers: 9 });

  const few = openPage();
  few.ready({ styles: ["sad", "happy"] });
  assert.deepEqual(few.buttons("styles").filter((button) => !button.hidden).map((button) => button.textContent), ["без емоції", "радість", "сум"]);
  assert.equal(few.get("f-styles").textContent, "2 емоцій");
  few.button("examples", "Торт").click();                  // its style, surprised, is not in this model
  assert.deepEqual(few.pressed("styles"), ["без емоції"]);
  assert.equal(few.get("strength").disabled, true);
  few.button("examples", "Лист").click();
  assert.deepEqual(few.pressed("styles"), ["сум"]);
  assert.equal(few.speak().style, 1);

  const none = openPage();
  none.ready({ styles: undefined });
  assert.ok(none.buttons("styles").slice(1).every((button) => button.hidden));
  assert.equal(none.get("f-styles").textContent, "0 емоцій");
});

test("an example, the sliders and the request", () => {
  const page = openPage();
  page.ready();
  page.button("examples", "Відпустка").click();
  assert.equal(page.focused, page.get("text"));
  assert.equal(page.get("speak").disabled, false);
  assert.equal(page.worker.posted.length, 1, "an example does not speak");
  page.get("strength").value = "1.5";
  page.get("strength").oninput();
  page.get("speed").value = "0.85";
  page.get("speed").oninput();
  assert.equal(page.get("strength-value").textContent, "1.50");
  assert.equal(page.get("speed-value").textContent, "0.85");

  assert.deepEqual(page.speak(), { type: "speak", id: 1, text: EXAMPLE_3, voice: 0, speed: 0.85, style: 3, strength: 1.5 });
  assert.equal(page.get("strength").disabled, false);
  assert.deepEqual(page.pressed("styles"), ["радість"]);
  assert.equal(page.status(), "Озвучую…");
  assert.equal(page.barWidth(), "0%");
  page.receive({ type: "error", id: 1, message: "x" });

  page.button("styles", "без емоції").click();
  assert.equal(page.get("strength").disabled, true);
  assert.equal(page.get("strength").value, "1.5");
  const second = page.speak();
  assert.deepEqual([second.id, second.style, second.strength], [2, 0, 1.5]);
});

test("the text goes as it is, and a blank one cannot be sent", () => {
  const page = openPage();
  page.ready();
  page.get("text").value = "  \n ";
  page.get("text").oninput();
  assert.equal(page.get("speak").disabled, true);
  page.get("text").value = "  Привіт \n";
  page.get("text").oninput();
  assert.equal(page.get("speak").disabled, false);
  assert.equal(page.speak().text, "  Привіт \n");
});

test("facts and the status when the model is ready", () => {
  const page = openPage();
  page.ready();
  assert.equal(page.get("f-parameters").textContent, "14 002 604");
  assert.equal(page.get("f-size").textContent, "61 МБ");
  assert.equal(page.get("f-styles").textContent, "12 емоцій");
  assert.equal(page.status(), "Готово. Завантаження зайняло 12.3 с. Потоків: 4.");
  assert.equal(page.get("bar").hidden, true);
  assert.equal(page.scope.loadSeconds, 12345.6 / 1000);
  assert.equal(page.scope.threads, 4);
  assert.deepEqual(page.cleared, [1], "the stage timer is stopped");
  assert.deepEqual(page.timers.map((timer) => timer.delay), [2500]);
  assert.equal(page.get("stages").hidden, false);
  page.timers[0].action();
  assert.equal(page.get("stages").hidden, true);

  const single = openPage();
  single.ready({ threads: 1, parameters: 0, files: {} });
  assert.equal(single.status(), "Готово. Завантаження зайняло 12.3 с.");
  assert.equal(single.get("f-parameters").textContent, "—");
  assert.equal(single.get("f-size").textContent, "—");
  assert.equal(single.scope.threads, 1);
});

test("a loading stage from waiting to done", () => {
  const page = openPage();
  const row = page.get("stages").children[1], [sign, , track, note] = row.children, fill = track.children[0];
  const stage = (details) => page.receive({ type: "stage", key: "model", ...details });
  assert.deepEqual([sign.textContent, note.textContent, fill.style.width || ""], ["·", "очікує", ""]);
  stage({ state: "run", total: 60610341 });
  assert.deepEqual([sign.textContent, note.textContent, fill.style.width], ["›", "з'єднуюсь… 0 с", ""]);
  stage({ state: "run", received: 12345678, total: 60610341 });
  assert.deepEqual([sign.textContent, note.textContent, fill.style.width], ["›", "12,3 з 60,6 МБ · 0 с", "20%"]);
  stage({ state: "run", received: 60610341, total: 60610341 });
  assert.deepEqual([sign.textContent, note.textContent, fill.style.width], ["›", "запускаю… 0 с", ""]);
  stage({ state: "done" });
  assert.deepEqual([sign.textContent, note.textContent, fill.style.width], ["✓", "готово · 0.0 с", ""]);

  // the seconds count from the moment a stage leaves waiting; an unknown key changes nothing
  page.receive({ type: "stage", key: "start", state: "run", phase: "start" });
  page.clock += 4230;
  page.receive({ type: "stage", key: "nothing", state: "run" });
  page.intervals[0].action();
  const start = page.get("stages").children[2].children;
  assert.equal(start[3].textContent, "запускаю… 4 с");
  page.receive({ type: "stage", key: "start", state: "done" });
  assert.equal(start[3].textContent, "готово · 4.2 с");
  page.clock += 5000;
  page.receive({ type: "stage", key: "start", state: "done" });
  assert.equal(start[3].textContent, "готово · 4.2 с", "the duration is fixed once");
  assert.equal(note.textContent, "готово · 0.0 с");
});

function clip(length = 36000) {
  const audio = new Float32Array(length);
  audio[0] = 0.0993347;
  audio[1] = -0.5;
  audio[2] = 1.5;
  audio[3] = -2;
  return audio;
}

test("a request from the click to the finished clip", async () => {
  const page = openPage({ player: { lingers: true } });
  page.ready();
  page.button("examples", "Відпустка").click();
  const request = page.speak();
  const [player] = page.players;
  assert.equal(page.contexts.length, 1);
  assert.deepEqual({ ...page.contexts[0].options }, { sampleRate: 24000 });
  assert.equal(player.context, page.contexts[0]);
  assert.deepEqual(player.calls, ["begin"]);
  assert.equal(page.get("audio").pauses, 1);
  assert.equal(page.get("speak").textContent, "Зупинити");
  assert.equal(page.get("speak").disabled, false);

  page.receive({ type: "sentence", id: request.id - 1, index: 0, total: 2, phonemes: "old", audio: new Float32Array(5), sampleRate: 24000 });
  assert.equal(page.status(), "Озвучую…");
  assert.equal(player.chunks.length, 0, "a chunk of an earlier request is ignored");

  const chunk = new Float32Array(100);
  page.receive({ type: "sentence", id: request.id, index: 0, total: 2, phonemes: "<bos> u r ˈɑ <eos>", audio: chunk, sampleRate: 24000 });
  assert.equal(page.status(), "Озвучую речення 1 з 2");
  assert.equal(page.barWidth(), "50%");
  assert.deepEqual(player.chunks, [{ audio: chunk, sampleRate: 24000 }]);
  page.receive({ type: "sentence", id: request.id, index: 1, total: 2, phonemes: "<bos> p ɑ k u j <eos>", audio: chunk, sampleRate: 24000 });
  assert.equal(page.barWidth(), "100%");

  // the visitor changes the style while the request runs: the file is named after the new choice
  page.button("styles", "без емоції").click();
  const audio = clip();
  page.receive({ type: "done", id: request.id - 1, audio, sampleRate: 24000, totalTime: 1, modelTime: 1, phonemeTime: 1 });
  assert.equal(page.get("result").hidden, true);
  page.receive({ type: "done", id: request.id, audio, sampleRate: 24000, totalTime: 400, modelTime: 350, phonemeTime: 12 });

  assert.equal(page.get("m-audio").textContent, "1.5 с");
  assert.equal(page.get("m-time").textContent, "0.40 с");
  assert.equal(page.get("m-speed").textContent, "3.8× реального часу");
  assert.equal(page.get("m-style").textContent, "радість");
  assert.equal(page.get("phonemes").textContent, "<bos> u r ˈɑ <eos>\n<bos> p ɑ k u j <eos>");
  assert.equal(page.get("result").hidden, false);
  assert.equal(page.status(), "Готово.");
  assert.equal(page.get("bar").hidden, true);
  assert.equal(page.get("audio").attributes.src, "blob:clip-1");
  assert.equal(page.get("download").attributes.href, "blob:clip-1");
  assert.equal(page.get("download").attributes.download, "liltts-plain.wav");
  assert.deepEqual(player.calls, ["begin", "add", "add", "end"]);
  assert.equal(page.get("audio").plays, 0, "the chunks were heard already");
  assert.equal(page.get("speak").textContent, "Зупинити", "the last chunk is still sounding");

  const last = page.scope.lastClip;
  assert.deepEqual(Object.keys(last).sort(), ["modelTime", "peak", "phonemeTime", "phonemes", "rms", "samples", "seconds", "style", "totalTime"]);
  assert.deepEqual([last.style, last.seconds, last.samples, last.peak, last.totalTime, last.modelTime, last.phonemeTime],
                   ["радість", 1.5, 36000, 2, 400, 350, 12]);
  assert.ok(Math.abs(last.rms - Math.sqrt((0.0993347 ** 2 + 0.25 + 2.25 + 4) / 36000)) < 1e-9);
  assert.deepEqual(Array.from(last.phonemes), ["<bos> u r ˈɑ <eos>", "<bos> p ɑ k u j <eos>"]);

  // the file: a 44-byte header and 16-bit samples, clamped and truncated toward zero
  const [blob] = page.blobs;
  assert.equal(blob.type, "audio/wav");
  const bytes = Buffer.from(await blob.arrayBuffer());
  assert.equal(bytes.length, 72044);
  assert.equal(bytes.toString("latin1", 0, 4) + bytes.toString("latin1", 8, 16) + bytes.toString("latin1", 36, 40), "RIFFWAVEfmt data");
  assert.deepEqual([bytes.readUInt32LE(4), bytes.readUInt32LE(16), bytes.readUInt16LE(20), bytes.readUInt16LE(22), bytes.readUInt32LE(24),
                    bytes.readUInt32LE(28), bytes.readUInt16LE(32), bytes.readUInt16LE(34), bytes.readUInt32LE(40)],
                   [72036, 16, 1, 1, 24000, 48000, 2, 16, 72000]);
  assert.deepEqual([0, 1, 2, 3, 4].map((i) => bytes.readInt16LE(44 + 2 * i)), [3254, -16383, 32767, -32767, 0]);

  // when the last chunk has sounded the button returns
  player.isPlaying = false;
  player.changed();
  assert.equal(page.get("speak").textContent, "Озвучити");
  assert.equal(page.get("speak").disabled, false);

  // the next clip replaces this one; the player and its context are reused
  const next = page.speak();
  assert.equal(next.id, request.id + 1);
  assert.equal(page.contexts.length, 1);
  assert.equal(page.players.length, 1);
  page.receive({ type: "done", id: next.id, audio: clip(2400), sampleRate: 24000, totalTime: 50, modelTime: 40, phonemeTime: 1 });
  assert.deepEqual(page.revoked, ["blob:clip-1"]);
  assert.equal(page.get("download").attributes.href, "blob:clip-2");
  assert.equal(page.get("m-style").textContent, "без емоції");
  assert.equal(page.get("phonemes").textContent, "");
  assert.equal(page.scope.lastClip.samples, 2400);
});

test("the clip is started through the audio element when the chunks were not heard", async () => {
  for (const [options, plays] of [[{ player: { endAnswer: false } }, 1], [{ player: { endAnswer: true } }, 0], [{ sound: false }, 1]]) {
    const page = openPage(options);
    page.playRefused = true;                                // a refusal is ignored
    page.ready();
    page.button("examples", "Лист").click();
    const request = page.speak();
    assert.equal(page.players.length, options.sound === false ? 0 : 1);
    page.receive({ type: "sentence", id: request.id, index: 0, total: 1, phonemes: "x", audio: clip(10), sampleRate: 24000 });
    page.receive({ type: "done", id: request.id, audio: clip(), sampleRate: 24000, totalTime: 400, modelTime: 1, phonemeTime: 1 });
    assert.equal(page.get("audio").plays, plays);
    assert.equal(page.get("download").attributes.download, "liltts-sad.wav");
    assert.equal(page.status(), "Готово.");
    await new Promise((resolve) => setImmediate(resolve));  // an unhandled rejection would fail the run here
  }
});

test("a context that cannot have the model's rate is made with default settings", () => {
  const page = openPage();
  page.contextRefusesRate = true;
  page.ready();
  page.button("examples", "Лист").click();
  page.speak();
  assert.equal(page.contexts.length, 1);
  assert.equal(page.contexts[0].options, undefined);
  assert.equal(page.players.length, 1);
});

test("a click while the voice sounds stops it and sends nothing", () => {
  const page = openPage();
  page.ready();
  page.button("examples", "Лист").click();
  const request = page.speak();
  const [player] = page.players;
  assert.equal(page.speak(), undefined);
  assert.deepEqual(player.calls, ["begin", "stop"]);
  // the request is still with the worker: nothing to stop, nothing new to send
  assert.equal(page.get("speak").textContent, "Озвучити");
  assert.equal(page.get("speak").disabled, true);
  page.receive({ type: "sentence", id: request.id, index: 0, total: 1, phonemes: "x", audio: clip(10), sampleRate: 24000 });
  assert.equal(page.status(), "Озвучую речення 1 з 1");
  page.receive({ type: "done", id: request.id, audio: clip(), sampleRate: 24000, totalTime: 400, modelTime: 1, phonemeTime: 1 });
  assert.equal(page.get("audio").plays, 0);
  assert.equal(page.get("result").hidden, false);
  assert.equal(page.get("speak").disabled, false);
});

test("playing the clip stops the live playback", () => {
  const page = openPage();
  page.ready();
  page.get("audio").onplay();                              // no player yet: nothing happens
  page.button("examples", "Лист").click();
  page.speak();
  page.get("audio").onplay();
  assert.deepEqual(page.players[0].calls, ["begin", "stop"]);
});

test("errors", () => {
  const page = openPage();
  page.ready();
  page.button("examples", "Лист").click();
  let request = page.speak();
  page.players[0].isPlaying = false;
  page.receive({ type: "error", id: request.id, message: "boom" });
  assert.equal(page.status(), "Щось пішло не так: boom");
  assert.equal(page.get("bar").hidden, true);
  assert.equal(page.get("speak").disabled, false);
  assert.equal(page.get("speak").textContent, "Озвучити");
  assert.deepEqual(page.players[0].calls, ["begin", "end"]);
  assert.equal(page.get("result").hidden, true);

  request = page.speak();
  page.players[0].isPlaying = false;
  page.receive({ type: "error", id: request.id, plain: true, message: "У цьому тексті немає нічого, що можна прочитати українською." });
  assert.equal(page.status(), "У цьому тексті немає нічого, що можна прочитати українською.");
  assert.equal(page.speak().id, 3);

  // a failed load: the stages freeze, the button stays disabled
  const failed = openPage();
  failed.receive({ type: "stage", key: "engine", state: "done" });
  failed.receive({ type: "error", message: "model/model.onnx?v=1: 404" });
  assert.equal(failed.status(), "Щось пішло не так: model/model.onnx?v=1: 404");
  assert.deepEqual(failed.cleared, [1]);
  assert.equal(failed.timers.length, 0);
  assert.equal(failed.get("stages").hidden, false);
  assert.equal(failed.get("speak").disabled, true);

  const broken = openPage();
  broken.worker.onerror({ message: "Script error." });
  assert.equal(broken.status(), "Не вдалося запустити: Script error.");
  assert.deepEqual(broken.cleared, [1]);
});

test("a status message shows its text, and the bar when it has a progress", () => {
  const page = openPage();
  page.receive({ type: "status", text: "Готую…", progress: 0.25 });
  assert.equal(page.status(), "Готую…");
  assert.equal(page.barWidth(), "25%");
  page.receive({ type: "status", text: "Майже" });
  assert.equal(page.status(), "Майже");
  assert.equal(page.get("bar").hidden, true);
});

test("the examples speak of themselves as the chosen voice would", () => {
  const page = openPage();
  const text = page.get("text");
  page.ready();
  page.button("examples", "Лист").click();
  assert.match(text.value, /чекала/);
  page.button("voices", "чоловічий").click();              // the example in the text area follows the voice
  assert.match(text.value, /чекав на цей лист/);
  page.button("examples", "Знову дощ").click();
  assert.match(text.value, /мріяв/);
  page.button("examples", "Діти сплять").click();          // an example without such words is the same for both
  const same = text.value;
  page.button("voices", "жіночий").click();
  assert.equal(text.value, same);
  page.button("examples", "Мої речі").click();
  assert.match(text.value, /просила/);
  text.value += " І ще раз.";                              // a text the visitor has changed is left alone
  page.button("voices", "чоловічий").click();
  assert.match(text.value, /просила не чіпати мої речі! Це вже ні в які ворота не лізе\. І ще раз\.$/);

  const one = openPage();
  one.ready({ voices: ["Boyd"] });                          // a model with the male voice alone starts with it
  one.button("examples", "Торт").click();
  assert.match(one.get("text").value, /повірив/);
});

test("the stress helper puts the mark after the caret", () => {
  const page = openPage();
  const text = page.get("text");
  Object.assign(text, { value: "замок", selectionStart: 2, selectionEnd: 2 });
  page.get("mark").click();
  assert.equal(text.value, "за́мок");
  assert.equal(text.value.indexOf("́"), 2);
  assert.equal(text.selectionStart, 3);
  assert.equal(page.focused, text);
  Object.assign(text, { value: "замок", selectionStart: 1, selectionEnd: 3 });      // a selection is replaced
  page.get("mark").click();
  assert.equal(text.value, "з́ок");
});

test("the speed helper writes a tag around the selected words", () => {
  const page = openPage();
  const text = page.get("text"), button = page.get("tempo"), panel = page.get("tempo-panel"), range = page.get("tempo-range");
  assert.equal(panel.hidden, true);
  button.click();
  assert.equal(panel.hidden, false);
  assert.equal(button.attributes["aria-expanded"], "true");
  assert.equal(page.get("tempo-value").textContent, "0.70");

  Object.assign(text, { value: "один два три", selectionStart: 5, selectionEnd: 8 });
  page.get("tempo-insert").click();                        // the speed the slider starts with
  assert.equal(text.value, "один [speed=0.7]два[/speed] три");
  assert.equal(text.selectionStart, "один [speed=0.7]два[/speed]".length);
  assert.equal(page.focused, text);

  range.value = "1.3";
  range.oninput();
  assert.equal(page.get("tempo-value").textContent, "1.30");
  Object.assign(text, { value: "так", selectionStart: 3, selectionEnd: 3 });        // nothing selected: an empty tag
  page.get("tempo-insert").click();
  assert.equal(text.value, "так[speed=1.3][/speed]");
  assert.equal(text.selectionStart, "так[speed=1.3]".length);
  assert.equal(text.selectionEnd, text.selectionStart);

  button.click();
  assert.equal(panel.hidden, true);
  assert.equal(button.attributes["aria-expanded"], "false");
});

test("Ctrl+Enter and Cmd+Enter in the text area act as the button", () => {
  const page = openPage();
  const press = (keys) => {
    const event = { key: "Enter", ctrlKey: false, metaKey: false, prevented: false, preventDefault() { this.prevented = true; }, ...keys };
    for (const listener of page.get("text").listeners.keydown) listener(event);
    return event.prevented;
  };
  press({ ctrlKey: true });
  assert.equal(page.worker.posted.length, 1, "nothing before the model is ready");
  page.ready();
  page.get("text").value = "Привіт";
  page.get("text").oninput();
  press({});
  press({ key: "a", ctrlKey: true });
  assert.equal(page.worker.posted.length, 1);
  assert.equal(press({ ctrlKey: true }), true);
  assert.deepEqual(page.worker.posted.slice(1).map((message) => [message.type, message.id]), [["speak", 1]]);
  press({ metaKey: true });                                 // the voice is sounding: this stops it
  assert.deepEqual(page.players[0].calls, ["begin", "stop"]);
  assert.equal(page.worker.posted.length, 2);
});

test("emotion mixing sends styleWeights and supports presets and negative weights", () => {
  const page = openPage();
  assert.equal(page.get("mix-bar").hidden, true);
  page.ready({ styleMix: false });
  assert.equal(page.get("mix-bar").hidden, true, "models without style_weights hide the mix bar");

  const mixPage = openPage();
  mixPage.ready({ styleMix: true });
  assert.equal(mixPage.get("mix-bar").hidden, false);
  assert.equal(mixPage.get("mix-panel").hidden, true);

  mixPage.button("styles", "злість").click();
  mixPage.get("mix-toggle").click();
  assert.equal(mixPage.get("mix-panel").hidden, false);
  assert.equal(mixPage.get("mix-toggle").attributes["aria-expanded"], "true");
  assert.deepEqual(mixPage.pressed("styles"), ["злість"], "entering mix mode keeps the selected style");

  mixPage.button("styles", "шепіт").click();
  assert.deepEqual(mixPage.pressed("styles"), ["злість", "шепіт"]);
  assert.equal(mixPage.get("strength").disabled, false);

  mixPage.get("text").value = "Тихіше, послухай мене.";
  const sent = mixPage.speak();
  assert.equal(sent.style, 0);
  assert.equal(sent.styleWeights.length, PRODUCTION_STYLES.length + 1);
  assert.equal(sent.styleWeights[2], 1);   // angry = index 2
  assert.equal(sent.styleWeights[9], 1);   // whispers = index 9
  mixPage.receive({ type: "done", id: sent.id, audio: new Float32Array(2400), sampleRate: 24000, totalTime: 100, modelTime: 90, phonemeTime: 10 });
  assert.equal(mixPage.get("m-style").textContent, "злість +1.0, шепіт +1.0");
  assert.equal(mixPage.get("download").attributes.download, "liltts-angry-whispers.wav");

  // Preset with negative weight: "спокійна радість" (happy +0.9, excited -0.5)
  mixPage.button("mix-presets", "спокійна радість").click();
  assert.deepEqual(mixPage.pressed("styles"), ["радість", "захват"]);
  const sentPreset = mixPage.speak();
  assert.equal(sentPreset.styleWeights[3], 0.9);   // happy
  assert.equal(sentPreset.styleWeights[1], -0.5);  // excited
  assert.equal(sentPreset.strength, 1.2);
  mixPage.receive({ type: "error", id: sentPreset.id, message: "x" });

  // Clicking "без емоції" clears the mix.
  mixPage.button("styles", "без емоції").click();
  assert.deepEqual(mixPage.pressed("styles"), ["без емоції"]);
  assert.equal(mixPage.get("strength").disabled, true);
});

test("the stand-in is strict", () => {
  const page = openPage();
  assert.throws(() => page.scope.document.getElementById("nothing"), /no element/);
  assert.throws(() => page.scope.document.getElementById("text").classList, /the page reads/);
  assert.throws(() => { page.scope.document.getElementById("audio").src = "x"; }, /the page sets/);
});
