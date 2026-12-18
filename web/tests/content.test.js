// The fixed content of the page: every element id, and the attributes and structure the scripts rely on.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const WEB = path.join(__dirname, "..");
const HTML = fs.readFileSync(path.join(WEB, "index.html"), "utf8");

const IDS = ["text", "mark", "tempo", "tempo-panel", "tempo-range", "tempo-value", "tempo-insert", "examples", "voices", "styles",
             "mix-bar", "mix-toggle", "mix-panel", "mix-presets", "mix-rows", "mix-hint",
             "strength", "strength-value", "speed", "speed-value", "speak",
             "status", "bar", "stages", "result", "audio", "download", "m-audio", "m-time", "m-speed", "m-style", "phonemes",
             "f-parameters", "f-size", "f-styles", "f-voices", "laugh-note"];

const squeeze = (text) => text.replace(/\s+/g, " ");
const body = HTML.slice(HTML.indexOf("<body>"), HTML.indexOf("<script"));
const visible = squeeze(body.replace(/<[^>]+>/g, ""));

test("every element id is in the markup, once", () => {
  for (const id of IDS) assert.equal(HTML.split(`id="${id}"`).length - 1, 1, id);
});

test("attributes the scripts and outside checks rely on", () => {
  const tag = (id) => new RegExp(`<[a-z]+\\b[^>]*\\bid="${id}"[^>]*>`).exec(HTML)[0];
  assert.match(HTML, /<html lang="uk">/);
  assert.match(HTML, /<meta charset="utf-8">/);
  assert.match(HTML, /<meta name="viewport" content="width=device-width, initial-scale=1">/);
  for (const id of ["voices", "bar", "result"]) assert.match(tag(id), /\shidden\b/, id);
  for (const id of ["stages", "examples", "styles", "status"]) assert.doesNotMatch(tag(id), /\shidden\b/, id);
  for (const id of ["strength", "speak"]) assert.match(tag(id), /\sdisabled\b/, id);
  assert.doesNotMatch(tag("speed"), /\sdisabled\b/);
  assert.match(tag("strength"), /type="range"/);
  for (const attribute of ['min="0"', 'max="2"', 'step="0.25"', 'value="1"']) assert.ok(tag("strength").includes(attribute), attribute);
  for (const attribute of ['min="0.7"', 'max="1.4"', 'step="0.05"', 'value="1"']) assert.ok(tag("speed").includes(attribute), attribute);
  for (const [id, label] of [["examples", "Приклади"], ["voices", "Голос"], ["styles", "Емоція"]]) {
    assert.ok(tag(id).includes('role="group"') && tag(id).includes(`aria-label="${label}"`), id);
  }
  assert.ok(tag("text").includes('spellcheck="false"') && tag("text").includes('lang="uk"') && tag("text").includes('aria-label="Текст для озвучення"'));
  assert.ok(tag("status").includes('role="status"'));
  assert.ok(tag("stages").includes('aria-label="Етапи завантаження"'));
  assert.ok(tag("download").includes('download="liltts.wav"'));
  assert.match(tag("audio"), /\scontrols\b/);
  assert.match(HTML, /<div class="track" id="bar" hidden><span><\/span><\/div>/, "the bar's first child is its fill");
  assert.match(HTML, /<link rel="icon" href="data:image\/svg\+xml,/);
});

const REPOSITORY = "https://github.com/skypro1111/liltts";

test("nothing is fetched from another origin", () => {
  const links = Array.from(HTML.matchAll(/<a\b[^>]*\bhref="([^"]*)"/g), (found) => found[1]);
  assert.deepEqual(links, [REPOSITORY], "the one link out of the page is the repository, in the footer");
  for (const [, address] of HTML.matchAll(/\b(?:src|href)="([^"]*)"/g)) {
    assert.ok(address === "player.js" || address.startsWith("data:") || address === REPOSITORY, address);
  }
  const rest = HTML.replace(/xmlns='http:\/\/www\.w3\.org\/2000\/svg'/, "").replace(`href="${REPOSITORY}"`, "");
  assert.doesNotMatch(rest, /https?:\/\/|@import|url\(/);
});

test("every colour is a custom property", () => {
  const css = /<style>([\s\S]*?)<\/style>/.exec(HTML)[1];
  const rules = css.replace(/:root\s*\{[^}]*\}/g, "");
  assert.doesNotMatch(rules, /#[0-9a-f]{3,8}\b|rgba?\(|hsla?\(/i);
  assert.match(css, /@media \(prefers-color-scheme: dark\)/);
  const names = (block) => Array.from(block.matchAll(/--([a-z-]+):\s*(?:#|rgba)/g), (found) => found[1]).sort();
  const [light, dark] = Array.from(css.matchAll(/:root\s*\{([^}]*)\}/g), (found) => names(found[1]));
  assert.deepEqual(dark, light, "the dark scheme redefines every colour");
});

test("the footer ends the page", () => {
  const footer = /<footer>([\s\S]*?)<\/footer>/.exec(HTML)[1];
  assert.equal(footer.split("<p").length - 1, 6);
  assert.ok(footer.includes(`href="${REPOSITORY}"`));
  assert.match(HTML, /<\/footer>\s*<\/main>\s*<script src="player\.js"><\/script>/);
});

test("the heading and its tail are one heading", () => {
  assert.ok(visible.includes("Український синтез мовлення з емоціями Напишіть текст"));
});
