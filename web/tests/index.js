// `node --test web/tests/` hands this folder to node as one test file; it pulls in the real ones.
const fs = require("node:fs");
const path = require("node:path");

for (const name of fs.readdirSync(__dirname).sort()) {
  if (name.endsWith(".test.js")) require(path.join(__dirname, name));
}
