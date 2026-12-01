#!/usr/bin/env python
"""Compare the JavaScript front end of the page with the Python front end, line by line.

    check_js_frontend.py <texts.txt> [--dictionary stress.bin.gz] [--frontend web/uk-frontend.js]

Every line of the text file goes through ``liltts.text.phonemize`` and through ``phonemize`` of
``web/uk-frontend.js`` run in node, twice: with the packed stress dictionary of a web export
installed on both sides, and with no dictionary at all (automatic stress off in Python). A line
differs when its symbols, ids, stress ids or its outcome (spoken, nothing to pronounce, invalid)
are not the same. Prints the number of differing lines per mode; exit status 1 on any difference.
"""

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from liltts import stress_lite, text as text_layer    # noqa: E402
from liltts import ukrainian as rules                 # noqa: E402

# Reads {"frontend", "dictionary", "lines"} on standard input, writes one result per line as JSON.
NODE_SIDE = r"""
const fs = require("fs"), zlib = require("zlib");
const job = JSON.parse(fs.readFileSync(0, "utf8"));
const frontend = require(job.frontend);
if (job.dictionary) frontend.install(new Uint8Array(zlib.gunzipSync(fs.readFileSync(job.dictionary))));
const results = job.lines.map((line) => {
  try {
    const found = frontend.phonemize(line);
    return { outcome: "spoken", symbols: found.symbols, ids: found.ids, stress: found.stress };
  } catch (error) {
    if (error instanceof frontend.NothingToPronounce) return { outcome: "unreadable" };
    return { outcome: error.constructor === Error ? "invalid" : "failure: " + error };
  }
});
process.stdout.write(JSON.stringify(results));
"""


def python_side(lines, auto_stress):
    results = []
    for line in lines:
        try:
            found = text_layer.phonemize(line, auto_stress=auto_stress)
            results.append({"outcome": "spoken", "symbols": found.symbols, "ids": found.ids, "stress": found.stress})
        except text_layer.UnreadableText:
            results.append({"outcome": "unreadable"})
        except ValueError:
            results.append({"outcome": "invalid"})
    return results


def node_side(lines, frontend, dictionary):
    job = {"frontend": str(frontend.resolve()), "dictionary": dictionary and str(dictionary.resolve()), "lines": lines}
    done = subprocess.run(["node", "-e", NODE_SIDE], input=json.dumps(job).encode("utf-8"), stdout=subprocess.PIPE, check=True)
    return json.loads(done.stdout)


def compare(mode, lines, ours, theirs, show):
    different = [i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b]
    for i in different[:show]:
        print(f"  line {i + 1}: {lines[i]!r}")
        for side, result in (("python", ours[i]), ("node  ", theirs[i])):
            detail = " ".join(f"{s}{'ˈ' if level else ''}" for s, level in zip(result.get("symbols", ()), result.get("stress", ())))
            print(f"    {side} {result['outcome']} {detail}")
    print(f"{mode}: {len(different)} of {len(lines)} lines differ")
    return len(different)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("texts", help="UTF-8 text file, one text per line")
    parser.add_argument("--dictionary", default=str(ROOT / "local/web/model/stress.bin.gz"),
                        help="stress.bin.gz of a web export (default: local/web/model/stress.bin.gz)")
    parser.add_argument("--frontend", default=str(ROOT / "web/uk-frontend.js"))
    parser.add_argument("--show", type=int, default=5, help="how many differing lines to print per mode")
    args = parser.parse_args()

    # Split at line feeds only: other line separators are part of a text, and both sides must see them.
    lines = Path(args.texts).read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    frontend, dictionary = Path(args.frontend), Path(args.dictionary)

    # Without a dictionary the page adds no stress and restores no apostrophe. The Python rules would otherwise
    # look for the dictionary of the stress package, so they are told there is none.
    rules._lexicon = frozenset()
    differences = compare("without a dictionary", lines, python_side(lines, False), node_side(lines, frontend, None), args.show)

    # Installing is global on both sides, so this mode comes last (node gets a fresh process anyway).
    stress_lite.install(gzip.decompress(dictionary.read_bytes()))
    differences += compare("with the dictionary", lines, python_side(lines, True), node_side(lines, frontend, dictionary), args.show)
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
