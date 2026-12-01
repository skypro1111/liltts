#!/usr/bin/env python3
"""Serve the demo page on this machine.

The page is static files and any web server can serve it. This one adds the two headers
(Cross-Origin-Opener-Policy, Cross-Origin-Embedder-Policy) that let the browser give the model
several threads; without them synthesis still works, on one thread. Open the page as
http://localhost:<port>/ (or over HTTPS): browsers grant neither cache storage nor isolation to
other plain-HTTP addresses.
"""

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SITE = Path(__file__).resolve().parent      # the page lives beside this script


class Handler(SimpleHTTPRequestHandler):
    # The runtime compiles its binary while it streams and imports its loader as a module; both need these types,
    # which an old table of the system may lack.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".mjs": "text/javascript",
                      ".js": "text/javascript"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("port", nargs="?", type=int, default=8000)
    port = parser.parse_args().port
    server = ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(SITE)))
    print(f"http://localhost:{port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
