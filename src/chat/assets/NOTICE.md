# Borrowed from Strata's web app

`src/chat/assets/app.js`, `history.js`, `app.css` and `sprite.svg`, and the replica panels in
`src/dash/assets/js/replicas.js` and `src/dash/assets/css/replicas.css`, start
from Strata's web app (`serve/web/app.js`, `app.css`, `components.css`,
`tokens.css`, `index.html`, `sprite.svg`), copied on 2026-10-17 from the
deployed Strata 0.1.41 at `/opt/strata` (`DEPLOYED`: `fb58e0db-dirty`; the
engine's `BUILD.json` src `62eb4907c92a8cb7`).

What changed: restyled onto the router's `/webui` theme (the `--st-*` tokens
are mapped onto its palette), pointed at the router's API (`/v1/models`,
`/v1/chat/completions` through the queue, `/status` for the replicas' stats),
and generalized to llama.cpp replicas. Not carried over: Strata's settings and
run-config editing (`/settings`, `/config`), its MCP panel and tool calls, the
API-key field, the About tab, the experimental speed projection, and anything
else that calls a Strata-only endpoint.

Strata's license:

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
