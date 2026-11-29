"""The hand editor: a page with sliders that reads and writes the YAML.

The YAML file stays the source of truth.  The page loads it, shows the parameters
that matter as sliders, renders a preview through the same builder the
simulation uses, and writes the file back when asked.  Nothing is stored in the
browser: reload the page and you see the file as it is on disk.

Standard library only -- ``http.server`` and ``json``.  A web framework would be
more code, not less, for a page with one form on it.
"""

from __future__ import annotations

import html
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

from ruka.geometry import build, load
from ruka.geometry.spec import SpecError


def _read_spec_dict(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write_spec_dict(path: Path, data: dict) -> None:
    """Write YAML with a stable layout and Czech comments preserved by PyYAML."""
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False,
                          default_flow_style=False, width=100)
    # YAML written back from a dict loses the original comments, so say so
    header = (
        "# Tento soubor zapsal webový editor ruky. Komentáře z původního\n"
        "# souboru se při zápisu ztratily; pokud je potřebuješ, upravuj YAML\n"
        "# ručně a editor používej jen na zkoušení.\n\n"
    )
    path.write_text(header + text, encoding="utf-8")


PAGE = """<!doctype html>
<html lang="cs">
<head>
<meta charset="utf-8">
<title>Editor ruky</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 14px/1.5 system-ui, sans-serif; margin: 0; padding: 16px;
         display: grid; grid-template-columns: 320px 1fr; gap: 20px; }}
  h1 {{ font-size: 16px; margin: 0 0 12px; }}
  h2 {{ font-size: 13px; margin: 18px 0 6px; text-transform: uppercase;
        letter-spacing: .04em; opacity: .6; }}
  label {{ display: grid; grid-template-columns: 1fr 68px; gap: 8px;
           align-items: center; margin: 4px 0; }}
  input[type=range] {{ grid-column: 1 / -1; width: 100%; }}
  output {{ font-variant-numeric: tabular-nums; text-align: right;
            font-size: 12px; opacity: .8; }}
  button {{ font: inherit; padding: 6px 14px; margin: 6px 6px 0 0;
            cursor: pointer; }}
  img {{ max-width: 100%; border-radius: 6px; background: #fff; }}
  .note {{ font-size: 12px; opacity: .65; margin-top: 12px; }}
  .error {{ color: #b2182b; font-size: 13px; white-space: pre-wrap; }}
</style>
</head>
<body>
<div>
  <h1>{name}</h1>
  <div id="controls"></div>
  <button onclick="save()">Uložit do YAML</button>
  <button onclick="load()">Načíst znovu</button>
  <div class="note">
    Posuvníky mění ruku v paměti a překreslují náhled. Do souboru se zapíše,
    až zmáčkneš Uložit. YAML zůstává zdroj pravdy.
  </div>
  <div class="error" id="err"></div>
</div>
<div>
  <img id="preview" alt="náhled ruky">
</div>
<script>
let spec = {spec_json};

const SLIDERS = [
  ["orientation.tilt_deg", "sklon", -30, 60, 1],
  ["orientation.roll_deg", "roll", -30, 30, 1],
  ["anatomy.wrist.height", "výška zápěstí", 5, 25, 0.5],
  ["anatomy.palm.height", "výška dlaně", 5, 22, 0.5],
  ["anatomy.palm.wrist_fall", "spád k zápěstí", 0, 12, 0.5],
  ["anatomy.palm.dome.amplitude", "klenba dlaně", 0, 16, 0.5],
];

function get(path) {{
  return path.split(".").reduce((o, k) => o?.[k], spec);
}}
function set(path, value) {{
  const keys = path.split(".");
  let o = spec;
  for (const k of keys.slice(0, -1)) o = o[k] = o[k] ?? {{}};
  o[keys.at(-1)] = value;
}}

function build() {{
  const box = document.getElementById("controls");
  box.innerHTML = "";
  for (const [path, label, min, max, step] of SLIDERS) {{
    const v = get(path);
    if (v === undefined) continue;
    const wrap = document.createElement("label");
    wrap.innerHTML = `<span>${{label}}</span><output>${{v}}</output>
      <input type="range" min="${{min}}" max="${{max}}" step="${{step}}" value="${{v}}">`;
    const input = wrap.querySelector("input");
    const out = wrap.querySelector("output");
    input.addEventListener("input", () => {{
      out.textContent = input.value;
      set(path, parseFloat(input.value));
      preview();
    }});
    box.appendChild(wrap);
  }}
  // per-finger flexion
  const h2 = document.createElement("h2");
  h2.textContent = "ohnutí prstů";
  box.appendChild(h2);
  spec.anatomy.fingers.forEach((f, idx) => {{
    const wrap = document.createElement("label");
    wrap.innerHTML = `<span>${{f.name}}</span><output>${{f.flexion_deg || 0}}</output>
      <input type="range" min="0" max="60" step="1" value="${{f.flexion_deg || 0}}">`;
    const input = wrap.querySelector("input");
    const out = wrap.querySelector("output");
    input.addEventListener("input", () => {{
      out.textContent = input.value;
      spec.anatomy.fingers[idx].flexion_deg = parseFloat(input.value);
      preview();
    }});
    box.appendChild(wrap);
  }});
}}

let timer = null;
function preview() {{
  clearTimeout(timer);
  timer = setTimeout(async () => {{
    const r = await fetch("preview", {{
      method: "POST", headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify(spec),
    }});
    if (r.ok) {{
      document.getElementById("preview").src = URL.createObjectURL(await r.blob());
      document.getElementById("err").textContent = "";
    }} else {{
      document.getElementById("err").textContent = await r.text();
    }}
  }}, 180);
}}

async function save() {{
  const r = await fetch("save", {{
    method: "POST", headers: {{"Content-Type": "application/json"}},
    body: JSON.stringify(spec),
  }});
  document.getElementById("err").textContent = r.ok
    ? "uloženo do " + spec.name + ".yaml"
    : await r.text();
  if (r.ok) document.getElementById("err").style.color = "#2e8b57";
}}

async function load() {{
  const r = await fetch("spec");
  spec = await r.json();
  build();
  preview();
}}

build();
preview();
</script>
</body>
</html>
"""


def make_app(spec_path: str | Path, width: int = 900):
    """Return a handler class bound to one specification file."""
    spec_path = Path(spec_path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet: this is a local tool
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code: int, message: str) -> None:
            self._send(code, message.encode("utf-8"), "text/plain; charset=utf-8")

        def do_GET(self) -> None:
            route = urlparse(self.path).path
            if route in ("/", "/index.html"):
                try:
                    data = _read_spec_dict(spec_path)
                except Exception as exc:  # noqa: BLE001 - report anything to the page
                    self._error(500, f"YAML nejde načíst: {exc}")
                    return
                page = PAGE.format(
                    name=html.escape(str(data.get("name", "ruka"))),
                    spec_json=json.dumps(data, ensure_ascii=False),
                )
                self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            elif route == "/spec":
                self._send(200, json.dumps(_read_spec_dict(spec_path),
                                           ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")
            else:
                self._error(404, "neznámá cesta")

        def do_POST(self) -> None:
            route = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            payload = self.rfile.read(length)

            if route == "/save":
                try:
                    data = json.loads(payload)
                except ValueError as exc:
                    self._error(400, f"tělo požadavku není JSON: {exc}")
                    return

                # Validate BEFORE touching the file.  Writing first and then
                # checking destroys the user's specification when the check
                # fails -- the file on disk is the only copy, and a browser with
                # a broken slider is not a backup.
                tmp = spec_path.with_suffix(".saving.yaml")
                try:
                    _write_spec_dict(tmp, data)
                    load(tmp)
                except (SpecError, ValueError, OSError) as exc:
                    self._error(422, f"neuloženo, soubor zůstal beze změny: {exc}")
                    return
                finally:
                    tmp.unlink(missing_ok=True)

                try:
                    _write_spec_dict(spec_path, data)
                except OSError as exc:
                    self._error(500, f"zápis selhal: {exc}")
                    return
                self._send(200, b"ok", "text/plain")

            elif route == "/preview":
                try:
                    data = json.loads(payload)
                    tmp = spec_path.with_suffix(".preview.yaml")
                    _write_spec_dict(tmp, data)
                    try:
                        spec = load(tmp)
                        grid = build(spec)
                    finally:
                        tmp.unlink(missing_ok=True)
                    png = _render_preview(spec, grid, width)
                except (SpecError, ValueError) as exc:
                    self._error(422, f"náhled se nepovedl: {exc}")
                    return
                except OSError as exc:
                    self._error(500, f"chyba souboru: {exc}")
                    return
                self._send(200, png, "image/png")
            else:
                self._error(404, "neznámá cesta")

    return Handler


def _render_preview(spec, grid, width: int) -> bytes:
    """A fast PNG of the height field, drawn in-process.

    Deliberately matplotlib rather than R: the preview is a live thumbnail that
    has to come back in a fraction of a second while a slider is being dragged.
    The publication figures still go through R/plots.R.
    """
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    z = np.where(grid.mask, grid.Z, np.nan)
    fig, ax = plt.subplots(figsize=(width / 100, width / 220), dpi=100)
    ax.imshow(z, origin="lower", cmap="viridis_r",
              extent=(*spec.domain.x, *spec.domain.y), interpolation="nearest")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(0, 0, 1, 1)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return buf.getvalue()


def serve(spec_path: str | Path, port: int = 0) -> tuple[ThreadingHTTPServer, int]:
    """Start the editor on ``port`` (0 = pick a free one).  Returns the server."""
    handler = make_app(spec_path)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]
