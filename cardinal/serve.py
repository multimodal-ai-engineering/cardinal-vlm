"""`cardinal serve`: a local page to pick cards, edit chapter titles and re-render.

The server is the standard library's http.server, bound to 127.0.0.1 only. The
page, its style and its script are in this file; it loads nothing from the
internet. The CLI runs it under `no_network(loopback_listener=True)`, so the
process can listen on loopback but cannot connect anywhere (offline.py).

Routes:
    GET  /                 the page
    GET  /api/state        cards, chapter titles, films, render status (JSON)
    GET  /cards/<name>     a rendered card PNG
    GET  /film/<name>      a rendered film (byte ranges, so the video can seek)
    POST /api/chapters     {"titles": {"1": "...", ...}}: save edited titles
    POST /api/export       {"cards": ["01_year_in_numbers.png", ...]}: copy to out/export
    POST /api/render       re-render the cards and the last documentary

Requests must name this server in the Host header (127.0.0.1:<port> or
localhost:<port>), and POSTs must send JSON from this page's origin. That keeps
other web pages and DNS-rebinding tricks from driving the server.
"""

import json
import shutil
import socketserver
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from cardinal import documentary, paths

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
SELECTION_FILE = "serve.json"


# ---------------------------------------------------------------------------
# State on disk
# ---------------------------------------------------------------------------


def card_files() -> list[Path]:
    folder = paths.cards_out_dir()
    return sorted(folder.glob("*.png")) if folder.exists() else []


def film_files() -> list[Path]:
    folder = paths.film_out_dir()
    if not folder.exists():
        return []
    return sorted(p for p in folder.glob("*.mp4") if not p.name.endswith(".partial.mp4"))


def selection_path() -> Path:
    return paths.data_root() / "out" / SELECTION_FILE


def read_selection() -> set[str] | None:
    path = selection_path()
    return set(json.loads(path.read_text())["export"]) if path.exists() else None


def export_cards(names: list[str]) -> int:
    """Copy the chosen cards to out/export, replacing what was there."""
    known = {p.name: p for p in card_files()}
    chosen = [known[n] for n in names if n in known]
    folder = paths.export_dir()
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for path in chosen:
        # Cards are drawn on a blank canvas with no metadata (render.py); a copy stays clean.
        shutil.copyfile(path, folder / path.name)
    selection_path().write_text(json.dumps({"export": [p.name for p in chosen]}) + "\n")
    return len(chosen)


def save_titles(titles: dict) -> None:
    last = documentary.read_last_film()
    if last is None:
        raise ValueError("render a documentary first")
    edits = {int(n): str(t)[:80] for n, t in titles.items()}
    documentary.save_title_edits(last["title_key"], edits)
    for chapter in last["chapters"]:
        if edits.get(chapter["part"], "").strip():
            chapter["title"] = edits[chapter["part"]].strip()
    documentary.last_film_file().write_text(json.dumps(last, indent=1) + "\n")


def state(render_status: dict) -> dict:
    selected = read_selection()
    cards = [{"file": p.name, "id": p.stem.split("_", 1)[-1],
              "selected": selected is None or p.name in selected} for p in card_files()]
    last = documentary.read_last_film()
    return {"cards": cards, "film": last, "films": [p.name for p in film_files()],
            "render": dict(render_status)}


# ---------------------------------------------------------------------------
# Re-render in the background
# ---------------------------------------------------------------------------


class Renderer:
    """Runs one re-render at a time on a background thread."""

    def __init__(self):
        self.status = {"state": "idle", "message": ""}
        self.lock = threading.Lock()

    def start(self) -> bool:
        with self.lock:
            if self.status["state"] == "running":
                return False
            self.status = {"state": "running", "message": "Rendering cards and film"}
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _run(self):
        from cardinal.make_cards import run_cards

        last = documentary.read_last_film() or {}
        try:
            run_cards(year=last.get("year"), places_enabled=bool(last.get("places")))
            if last:
                music = Path(last["music"]) if last.get("music") else None
                documentary.run_film("documentary", last["year"], last["style"], last["take"],
                                     music, last["letterbox"], last["places"], last["query"])
            self.status = {"state": "done", "message": "Done"}
        except Exception as error:  # noqa: BLE001 - shown on the page; the server keeps running
            self.status = {"state": "error", "message": str(error)[:300]}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        # HTTPServer.server_bind looks up the host's name (a DNS query). Skip it.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class Handler(BaseHTTPRequestHandler):
    server_version = "cardinal"
    sys_version = ""
    renderer: Renderer = None  # set by make_server

    def log_message(self, format, *args):
        pass  # request lines name card and film files; keep them off the terminal

    # Checks

    def allowed_hosts(self) -> set[str]:
        port = self.server.server_port
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def host_ok(self) -> bool:
        return self.headers.get("Host", "") in self.allowed_hosts()

    def post_ok(self) -> bool:
        origin = self.headers.get("Origin")
        same_origin = origin is None or origin.removeprefix("http://") in self.allowed_hosts()
        is_json = self.headers.get("Content-Type", "").startswith("application/json")
        return same_origin and is_json

    # Responses

    def send_bytes(self, body: bytes, content_type: str, status=HTTPStatus.OK, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, data, status=HTTPStatus.OK):
        self.send_bytes(json.dumps(data).encode(), "application/json", status)

    def send_file(self, path: Path, content_type: str):
        size = path.stat().st_size
        start, end = 0, size - 1
        ranged = self.headers.get("Range", "")
        if ranged.startswith("bytes="):
            first, _, last = ranged[6:].split(",")[0].partition("-")
            if first:
                start, end = int(first), int(last) if last else size - 1
            elif last:
                start = max(0, size - int(last))
            end = min(end, size - 1)
        with open(path, "rb") as handle:
            handle.seek(start)
            body = handle.read(end - start + 1)
        extra = {"Accept-Ranges": "bytes"}
        status = HTTPStatus.OK
        if ranged:
            status = HTTPStatus.PARTIAL_CONTENT
            extra["Content-Range"] = f"bytes {start}-{end}/{size}"
        self.send_bytes(body, content_type, status, extra)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(min(length, 1 << 20)) or b"{}")

    # Methods

    def do_GET(self):
        if not self.host_ok():
            return self.send_json({"error": "wrong host"}, HTTPStatus.FORBIDDEN)
        path = unquote(urlsplit(self.path).path)
        route, _, name = path.removeprefix("/").partition("/")
        if path in ("/", "/index.html"):
            return self.send_bytes(PAGE.encode(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self.send_json(state(self.renderer.status))
        # Files are looked up by exact name in a listing, never joined from the URL.
        if route == "cards":
            match = {p.name: p for p in card_files()}.get(name)
            if match:
                return self.send_file(match, "image/png")
        if route == "film":
            match = {p.name: p for p in film_files()}.get(name)
            if match:
                return self.send_file(match, "video/mp4")
        return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    do_HEAD = do_GET

    def do_POST(self):
        if not (self.host_ok() and self.post_ok()):
            return self.send_json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
        try:
            body = self.read_json()
            if self.path == "/api/chapters":
                save_titles(body.get("titles", {}))
                return self.send_json({"ok": True})
            if self.path == "/api/export":
                count = export_cards(list(body.get("cards", [])))
                return self.send_json({"ok": True, "exported": count,
                                       "folder": str(paths.export_dir())})
            if self.path == "/api/render":
                started = self.renderer.start()
                return self.send_json({"ok": started})
        except (ValueError, KeyError, TypeError) as error:
            return self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)


def make_server(port: int = DEFAULT_PORT) -> LocalServer:
    handler = type("BoundHandler", (Handler,), {"renderer": Renderer()})
    return LocalServer((HOST, port), handler)


def run_serve(port: int = DEFAULT_PORT) -> int:
    server = make_server(port)
    print(f"Cardinal is at http://{HOST}:{server.server_port}/ (this computer only)."
          " Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


# ---------------------------------------------------------------------------
# The page: inline HTML, CSS and script. No external files.
# ---------------------------------------------------------------------------

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cardinal</title>
<style>
  :root { --bg: #f8f6f1; --ink: #1c1c1e; --muted: #646468; --accent: #b22234; --line: #ddd8cc; }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #161618; --ink: #ecebe6; --muted: #a0a0a6; --accent: #e0606f; --line: #333336; }
  }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font: 16px/1.5 -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 64px; }
  h1 { font-size: 24px; margin: 0 0 4px; }
  h2 { font-size: 18px; margin: 32px 0 8px; }
  p.note { color: var(--muted); margin: 0 0 12px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 12px; }
  .card { border: 1px solid var(--line); border-radius: 6px; padding: 6px; }
  .card img { width: 100%; display: block; border-radius: 3px; }
  .card label { display: flex; gap: 6px; align-items: center; font-size: 14px; margin-top: 6px; }
  .chapter { display: grid; grid-template-columns: 160px 1fr; gap: 8px; margin-bottom: 8px;
             align-items: center; }
  .chapter input { font: inherit; padding: 6px 8px; border: 1px solid var(--line);
                   border-radius: 4px; background: transparent; color: var(--ink); }
  button { font: inherit; padding: 6px 14px; border-radius: 4px; border: 1px solid var(--accent);
           background: var(--accent); color: #fff; cursor: pointer; margin-right: 8px; }
  button.plain { background: transparent; color: var(--accent); }
  video { width: 100%; max-height: 70vh; background: #000; border-radius: 4px; }
  #status { color: var(--muted); margin-top: 8px; min-height: 1.5em; }
  @media (max-width: 560px) { .chapter { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main>
  <h1>Cardinal</h1>
  <p class="note">Served from this computer only. Nothing on this page leaves it.</p>

  <h2>Film</h2>
  <div id="film"></div>

  <h2>Chapter titles</h2>
  <p class="note">Edit a title, save, then re-render. Leave a title empty to use the
  generated one.</p>
  <div id="chapters"></div>
  <button id="save-titles">Save titles</button>

  <h2>Cards</h2>
  <p class="note">Tick the cards to export. Exported cards go to the export folder inside
  your Cardinal folder.</p>
  <div class="cards" id="cards"></div>
  <p><button id="export">Export selected</button>
     <button class="plain" id="render">Re-render cards and film</button></p>
  <div id="status"></div>
</main>
<script>
const $ = (id) => document.getElementById(id);
let current = null;

function text(tag, value, cls) {
  const node = document.createElement(tag);
  node.textContent = value;
  if (cls) node.className = cls;
  return node;
}

async function post(url, body) {
  const response = await fetch(url, {method: "POST",
    headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  return response.json();
}

function show(data) {
  current = data;
  const film = $("film");
  film.replaceChildren();
  if (data.film && data.film.file && data.films.includes(data.film.file)) {
    const video = document.createElement("video");
    video.controls = true;
    video.src = "/film/" + encodeURIComponent(data.film.file) + "?t=" + Date.now();
    film.append(video);
  } else {
    film.append(text("p", "No documentary yet. Run `cardinal documentary` first.", "note"));
  }
  const chapters = $("chapters");
  chapters.replaceChildren();
  for (const chapter of (data.film ? data.film.chapters : [])) {
    const row = document.createElement("div");
    row.className = "chapter";
    row.append(text("span", "Part " + chapter.part + " (" + chapter.span + ")"));
    const input = document.createElement("input");
    input.value = chapter.title;
    input.dataset.part = chapter.part;
    input.maxLength = 80;
    row.append(input);
    chapters.append(row);
  }
  const cards = $("cards");
  cards.replaceChildren();
  for (const card of data.cards) {
    const box = document.createElement("div");
    box.className = "card";
    const image = document.createElement("img");
    image.src = "/cards/" + encodeURIComponent(card.file) + "?t=" + Date.now();
    image.alt = card.id;
    const label = document.createElement("label");
    const tick = document.createElement("input");
    tick.type = "checkbox";
    tick.checked = card.selected;
    tick.dataset.file = card.file;
    label.append(tick, text("span", card.id.replaceAll("_", " ")));
    box.append(image, label);
    cards.append(box);
  }
  $("status").textContent = data.render.message || "";
}

async function refresh() {
  const response = await fetch("/api/state");
  show(await response.json());
}

$("save-titles").onclick = async () => {
  const titles = {};
  for (const input of document.querySelectorAll("#chapters input")) {
    titles[input.dataset.part] = input.value;
  }
  const result = await post("/api/chapters", {titles});
  $("status").textContent = result.ok ? "Titles saved. Re-render to use them." : result.error;
};

$("export").onclick = async () => {
  const files = [...document.querySelectorAll("#cards input:checked")].map((i) => i.dataset.file);
  const result = await post("/api/export", {cards: files});
  $("status").textContent = result.ok
    ? "Exported " + result.exported + " card(s) to " + result.folder : result.error;
};

$("render").onclick = async () => {
  await post("/api/render", {});
  $("status").textContent = "Rendering...";
  const timer = setInterval(async () => {
    const response = await fetch("/api/state");
    const data = await response.json();
    $("status").textContent = data.render.message;
    if (data.render.state !== "running") {
      clearInterval(timer);
      show(data);
    }
  }, 2000);
};

refresh();
</script>
</body>
</html>
"""
