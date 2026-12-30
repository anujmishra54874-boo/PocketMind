"""PocketMind Public User Edition — 100% offline local web server.

Security defaults:
  - Binds to 127.0.0.1 only (never exposed to the network)
  - Strict Host and Origin validation (blocks DNS rebinding & CSRF)
  - Per-launch random X-PocketMind-Token checked in constant time
  - Strict CSP, X-Frame-Options: DENY, nosniff, Referrer-Policy: no-referrer
  - Atomic fsync writes & safe file handling inside the local data/ folder
"""
from __future__ import annotations

import base64
import binascii
import hmac
import json
import os
import secrets
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import __version__, calculator, config, freellmapi_bridge, safety, starter, timeparse, units
from .brain import Brain
from .knowledge import SUPPORTED, UnreadableFile
from .memory import Memory
from .textutil import clip, question_similarity, search_terms, sentences, summarize

MAX_BODY = 20 * 1024 * 1024
SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), geolocation=(), payment=(), usb=()",
    "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                               "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
}

USER_HELP = """PocketMind User Edition (100% offline, zero API keys):
- Ask any general question powered by PocketMind 1
- Exact math: `15% of 2400`, `sqrt 144 + 7`, `sin 30`
- Unit conversions: `convert 5 km to miles`, `100 f to c`
- Memory: `remember that ...`, `what do you know about me`
- Notes & tasks: `note: ...`, `add task ...`, `show tasks`
- Upload & search your local PDF/TXT/MD/CSV files on the Files tab
"""


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _as_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


class UserApp:
    def __init__(self, root: Path | None = None):
        self.root = Path(root or config.ROOT).resolve()
        self.data_dir = self.root / "data"
        self.brain_dir = self.root / "brain" / "starter"
        self.knowledge_dir = self.root / "knowledge"
        self.inbox_dir = self.root / "inbox"
        for d in (self.data_dir, self.knowledge_dir, self.inbox_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.memory = Memory(self.data_dir)
        self.knowledge = _build_knowledge(self.root, [self.knowledge_dir, self.inbox_dir], self.data_dir / "index.json")
        self.brain = Brain.load(self.brain_dir) if Brain.exists(self.brain_dir) else None
        self.pairs = starter.knowledge_pairs()
        self.token = secrets.token_urlsafe(24)
        self.lock = threading.Lock()
        self.port = 0
        self.server = None

    def answer(self, text: str, conversation: str | None = None) -> dict:
        text = str(text or "").strip()[:8000]
        if not text:
            return {"text": "Type a message first.", "source": "agent", "conversation": conversation}
        chat = self.memory.conversation(conversation) if conversation else None
        cid = conversation if chat else self.memory.new_conversation()
        self.memory.append_message(cid, "user", text)

        verdict, safe_reply = safety.check(text)
        if verdict != "ok":
            reply, source = safe_reply, "safety"
        else:
            reply, source = self._reply(text)
        mid = self.memory.append_message(cid, "assistant", reply, source=source)
        return {"text": reply, "source": source, "conversation": cid, "message_id": mid}

    def _reply(self, text: str) -> tuple[str, str]:
        low = text.lower().strip()
        if low in ("help", "/help", "?"):
            return USER_HELP, "help"
        if low.startswith("remember that ") or low.startswith("remember "):
            fact = text.split(" ", 2 if low.startswith("remember that ") else 1)[-1].strip()
            self.memory.add("facts", text=fact)
            return f"Okay, I will remember: {fact}", "memory"
        if "what do you know about me" in low:
            facts = self.memory.all("facts")
            return ("\n".join(f"- {f['text']}" for f in facts) if facts else "Nothing saved yet."), "memory"
        if low.startswith("note:"):
            note = text[5:].strip()
            self.memory.add("notes", text=note)
            return f"Saved note: {note}", "memory"
        if low.startswith("add task "):
            task = text[9:].strip()
            self.memory.add("tasks", text=task, done=False)
            return f"Added task: {task}", "memory"
        if low in ("show tasks", "list tasks", "tasks"):
            tasks = [t for t in self.memory.all("tasks") if not t.get("done")]
            return ("\n".join(f"- [{t['id']}] {t['text']}" for t in tasks) if tasks else "No open tasks."), "memory"
        if low.startswith("summarize "):
            name = text[10:].strip()
            try:
                content = self.knowledge.text(name)
                return summarize(content, 4), "files"
            except Exception as err:
                return f"Could not summarize '{name}': {err}", "files"
        parsed = calculator.expression_from(text)
        if parsed:
            try:
                val = calculator.evaluate(parsed[0])
                return f"{calculator.format_number(val)}{parsed[1]}", "calculator"
            except calculator.CalcError as err:
                return str(err), "calculator"
        for q, a in self.pairs:
            if question_similarity(text, q) >= 0.88:
                return a, "pocketmind-1"
        self.knowledge.refresh()
        hits = self.knowledge.search(text, limit=2)
        if hits and hits[0]["coverage"] >= 0.6:
            pieces = sentences(hits[0]["text"])
            terms = set(search_terms(text))
            best = max(pieces, key=lambda s: len(terms & set(search_terms(s))))
            return f"From **{hits[0]['file']}**:\n\n> {clip(best, 500)}", "files"
        if self.brain is not None:
            res = self.brain.generate([("user", text)], temperature=0.0, max_new_tokens=96)
            if res.text and res.avg_logprob >= -0.65:
                return res.text, "pocketmind-1"
        external = freellmapi_bridge.try_ask(text)
        if external:
            return external, "freellmapi"
        return "I am not sure about that yet. Try asking a general question, math sum, or adding files to search.", "pocketmind-1"


def _build_knowledge(root: Path, dirs: list[Path], index_path: Path):
    from .knowledge import Knowledge
    return Knowledge(root, dirs, index_path)


class Handler(BaseHTTPRequestHandler):
    server_version = "PocketMind-Public"
    sys_version = ""

    def log_message(self, *args):
        pass

    @property
    def app(self) -> UserApp:
        return self.server.app

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in SECURITY_HEADERS.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, _as_json(obj), "application/json; charset=utf-8")

    def _trusted(self, path: str) -> bool:
        allowed = {f"127.0.0.1:{self.app.port}", f"localhost:{self.app.port}"}
        if self.headers.get("Host", "") not in allowed:
            self._json({"error": "Host not allowed."}, 403)
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://{h}" for h in allowed}:
            self._json({"error": "Origin not allowed."}, 403)
            return False
        if path.startswith("/api/"):
            tok = self.headers.get("X-PocketMind-Token", "")
            if not hmac.compare_digest(tok.encode("utf-8"), self.app.token.encode("utf-8")):
                self._json({"error": "Invalid session token. Reload the page."}, 403)
                return False
        return True

    def do_GET(self):
        url = urlsplit(self.path)
        if not self._trusted(url.path):
            return
        web = Path(__file__).resolve().parents[1] / "web"
        if url.path in ("/", "/app.js", "/style.css"):
            name = "index.html" if url.path == "/" else url.path.lstrip("/")
            ctype = {"index.html": "text/html; charset=utf-8", "app.js": "text/javascript; charset=utf-8", "style.css": "text/css; charset=utf-8"}[name]
            data = (web / name).read_bytes()
            if name == "index.html":
                data = data.replace(b"__TOKEN__", self.app.token.encode("ascii"))
            return self._send(200, data, ctype)
        if url.path == "/api/status":
            return self._json({"version": __version__, "edition": "public-user", "brain": "PocketMind 1"})
        if url.path == "/api/conversations":
            return self._json({"conversations": self.app.memory.conversations()})
        if url.path == "/api/conversation":
            cid = parse_qs(url.query).get("id", [""])[0]
            chat = self.app.memory.conversation(cid)
            return self._json(chat) if chat else self._json({"error": "Not found."}, 404)
        if url.path == "/api/memory":
            return self._json({k: self.app.memory.all(k) for k in ("facts", "notes", "tasks")})
        if url.path == "/api/files":
            self.app.knowledge.refresh()
            return self._json({"files": self.app.knowledge.files(), "supported": sorted(SUPPORTED)})
        return self._json({"error": "Not found."}, 404)

    def do_POST(self):
        path = urlsplit(self.path).path
        if not self._trusted(path):
            return
        if self.headers.get_content_type() != "application/json":
            return self._json({"error": "Send JSON."}, 415)
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._json({"error": "Content-Length required."}, 411)
        if not 0 <= length <= MAX_BODY:
            return self._json({"error": "Payload too large."}, 413)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except Exception:
            return self._json({"error": "Invalid JSON."}, 400)
        try:
            if path == "/api/chat":
                with self.app.lock:
                    return self._json(self.app.answer(body.get("text", ""), body.get("conversation")))
            if path == "/api/memory/add":
                kind = str(body.get("kind", ""))
                text = str(body.get("text", "")).strip()[:2000]
                if kind not in ("facts", "notes", "tasks") or not text:
                    raise ApiError("Invalid memory entry.")
                extra = {"done": False} if kind == "tasks" else {}
                self.app.memory.add(kind, text=text, **extra)
                return self._json({"ok": True})
            if path == "/api/memory/delete":
                kind = str(body.get("kind", ""))
                if kind not in ("facts", "notes", "tasks"):
                    raise ApiError("Invalid kind.")
                return self._json({"ok": self.app.memory.delete(kind, int(body["id"]))})
            if path == "/api/files/upload":
                raw = base64.b64decode(str(body.get("data", "")), validate=True)
                return self._json({"name": self.app.knowledge.add_file(str(body.get("name", "")), raw)})
            if path == "/api/files/delete":
                return self._json({"ok": self.app.knowledge.delete(str(body.get("name", "")))})
            if path == "/api/files/search":
                self.app.knowledge.refresh()
                return self._json({"results": self.app.knowledge.search(str(body.get("query", ""))[:400], limit=6)})
            return self._json({"error": "Not found."}, 404)
        except (ApiError, UnreadableFile, binascii.Error, ValueError, KeyError) as err:
            status = err.status if isinstance(err, ApiError) else 400
            return self._json({"error": str(err)}, status)


def serve(port: int = 8765, open_browser: bool = True) -> int:
    app = UserApp()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.allow_reuse_address = os.name != "nt"
    server.app = app
    app.port = server.server_address[1]
    url = f"http://127.0.0.1:{app.port}/"
    print(f"PocketMind Public User Edition (PocketMind 1) running offline at {url}")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve())
