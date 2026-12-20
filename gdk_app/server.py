"""Loopback HTTP server hosting the Distillfall Conveyor GDK App UI & REST API."""
from __future__ import annotations

import argparse
import http.server
import json
import socketserver
import urllib.parse
from pathlib import Path
from typing import Any

from . import DEFAULT_UI_PORT, GDK_APP_ID, GDK_APP_VERSION
from .conveyor import ConveyorManager, DEFAULT_PRIME_EXTRACT_DIR, DEFAULT_STATE_DIR
from .providers import ConnectionRegistry

UI_HTML_PATH = Path(__file__).resolve().parent / "ui.html"


def make_handler(registry: ConnectionRegistry, manager: ConveyorManager):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                html = UI_HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/health":
                self._send_json(200, {"ok": True, "app": GDK_APP_ID, "version": GDK_APP_VERSION})
                return
            if path == "/api/overview":
                self._send_json(200, {
                    "app": GDK_APP_ID,
                    "version": GDK_APP_VERSION,
                    "prime_daemon": manager.prime_daemon_snapshot(),
                    "connections": registry.list_public(),
                    "jobs": manager.list_jobs(),
                    "exports": manager.list_exports(),
                })
                return
            if path == "/api/connections":
                self._send_json(200, {"connections": registry.list_public()})
                return
            if path == "/api/jobs":
                self._send_json(200, {"jobs": manager.list_jobs()})
                return
            if path == "/api/exports":
                self._send_json(200, {"exports": manager.list_exports()})
                return
            if path == "/api/samples":
                src = (qs.get("source") or ["prime_daemon"])[0]
                lim = min(50, max(1, int((qs.get("limit") or ["8"])[0])))
                self._send_json(200, {"source": src, "rows": manager.sample_rows(src, limit=lim)})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/connections":
                    self._send_json(200, registry.upsert_custom(body))
                    return
                if path == "/api/connections/probe":
                    self._send_json(200, registry.probe(str(body.get("id") or "")))
                    return
                if path == "/api/jobs/start":
                    self._send_json(200, manager.start_job(body))
                    return
                if path == "/api/jobs/stop":
                    ok = manager.stop_job(str(body.get("job_id") or ""))
                    self._send_json(200, {"ok": ok})
                    return
                if path == "/api/export":
                    res = manager.export_student_pack(
                        source=str(body.get("source") or "prime_daemon"),
                        student_target=str(body.get("student_target") or "aleph-a-1b"),
                        max_seq_len=int(body.get("max_seq_len") or 2048),
                        limit_rows=int(body.get("limit_rows") or 5000),
                        max_recovery_calls=int(body.get("max_recovery_calls", 3)),
                        qc_judge_conn_id=str(body.get("qc_judge_conn_id") or ""),
                        min_realism=int(body.get("min_realism") or 3),
                    )
                    self._send_json(200, res)
                    return
                if path == "/api/hf_sync":
                    from .hf_sync import upload_snapshot_to_hf
                    repo_id = str(body.get("repo_id") or "").strip()
                    if not repo_id:
                        raise ValueError("repo_id is required (e.g. 'AlephFunk/distillfall-intellect4-100m')")
                    res = upload_snapshot_to_hf(
                        manager.prime_extract_dir / "shards",
                        manager.state_dir / "hf_snapshot",
                        repo_id=repo_id,
                        private=bool(body.get("private", True)),
                        dry_run=bool(body.get("dry_run", True)),
                    )
                    self._send_json(200, res)
                    return
                self._send_json(404, {"error": "not_found"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

        def do_DELETE(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path.startswith("/api/connections/"):
                cid = urllib.parse.unquote(path.split("/api/connections/", 1)[1])
                ok = registry.delete_custom(cid)
                self._send_json(200 if ok else 404, {"ok": ok})
                return
            self._send_json(404, {"error": "not_found"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=DEFAULT_UI_PORT)
    ap.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    ap.add_argument("--prime-extract-dir", type=Path, default=DEFAULT_PRIME_EXTRACT_DIR)
    args = ap.parse_args()

    if args.host not in ("127.0.0.1", "localhost"):
        raise ValueError("Refusing non-loopback bind; Distillfall GDK App is strictly loopback-only.")

    registry = ConnectionRegistry(args.state_dir / "connections.json")
    manager = ConveyorManager(registry, state_dir=args.state_dir, prime_extract_dir=args.prime_extract_dir)
    handler = make_handler(registry, manager)

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer((args.host, args.port), handler) as httpd:
        print(f"[distillfall-gdk] serving UI at http://{args.host}:{args.port} (state={args.state_dir})", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
