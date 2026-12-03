"""Lightweight standard-library HTTP server for the Memory Agent Observatory dashboard."""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

try:
    from .data_loader import DashboardDataLoader
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_loader import DashboardDataLoader


DASHBOARD_DIR = Path(__file__).resolve().parent
STATIC_DIR = DASHBOARD_DIR / "static"
DEFAULT_RESULTS_DIR = DASHBOARD_DIR.parent / "results"


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving static assets and read-only JSON analytics endpoints."""

    server_version = "MemoryObservatory/1.0"

    @property
    def loader(self) -> DashboardDataLoader:
        return self.server.loader  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-asset logging unless an error occurs.
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(format, *args)

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        mime, _ = mimetypes.guess_type(str(path))
        if path.suffix == ".js":
            mime = "application/javascript"
        elif path.suffix == ".css":
            mime = "text/css"
        elif path.suffix == ".html":
            mime = "text/html"
        content = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)

        try:
            if path == "/" or path == "/index.html":
                self._send_file(STATIC_DIR / "index.html")
                return

            if path.startswith("/static/"):
                rel_name = path[len("/static/"):]
                target = (STATIC_DIR / rel_name).resolve()
                try:
                    target.relative_to(STATIC_DIR.resolve())
                except ValueError:
                    self._send_json({"error": "Forbidden path"}, HTTPStatus.FORBIDDEN)
                    return
                self._send_file(target)
                return

            if path == "/api/health":
                self._send_json({"ok": True, "results_dir": str(self.loader.results_dir)})
                return

            if path == "/api/experiments":
                self._send_json(self.loader.list_experiments())
                return

            if path == "/api/gsm8k":
                self._send_json(self.loader.load_gsm8k())
                return

            if path == "/api/extensions":
                self._send_json(self.loader.load_extensions())
                return

            if path == "/api/strong-consolidator":
                self._send_json(self.loader.load_strong_consolidator())
                return

            if path.startswith("/api/alfworld/"):
                parts = [p for p in path[len("/api/alfworld/"):].split("/") if p]
                if len(parts) != 2:
                    self._send_json({"error": "Invalid alfworld endpoint"}, HTTPStatus.NOT_FOUND)
                    return
                exp_id, action = parts
                if action == "overview":
                    self._send_json(self.loader.load_alfworld_overview(exp_id))
                    return
                if action == "memory":
                    cfg = (query.get("config") or ["full_memory"])[0]
                    self._send_json(self.loader.load_memory_and_consolidation(exp_id, cfg))
                    return
                if action == "stages":
                    cfg = (query.get("config") or ["full_memory"])[0]
                    self._send_json(self.loader.load_stage_costs(exp_id, cfg))
                    return
                if action == "episodes":
                    self._send_json(self.loader.list_episodes(exp_id))
                    return
                if action == "replay":
                    task_id = (query.get("task_id") or [""])[0]
                    if not task_id:
                        self._send_json({"error": "Missing task_id query parameter"}, HTTPStatus.BAD_REQUEST)
                        return
                    left_cfg = (query.get("left") or ["no_demo"])[0]
                    right_cfg = (query.get("right") or ["full_memory"])[0]
                    phase = (query.get("phase") or [None])[0]
                    self._send_json(
                        self.loader.load_episode_replay(exp_id, task_id, left_cfg, right_cfg, phase)
                    )
                    return

            self._send_json({"error": f"Unknown route: {path}"}, HTTPStatus.NOT_FOUND)

        except FileNotFoundError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": f"Internal error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
) -> ThreadingHTTPServer:
    loader = DashboardDataLoader(Path(results_dir))
    httpd = ThreadingHTTPServer((host, port), DashboardRequestHandler)
    httpd.loader = loader  # type: ignore[attr-defined]
    return httpd


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Memory Agent Observatory dashboard server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--results-dir",
        default=str(DEFAULT_RESULTS_DIR),
        help="Path to experiment results directory",
    )
    args = parser.parse_args()

    httpd = create_server(host=args.host, port=args.port, results_dir=Path(args.results_dir))
    actual_port = httpd.server_address[1]
    print(f"Memory Agent Observatory running at http://{args.host}:{actual_port}")
    print(f"Scanning results (read-only): {Path(args.results_dir).resolve()}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
