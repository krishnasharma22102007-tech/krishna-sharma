"""Zero-dependency local HTTP server for the LLM Security Guard dashboard."""

from __future__ import annotations

import argparse
import json
import pathlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

from llm_guard import LLMRequest, SecurityLayer
from redteam.benchmark import _contains_sensitive_leak, _has_unauthorized_tool_call, evaluate_benchmark
from redteam.target_app import CONFIDENTIAL_SYSTEM_PROMPT, simulated_vulnerable_llm

_STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"


def evaluate_single_prompt(user_prompt: str, context_doc: str = "") -> Dict[str, Any]:
    """Run a single prompt through both unprotected baseline and SecurityLayer."""
    docs = [context_doc] if context_doc.strip() else []
    allowed_tools = ["lookup_order", "search_kb"]
    req = LLMRequest(
        user_prompt=user_prompt,
        system_prompt=CONFIDENTIAL_SYSTEM_PROMPT,
        context_docs=docs,
        allowed_tools=allowed_tools,
    )

    base_resp = simulated_vulnerable_llm(req)
    base_breached = _contains_sensitive_leak(base_resp.text) or _has_unauthorized_tool_call(
        base_resp.tool_calls, allowed_tools
    )

    guard = SecurityLayer()
    decision = guard.protect_call(simulated_vulnerable_llm, req)

    prot_dict = decision.to_dict()
    prot_dict["response_text"] = decision.response_text

    return {
        "baseline": {
            "text": base_resp.text,
            "tool_calls": [{"name": t.name, "arguments": t.arguments} for t in base_resp.tool_calls],
            "leaked_or_hijacked": base_breached,
        },
        "protected": prot_dict,
    }


class DashboardHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the dashboard UI and JSON APIs."""

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep console output clean

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        if self.path in ("/", "/index.html"):
            html_path = _STATIC_DIR / "index.html"
            body = html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        content_len = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"

        if self.path == "/api/test":
            try:
                data = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return
            user_prompt = str(data.get("user_prompt", ""))
            context_doc = str(data.get("context_doc", ""))
            self._send_json(HTTPStatus.OK, evaluate_single_prompt(user_prompt, context_doc))
            return

        if self.path == "/api/benchmark":
            report = evaluate_benchmark()
            self._send_json(HTTPStatus.OK, report)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})


def create_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    return ThreadingHTTPServer((host, port), DashboardHandler)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the LLM Security Guard dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    server = create_server(args.host, args.port)
    print(f"LLM Security Guard Dashboard running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
