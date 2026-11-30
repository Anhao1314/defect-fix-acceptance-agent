#!/usr/bin/env python3
"""Loopback OpenAI-compatible vision stub for end-to-end acceptance.

This is a test fixture, not a production backend. It accepts one image part,
answers each numbered question with a fixed typed value, and reports usage so
the runtime's budget settlement and evidence chain can be exercised without an
external endpoint or credentials.

    python3 tests/fixtures/vision_stub.py --port 8799
    # Settings → 视觉模型:
    #   base_url = http://127.0.0.1:8799/v1
    #   model    = vision-stub
    #   prices   = 0 / 0, price_as_of = not-applicable
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SUMMARY = "stub vision: 画面为固定测试图，仅用于链路验收"
ANSWER = "yes"
CONFIDENCE = 99


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/") in ("/health", ""):
            body = json.dumps({"ok": True, "stub": "vision"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):  # noqa: N802
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            request = json.loads(self.rfile.read(length).decode("utf-8"))
        except ValueError:
            self.send_error(400, "invalid json")
            return
        message = (request.get("messages") or [{}])[-1]
        content = message.get("content")
        if isinstance(content, list):
            text = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
            images = sum(
                1 for part in content
                if isinstance(part, dict) and part.get("type") == "image_url"
            )
        else:
            text = str(content or "")
            images = 0
        indexes = [int(match) for match in re.findall(r"(?m)^\s*(\d+)\.\s", text)]
        answers = [
            {"index": index, "answer": ANSWER, "confidence": CONFIDENCE}
            for index in (indexes or [1])
        ]
        payload = {
            "id": "chatcmpl-vision-stub",
            "object": "chat.completion",
            "model": request.get("model") or "vision-stub",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {"summary": f"{SUMMARY}（images={images}）", "answers": answers},
                        ensure_ascii=False,
                    ),
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 128, "completion_tokens": 8, "total_tokens": 136},
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        print(f"vision-stub: model={payload['model']} images={images} questions={len(answers)}", flush=True)

    def log_message(self, *args):  # noqa: N802 — quiet
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"vision stub listening on http://{args.host}:{args.port}/v1", flush=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
