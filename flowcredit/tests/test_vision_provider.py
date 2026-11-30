"""Vision provider: image content parts, typed answers, integer cost.

The main model stays text-only; these tests pin the separate vision wire:
one ``image_url`` part, a strict JSON answer, and a price that is always
declared by the host. A missing price is a refusal, never a free call.
"""

from __future__ import annotations

import http.server
import json
import pathlib
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from flowagent.core.contracts import AgentError  # noqa: E402
from flowagent.providers.openai_compat import (  # noqa: E402
    CompatClient,
    CompatSettings,
    PriceSnapshot,
)
from flowagent.providers.vision import (  # noqa: E402
    VisionClient,
    VisionSettings,
    load_vision_settings,
    tiny_png,
    vision_as_env,
)


class _VisionHandler(http.server.BaseHTTPRequestHandler):
    response: dict = {}
    seen: dict = {}

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).seen = body
        payload = {
            "id": "chatcmpl-vision",
            "choices": [{"message": {"content": json.dumps(type(self).response)}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 8, "total_tokens": 128},
        }
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # noqa: N802 — quiet
        pass


def _price() -> PriceSnapshot:
    return PriceSnapshot(1_000_000, 2_000_000, "2026-11-30")


def _settings(port: int) -> VisionSettings:
    return VisionSettings(compat=CompatSettings(
        label="vision", api_key_env="X", api_key="",
        base_url=f"http://127.0.0.1:{port}/v1", model="fake-vl", price=_price(),
    ))


class _Stub:
    def __enter__(self):
        _VisionHandler.response = {
            "summary": "纯色红图",
            "answers": [{"index": 1, "answer": "yes", "confidence": 91}],
        }
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _VisionHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self.server.server_port

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()


class WireTests(unittest.TestCase):
    def test_plain_text_body_is_unchanged(self) -> None:
        client = CompatClient(
            label="vision", api_key="", base_url="http://127.0.0.1:1/v1",
            model="m", timeout=5, max_completion_tokens=64, require_https=False,
        )
        body = client._build_body(
            "s", "u", tools=None, tool_choice=None, max_completion_tokens=None,
            reasoning_effort=None, json_mode=True, stream=False,
        )
        self.assertEqual(body["messages"][1]["content"], "u")

    def test_images_become_openai_content_parts(self) -> None:
        client = CompatClient(
            label="vision", api_key="", base_url="http://127.0.0.1:1/v1",
            model="m", timeout=5, max_completion_tokens=64, require_https=False,
        )
        images = [{
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"},
        }]
        body = client._build_body(
            "s", "u", tools=None, tool_choice=None, max_completion_tokens=None,
            reasoning_effort=None, json_mode=True, stream=False, images=images,
        )
        content = body["messages"][1]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "u"})
        self.assertEqual(content[1]["type"], "image_url")
        self.assertEqual(content[1]["image_url"]["detail"], "high")

    def test_tiny_png_is_a_valid_png(self) -> None:
        data = tiny_png()
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        from flowagent.providers.vision import image_dimensions

        self.assertEqual(image_dimensions(data, ".png"), (64, 64))


class InspectTests(unittest.TestCase):
    def test_typed_answers_and_integer_cost(self) -> None:
        with _Stub() as port:
            result = VisionClient(_settings(port)).inspect(
                tiny_png(), "image/png",
                questions=["是红色吗"], kind="yes_no",
            )
        self.assertEqual(result["summary"], "纯色红图")
        self.assertEqual(result["answers"][0]["answer"], "yes")
        self.assertEqual(result["answers"][0]["matched"], True)
        self.assertEqual(result["usage"]["cost_microusd"], 136)
        self.assertIsInstance(result["usage"]["cost_microusd"], int)
        self.assertTrue(result["request_sha256"])

    def test_request_carries_one_image_and_json_mode(self) -> None:
        with _Stub() as port:
            VisionClient(_settings(port)).inspect(
                tiny_png(), "image/png", questions=["q"], kind="free",
            )
            seen = dict(_VisionHandler.seen)
        content = seen["messages"][1]["content"]
        self.assertEqual([part["type"] for part in content], ["text", "image_url"])
        self.assertIn("data:image/png;base64,", content[1]["image_url"]["url"])
        self.assertEqual(seen["response_format"], {"type": "json_object"})
        self.assertEqual(seen["model"], "fake-vl")

    def test_invalid_json_is_refused(self) -> None:
        with _Stub() as port:
            _VisionHandler.response = {"answers": "not-a-list"}
            client = VisionClient(_settings(port))
            with mock.patch.object(
                client.client, "_post",
                return_value=({"content": "no json here"}, {}, "r1"),
            ):
                with self.assertRaises(AgentError) as ctx:
                    client.inspect(tiny_png(), "image/png", questions=["q"])
        self.assertEqual(ctx.exception.code, "VISION_RESPONSE_INVALID")

    def test_fenced_json_is_accepted(self) -> None:
        with _Stub() as port:
            client = VisionClient(_settings(port))
            fenced = '```json\n{"summary":"ok","answers":[{"index":1,"answer":"x"}]}\n```'
            with mock.patch.object(
                client.client, "_post",
                return_value=({"content": fenced}, {}, "r1"),
            ):
                result = client.inspect(tiny_png(), "image/png", questions=["q"])
        self.assertEqual(result["summary"], "ok")
        self.assertEqual(result["answers"][0]["answer"], "x")

    def test_result_contains_no_floats(self) -> None:
        with _Stub() as port:
            result = VisionClient(_settings(port)).inspect(
                tiny_png(), "image/png", questions=["q"],
            )

        def walk(value):
            if isinstance(value, float):
                raise AssertionError(f"float in result: {value}")
            if isinstance(value, dict):
                for item in value.values():
                    walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)

        walk(result)


class SettingsTests(unittest.TestCase):
    def _env(self, **overrides) -> dict[str, str]:
        env = {
            "FCODE_VISION_BASE_URL": "https://vision.example/v1",
            "FCODE_VISION_MODEL": "vl-1",
            "FCODE_VISION_INPUT_PRICE_MICROUSD_PER_MTOK": "1000000",
            "FCODE_VISION_OUTPUT_PRICE_MICROUSD_PER_MTOK": "2000000",
            "FCODE_VISION_PRICE_AS_OF": "2026-11-30",
        }
        env.update(overrides)
        return env

    def test_https_settings_resolve(self) -> None:
        settings = load_vision_settings(env=self._env())
        self.assertEqual(settings.model, "vl-1")
        self.assertEqual(settings.price.input_microusd_per_mtok, 1_000_000)
        self.assertEqual(settings.max_image_bytes, 10 * 1024 * 1024)

    def test_loopback_http_is_allowed(self) -> None:
        settings = load_vision_settings(env=self._env(
            FCODE_VISION_BASE_URL="http://127.0.0.1:8799/v1",
        ))
        self.assertEqual(settings.base_url, "http://127.0.0.1:8799/v1")

    def test_public_http_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            load_vision_settings(env=self._env(
                FCODE_VISION_BASE_URL="http://vision.example/v1",
            ))

    def test_prices_are_required(self) -> None:
        env = self._env()
        env.pop("FCODE_VISION_INPUT_PRICE_MICROUSD_PER_MTOK")
        with self.assertRaises(ValueError):
            load_vision_settings(env=env)

    def test_settings_map_to_env_names(self) -> None:
        mapped = vision_as_env({
            "base_url": "https://vision.example/v1",
            "model": "vl-1",
            "api_key": "secret",
            "input_price_microusd_per_mtok": 1,
            "output_price_microusd_per_mtok": 2,
            "price_as_of": "x",
        })
        self.assertEqual(mapped["FCODE_VISION_BASE_URL"], "https://vision.example/v1")
        self.assertEqual(mapped["FCODE_VISION_MODEL"], "vl-1")
        self.assertEqual(mapped["FCODE_VISION_API_KEY"], "secret")


if __name__ == "__main__":
    unittest.main()
