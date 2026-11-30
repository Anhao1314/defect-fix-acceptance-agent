"""Provider retry policy: bounded backoff for provably-unexecuted requests.

FCode's transport doctrine: only an outcome that proves the provider did not
execute the request may be re-sent — otherwise a retry can be a second,
separately billed call. This pins the two narrow exceptions added on top of
the zero-byte rule:

* HTTP 429 / 502 / 503 / 504 (rate limit, gateway, overload) retry with
  bounded exponential backoff + jitter, honoring ``Retry-After``;
* a disconnect before any response byte keeps its single re-send, now with
  backoff.

Everything else — timeouts, partial bodies, bad JSON, every other HTTP
status — stays fail-fast. Retries are capped by
``FCODE_PROVIDER_RETRY_ATTEMPTS`` (1 disables) and recorded on the receipt as
chain-safe integer annotations.
"""

from __future__ import annotations

import email.message
import http.client
import io
import json
import pathlib
import sys
import unittest
import urllib.error
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from flowagent.core.contracts import AgentError  # noqa: E402
from flowagent.providers.openai_compat import (  # noqa: E402
    CompatSettings,
    OpenAICompatProvider,
)


def _price():
    from flowagent.providers.deepseek import PriceSnapshot

    return PriceSnapshot(
        input_microusd_per_mtok=1_000_000,
        output_microusd_per_mtok=2_000_000,
        as_of="2026-11-11",
    )


def _provider(*, stream: bool = False) -> OpenAICompatProvider:
    return OpenAICompatProvider.from_settings(CompatSettings(
        label="compat", api_key_env="X", api_key="sk-test",
        base_url="https://endpoint.example/v1", model="m", price=_price(),
        stream=stream,
    ))


class _Response:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class _SSEResponse:
    """Minimal SSE response: iterating yields the given raw lines."""

    def __init__(self, items: list[dict]) -> None:
        self.lines = [
            ("data: " + json.dumps(item) + "\n\n").encode("utf-8")
            for item in items
        ]

    def __enter__(self) -> "_SSEResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def __iter__(self):
        return iter(self.lines)


def _chat_payload(content: str = "done") -> dict:
    return {
        "id": "chatcmpl-retry",
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }


def _sse_items() -> list[dict]:
    return [
        {"id": "chatcmpl-stream", "choices": [{"delta": {"content": "ok"}}]},
        {"choices": [{"finish_reason": "stop"}]},
        {"usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}},
    ]


def _http_error(code: int, *, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(
        "https://endpoint.example/v1/chat/completions",
        code,
        f"status {code}",
        headers,
        io.BytesIO(b"denied"),
    )


class RetryHarness(unittest.TestCase):
    def _run(self, script: list) -> dict:
        """Dispatch one buffered call through a scripted urlopen.

        Returns ``{"calls": int, "sleeps": [ms...], "result": (message, usage, id)}``.
        """
        queue = list(script)
        calls = 0
        sleeps: list[float] = []

        def fake_urlopen(request, timeout=None):  # noqa: ARG001
            nonlocal calls
            calls += 1
            if not queue:
                raise AssertionError("urlopen called more times than scripted")
            item = queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds * 1_000)

        with mock.patch("urllib.request.urlopen", fake_urlopen), \
                mock.patch("time.sleep", fake_sleep):
            result = _provider().client._post(system="s", user="u")
        return {"calls": calls, "sleeps": sleeps, "result": result}


class BackoffTests(RetryHarness):
    def test_rate_limit_retries_with_growing_backoff(self) -> None:
        run = self._run([_http_error(429), _http_error(429), _Response(_chat_payload())])
        self.assertEqual(run["calls"], 3)
        self.assertEqual(len(run["sleeps"]), 2)
        self.assertGreaterEqual(run["sleeps"][0], 1_000)
        self.assertLessEqual(run["sleeps"][0], 1_250)   # base + jitter cap
        self.assertGreaterEqual(run["sleeps"][1], 2_000)
        self.assertLessEqual(run["sleeps"][1], 2_250)   # 2× base + jitter cap
        usage = run["result"][1]
        self.assertEqual(usage["status_retries"], 2)
        self.assertAlmostEqual(usage["retry_wait_ms"], sum(run["sleeps"]), delta=1.0)

    def test_gateway_status_is_retried(self) -> None:
        for status in (502, 503, 504):
            run = self._run([_http_error(status), _Response(_chat_payload())])
            self.assertEqual(run["calls"], 2, status)
            self.assertEqual(run["result"][1]["status_retries"], 1)

    def test_retry_after_overrides_backoff(self) -> None:
        run = self._run([
            _http_error(429, retry_after="3"), _Response(_chat_payload()),
        ])
        self.assertEqual(run["calls"], 2)
        self.assertGreaterEqual(run["sleeps"][0], 3_000)
        self.assertLessEqual(run["sleeps"][0], 3_250)

    def test_exhaustion_fails_with_original_code(self) -> None:
        with self.assertRaises(AgentError) as ctx:
            self._run([_http_error(429), _http_error(429), _http_error(429)])
        self.assertEqual(ctx.exception.code, "MODEL_CALL_FAILED")
        self.assertIn("HTTP 429", ctx.exception.message)

    def test_attempts_can_be_disabled_by_env(self) -> None:
        with mock.patch.dict("os.environ", {"FCODE_PROVIDER_RETRY_ATTEMPTS": "1"}):
            with self.assertRaises(AgentError) as ctx:
                self._run([_http_error(429)])
        self.assertEqual(ctx.exception.code, "MODEL_CALL_FAILED")
        self.assertIn("HTTP 429", ctx.exception.message)


class FailFastTests(RetryHarness):
    def test_auth_error_is_never_retried(self) -> None:
        with self.assertRaises(AgentError) as ctx:
            self._run([_http_error(401)])
        self.assertEqual(ctx.exception.code, "MODEL_AUTH_FAILED")

    def test_plain_500_is_not_retried(self) -> None:
        # 500 cannot prove the provider did not (partially) process the call.
        with self.assertRaises(AgentError) as ctx:
            self._run([_http_error(500)])
        self.assertEqual(ctx.exception.code, "MODEL_CALL_FAILED")

    def test_bad_request_is_not_retried(self) -> None:
        with self.assertRaises(AgentError) as ctx:
            self._run([_http_error(400)])
        self.assertEqual(ctx.exception.code, "MODEL_CALL_FAILED")

    def test_timeout_is_an_unknown_outcome_not_a_retry(self) -> None:
        timeout = urllib.error.URLError(TimeoutError("timed out"))
        with self.assertRaises(AgentError) as ctx:
            self._run([timeout])
        self.assertEqual(ctx.exception.code, "MODEL_CALL_FAILED")


class ZeroByteTests(RetryHarness):
    def test_zero_byte_disconnect_retries_once_with_backoff(self) -> None:
        run = self._run([http.client.RemoteDisconnected("closed"), _Response(_chat_payload())])
        self.assertEqual(run["calls"], 2)
        self.assertEqual(len(run["sleeps"]), 1)
        self.assertGreaterEqual(run["sleeps"][0], 1_000)
        usage = run["result"][1]
        self.assertEqual(usage["transport_retries"], 1)
        self.assertAlmostEqual(usage["retry_wait_ms"], sum(run["sleeps"]), delta=1.0)

    def test_second_zero_byte_disconnect_fails_closed(self) -> None:
        with self.assertRaises(AgentError):
            self._run([
                http.client.RemoteDisconnected("closed"),
                http.client.RemoteDisconnected("closed"),
            ])


class StreamRetryTests(unittest.TestCase):
    def _run_stream(self, script: list) -> dict:
        queue = list(script)
        calls = 0
        sleeps: list[float] = []

        def fake_urlopen(request, timeout=None):  # noqa: ARG001
            nonlocal calls
            calls += 1
            item = queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds * 1_000)

        with mock.patch("urllib.request.urlopen", fake_urlopen), \
                mock.patch("time.sleep", fake_sleep):
            result = _provider(stream=True).client._post(system="s", user="u")
        return {"calls": calls, "sleeps": sleeps, "result": result}

    def test_stream_retries_rate_limit_before_any_delta(self) -> None:
        run = self._run_stream([_http_error(429), _SSEResponse(_sse_items())])
        self.assertEqual(run["calls"], 2)
        self.assertEqual(len(run["sleeps"]), 1)
        usage = run["result"][1]
        self.assertEqual(usage["status_retries"], 1)
        self.assertTrue(usage["stream"])

    def test_stream_auth_error_is_never_retried(self) -> None:
        with self.assertRaises(AgentError) as ctx:
            self._run_stream([_http_error(401)])
        self.assertEqual(ctx.exception.code, "MODEL_AUTH_FAILED")

    def test_stream_zero_byte_disconnect_retries_once(self) -> None:
        run = self._run_stream([
            http.client.RemoteDisconnected("closed"), _SSEResponse(_sse_items()),
        ])
        self.assertEqual(run["calls"], 2)
        self.assertEqual(run["result"][1]["transport_retries"], 1)


class AnnotationContractTests(unittest.TestCase):
    def test_annotations_are_chain_safe_integers(self) -> None:
        # usage annotations must stay ints: the receipt rides the hash chain.
        run = RetryHarness()._run([_http_error(429), _Response(_chat_payload())])
        for key in ("status_retries", "retry_wait_ms"):
            value = run["result"][1].get(key)
            self.assertIsInstance(value, int, key)
            self.assertGreaterEqual(value, 0)


if __name__ == "__main__":
    unittest.main()
