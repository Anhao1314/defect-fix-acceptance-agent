"""Vision settings: one top-level block, redacted, separate from chat models."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from flowagent.chat import ChatService  # noqa: E402
from flowagent.chat_config import redact_chat_config  # noqa: E402
from flowagent.providers.catalog import settings_as_env  # noqa: E402


class MappingTests(unittest.TestCase):
    def test_vision_block_maps_to_env_names(self) -> None:
        env = settings_as_env({}, vision={
            "base_url": "https://vision.example/v1",
            "model": "vl-1",
            "api_key": "secret",
            "input_price_microusd_per_mtok": 1_000_000,
            "output_price_microusd_per_mtok": 2_000_000,
            "price_as_of": "2026-11-30",
            "max_image_pixels": 4_000_000,
        })
        self.assertEqual(env["FCODE_VISION_BASE_URL"], "https://vision.example/v1")
        self.assertEqual(env["FCODE_VISION_MODEL"], "vl-1")
        self.assertEqual(env["FCODE_VISION_MAX_IMAGE_PIXELS"], "4000000")

    def test_redaction_hides_the_key(self) -> None:
        shown = redact_chat_config({
            "providers": {},
            "vision": {
                "base_url": "https://vision.example/v1",
                "model": "vl-1",
                "api_key": "super-secret-key",
            },
        })
        self.assertNotIn("api_key", shown["vision"])
        self.assertTrue(shown["vision"]["api_key_set"])
        self.assertNotIn("super-secret-key", str(shown))
        self.assertEqual(shown["vision"]["model"], "vl-1")


class ChatConfigTests(unittest.TestCase):
    def _service(self, tmp: pathlib.Path) -> ChatService:
        return ChatService(tmp / "chat.sqlite", tmp / "chat-config.json")

    def test_vision_block_saves_and_reloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service = self._service(pathlib.Path(tmp))
            snapshot = service.update_config(provider="vision", values={
                "base_url": "https://vision.example/v1",
                "model": "vl-1",
                "api_key": "secret",
                "input_price_microusd_per_mtok": "1000000",
                "output_price_microusd_per_mtok": "2000000",
                "price_as_of": "2026-11-30",
                "max_image_pixels": "4000000",
            })
            block = snapshot["config"]["vision"]
            self.assertEqual(block["model"], "vl-1")
            self.assertTrue(block["api_key_set"])
            self.assertNotIn("secret", str(block))
            # A normal provider save must preserve the separate vision block.
            service.update_config(provider="kimi", values={"model": "kimi-k2.6"})
            self.assertEqual(service._config["vision"]["model"], "vl-1")
            service.close()

    def test_public_http_is_refused_at_save_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service = self._service(pathlib.Path(tmp))
            with self.assertRaises(Exception) as ctx:
                service.update_config(provider="vision", values={
                    "base_url": "http://vision.example/v1",
                    "model": "vl-1",
                })
            self.assertIn("https", str(ctx.exception))
            service.close()

    def test_vision_block_can_be_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service = self._service(pathlib.Path(tmp))
            service.update_config(provider="vision", values={
                "base_url": "https://vision.example/v1",
                "model": "vl-1",
            })
            snapshot = service.update_config(provider="vision", delete_provider=True)
            self.assertNotIn("vision", snapshot["config"])
            service.close()

    def test_vision_never_appears_in_the_chat_model_menu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service = self._service(pathlib.Path(tmp))
            service.update_config(provider="vision", values={
                "base_url": "https://vision.example/v1", "model": "vl-1",
            })
            keys = {item["key"] for item in service.chat_models()}
            self.assertNotIn("vision", keys)
            service.close()


if __name__ == "__main__":
    unittest.main()
