"""Prompt assets are versioned, byte-snapshotted and indexed.

A prompt change is a behaviour change: it must bump the profile version, update
this file's golden constants in the same commit, and be reflected in
``docs/prompt-catalog.md``. This is the non-finance counterpart of the finance
SFT golden hash in ``test_domain_prompt.py``.
"""

from __future__ import annotations

import hashlib
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from flowagent.chat import CHAT_SYSTEM_PROMPT  # noqa: E402
from flowagent.providers.prompt import PROMPT_PROFILES  # noqa: E402

#: key -> (version, utf-8 byte length, sha256)
EXPECTED = {
    "finance": (
        "fcode.prompt/v10", 726,
        "ec0ba6d412b34fbb60682a0bd07bb8d4d233e3b0b728863a1f1cdc5b69693408",
    ),
    "general": (
        "fcode.prompt/general-v13", 3811,
        "df04bf21e8a4684b3fc2ae6b813d97d0505988f5b4e3163aa9a5e43ce700f0dc",
    ),
    "general-fast": (
        "fcode.prompt/general-fast-v6", 4457,
        "aed5194938094582ec70e8fe277d58b320d6757c9ee690730946844c33750a33",
    ),
    "general-fast-native": (
        "fcode.prompt/general-fast-native-v6", 4515,
        "99c99dae74cd5563689a2600ecec5f666137f8ab0331231c97624afe8a32d545",
    ),
    "motion-render": (
        "fcode.prompt/motion-render-v13", 3291,
        "21794b3360f47fa5e3ce163b87595e1ee6edfa82510cd5b854a85fa4f1dec98a",
    ),
    "capability-motion": (
        "fcode.prompt/capability-motion-v6", 2651,
        "192a68431f2388bd59c42a499ef0ccbcdb01cf584e6aaf0e2ed788ca36a81ee5",
    ),
}

CHAT_SHA256 = "2aaa4a5edc0f8d3e5f9b3778a245332618bdcb330d1da491837fa2fd4bb74d3b"
CHAT_BYTES = 1404


class PromptSnapshotTests(unittest.TestCase):
    def test_profile_versions_and_bytes_are_pinned(self) -> None:
        self.assertEqual(set(PROMPT_PROFILES), set(EXPECTED))
        for key, (version, size, digest) in EXPECTED.items():
            profile = PROMPT_PROFILES[key]
            data = profile.system.encode("utf-8")
            self.assertEqual(profile.version, version, key)
            self.assertEqual(len(data), size, key)
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest, key)

    def test_chat_prompt_bytes_are_pinned(self) -> None:
        data = CHAT_SYSTEM_PROMPT.encode("utf-8")
        self.assertEqual(len(data), CHAT_BYTES)
        self.assertEqual(hashlib.sha256(data).hexdigest(), CHAT_SHA256)

    def test_catalog_lists_every_profile(self) -> None:
        catalog = (ROOT / "docs" / "prompt-catalog.md").read_text(encoding="utf-8")
        for key, (version, _, _) in EXPECTED.items():
            self.assertIn(f"`{key}`", catalog)
            self.assertIn(version, catalog)

    def test_general_contract_no_longer_calls_additions_fatal(self) -> None:
        system = PROMPT_PROFILES["general"].system
        self.assertNotIn("不要使用 additions", system)
        self.assertIn("部分接受", system)
        self.assertIn("additions", system)

    def test_chat_contract_matches_approval_tools(self) -> None:
        self.assertNotIn("不能写文件", CHAT_SYSTEM_PROMPT)
        self.assertIn("审批", CHAT_SYSTEM_PROMPT)
        self.assertIn("写文件", CHAT_SYSTEM_PROMPT)
        self.assertIn("执行提案", CHAT_SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()