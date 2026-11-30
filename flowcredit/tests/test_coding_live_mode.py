"""W0 live mode: the coding benchmark can drive a real provider, honestly.

Offline-scripted stays the default and the evaluator-correctness contract is
unchanged. Live mode adds: an explicit provider requirement, a larger round
envelope with the production open-mode planner, a conservative per-task
budget, an honest ``LIVE_MODEL`` execution class, and no offline network
guard (the provider itself must reach the network). These tests pin the
guards; an actual paid run is operator-gated via --confirm-paid in the CLI.
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from flowagent.evaluation.coding_eval import (  # noqa: E402
    LIVE_BUDGET,
    LIVE_MAX_ROUNDS,
    ScriptedProvider,
    run_coding_suite,
    run_coding_task,
)
from flowagent.evaluation.coding_tasks import get_coding_task  # noqa: E402


class LiveModeGuardTests(unittest.TestCase):
    def test_live_task_refuses_without_a_provider(self) -> None:
        definition = get_coding_task("single-file-off-by-one")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_coding_task(definition, pathlib.Path(tmp), mode="live")

    def test_unknown_mode_is_refused(self) -> None:
        definition = get_coding_task("single-file-off-by-one")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_coding_task(definition, pathlib.Path(tmp), mode="whatever")

    def test_live_suite_refuses_without_a_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_coding_suite(tmp, task_ids=["single-file-off-by-one"], mode="live")

    def test_live_budget_is_conservative(self) -> None:
        # The live envelope must cap cost before quota: calls/reads bounded and
        # a per-task dollar ceiling well under a cent-scale experiment budget.
        self.assertLessEqual(LIVE_BUDGET["max_calls"], 16)
        self.assertLessEqual(LIVE_BUDGET["max_cost_microusd"], 120_000)
        self.assertLessEqual(LIVE_MAX_ROUNDS, 20)


class ExecutionClassTests(unittest.TestCase):
    def test_offline_manifest_stays_scripted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            completed = run_coding_suite(
                tmp, task_ids=["single-file-off-by-one"],
            )
            text = pathlib.Path(
                completed["output"], "run_manifest.json").read_text(encoding="utf-8")
            self.assertIn('"execution_class": "OFFLINE_SCRIPTED"', text)
            self.assertIn('"provider": "scripted-reference"', text)


class ResultHonestyTests(unittest.TestCase):
    """Rows must name what actually produced them, not the default harness."""

    def test_live_rows_carry_the_real_provider_and_model(self) -> None:
        definition = get_coding_task("single-file-off-by-one")
        with tempfile.TemporaryDirectory() as tmp:
            row = run_coding_task(
                definition, pathlib.Path(tmp), mode="live",
                provider=ScriptedProvider(definition),
                provider_name="fake-provider", model="fake-model",
            )
        self.assertEqual(row["mode"], "online")
        self.assertEqual(row["provider"], "fake-provider")
        self.assertEqual(row["model"], "fake-model")

    def test_relative_output_root_keeps_hidden_tests_runnable(self) -> None:
        # Hidden tests live under run_root and run with cwd=workspace. If the
        # output root stays relative, the hidden path resolves *inside* the
        # workspace and every hidden check fails on a path error instead of
        # model behaviour (observed in the first live run).
        definition = get_coding_task("single-file-off-by-one")
        started = pathlib.Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                row = run_coding_task(definition, pathlib.Path("bench"))
            finally:
                os.chdir(started)
        self.assertTrue(row["hidden_tests_passed"], row["badcase_reasons"])


if __name__ == "__main__":
    unittest.main()
