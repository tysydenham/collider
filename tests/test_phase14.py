"""Phase 14 tests: /feed-ask, live /ask telemetry & Ctrl-C, @file#L / :start+count / @dir/, /gpu, top_p."""
from __future__ import annotations

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from collider_cli.agent import expand_mentions, run_agent_session
from collider_cli.client import ColliderClient, probe_local_profiles, read_gpu_ram_snapshot
from collider_cli.config import KNOWN_CONFIG_KEYS, PROFILE_KEYS
from collider_cli.prompt import SLASH_COMMANDS, get_completions

from test_agent_cli import ScriptedServer


class TestPhase14(unittest.TestCase):
    def test_expand_mentions_github_hash_plus_count_reversed_and_dir(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.py"
            p.write_text("\n".join(f"line_{i}" for i in range(1, 21)) + "\n", encoding="utf-8")
            sub = Path(td) / "pkg"
            sub.mkdir()
            (sub / "a.js").write_text("export const a = 1;\n", encoding="utf-8")
            (sub / "b.js").write_text("export const b = 2;\n", encoding="utf-8")
            (sub / "__pycache__").mkdir()

            # GitHub #Lstart-Lend syntax
            exp1, att1, _ = expand_mentions("check @sample.py#L3-L5", td)
            self.assertIn('lines="3-5"', exp1)
            self.assertIn("3: line_3", exp1)
            self.assertIn("5: line_5", exp1)
            self.assertNotIn("6: line_6", exp1)
            self.assertEqual(att1, ["sample.py:3-5 (3 lines)"])

            # :start+count syntax
            exp2, att2, _ = expand_mentions("check @sample.py:10+3", td)
            self.assertIn('lines="10-12"', exp2)
            self.assertIn("10: line_10", exp2)
            self.assertIn("12: line_12", exp2)
            self.assertEqual(att2, ["sample.py:10-12 (3 lines)"])

            # Reversed range auto-normalizes
            exp3, att3, _ = expand_mentions("check @sample.py:8-6", td)
            self.assertIn('lines="6-8"', exp3)
            self.assertIn("6: line_6", exp3)
            self.assertIn("8: line_8", exp3)
            self.assertEqual(att3, ["sample.py:6-8 (3 lines)"])

            # Directory attachment skips __pycache__
            exp4, att4, _ = expand_mentions("inspect @pkg", td)
            self.assertIn('<dir path="pkg/">', exp4)
            self.assertIn("a.js", exp4)
            self.assertIn("b.js", exp4)
            self.assertNotIn("__pycache__", exp4)
            self.assertEqual(att4, ["pkg/ (2 entries)"])

            # Popup does not trigger after `#` in @sample.py#L
            kind, items = get_completions("check @sample.py#L10", len("check @sample.py#L10"), td)
            self.assertEqual(kind, "")
            self.assertEqual(items, [])

    def test_ask_expands_mentions_honors_top_p_prints_stats_and_feed_ask_sends_to_primary(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "rules.js"
            f.write_text("const a = 1;\nconst b = 2;\nconst c = 3;\n", encoding="utf-8")
            seen_calls = []

            def fake_stream(self_client, messages, **kwargs):
                seen_calls.append({"model": self_client.model, "messages": messages, "kwargs": kwargs})
                if self_client.model == "nemotron-cascade-3":
                    on_th = kwargs.get("on_thinking")
                    on_ct = kwargs.get("on_content")
                    if on_th:
                        on_th("checking line 2 carefully...")
                    if on_ct:
                        on_ct("Bug on line 2: b should be 42.")
                    return {
                        "content": "Bug on line 2: b should be 42.",
                        "thinking": "checking line 2 carefully...",
                        "finish_reason": "stop",
                        "stats": {"prompt_tokens": 120, "completion_tokens": 20, "decode_tok_s": 60.0},
                        "ttft_s": 0.4,
                        "total_s": 0.8,
                    }
                on_ct = kwargs.get("on_content")
                if on_ct:
                    on_ct("Fixed line 2.")
                return {
                    "content": "Fixed line 2.",
                    "thinking": "",
                    "finish_reason": "stop",
                    "stats": {"prompt_tokens": 200, "completion_tokens": 10, "decode_tok_s": 50.0},
                    "ttft_s": 0.2,
                    "total_s": 0.4,
                }

            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                with ScriptedServer([]) as srv:
                    client = ColliderClient(base_url=srv.base_url, model="qwen4-35b-a3b-compact")
                    profiles = {
                        "cascade3": {
                            "base_url": srv.base_url,
                            "model": "nemotron-cascade-3",
                            "temp": 0.6,
                            "top_p": 0.95,
                            "max_tokens": 4096,
                            "no_autostart": True,
                        }
                    }
                    inputs = iter([
                        "/ask cascade3 @rules.js:2-3 audit this",
                        "/feed-ask fix finding 1",
                        "/exit",
                    ])
                    out = io.StringIO()
                    with mock.patch.object(ColliderClient, "stream_chat_completion", fake_stream):
                        with redirect_stdout(out):
                            rc = run_agent_session(
                                client,
                                None,
                                profiles=profiles,
                                interactive=True,
                                input_fn=lambda _p="": next(inputs),
                            )
                    self.assertEqual(rc, 0)
                    self.assertEqual(len(seen_calls), 2)
                    # Call 1: /ask cascade3 got expanded file slice + temp + top_p + max_tokens
                    ask_call = seen_calls[0]
                    self.assertEqual(ask_call["model"], "nemotron-cascade-3")
                    self.assertEqual(ask_call["kwargs"].get("temperature"), 0.6)
                    self.assertEqual(ask_call["kwargs"].get("top_p"), 0.95)
                    self.assertEqual(ask_call["kwargs"].get("max_tokens"), 4096)
                    ask_user = ask_call["messages"][-1]["content"]
                    self.assertIn("2: const b = 2;", ask_user)
                    self.assertIn("3: const c = 3;", ask_user)
                    # Stats line printed for /ask
                    self.assertIn("60.0 tok/s", out.getvalue())
                    # Call 2: /feed-ask delivered cascade3's review to qwen4
                    primary_call = seen_calls[1]
                    self.assertEqual(primary_call["model"], "qwen4-35b-a3b-compact")
                    fed_msg = primary_call["messages"][-1]["content"]
                    self.assertIn("Bug on line 2: b should be 42.", fed_msg)
                    self.assertIn("fix finding 1", fed_msg)
            finally:
                os.chdir(old_cwd)

    def test_ask_ctrl_c_cancels_cleanly_and_still_unloads_swapped_gpu(self):
        unloaded_calls = []

        def fake_stream(self_client, messages, **kwargs):
            raise KeyboardInterrupt()

        with ScriptedServer([]) as srv:
            client = ColliderClient(base_url=srv.base_url, model="qwen4-35b-a3b-compact")
            profiles = {
                "glimmer": {
                    "base_url": "http://127.0.0.1:8082/v1",
                    "model": "glimmer-gsq-rco-iq3_xxs",
                    "strata_profile": "glimmer",
                    "no_autostart": True,
                }
            }
            inputs = iter(["/ask glimmer check this", "/exit"])
            out = io.StringIO()
            with mock.patch.object(ColliderClient, "stream_chat_completion", fake_stream):
                with mock.patch(
                    "collider_cli.agent.stop_local_server",
                    side_effect=lambda c, **kw: unloaded_calls.append((c.base_url, kw.get("strata_profile"))) or {"stopped": True, "message": "Stopped."},
                ):
                    with redirect_stdout(out):
                        rc = run_agent_session(
                            client,
                            None,
                            profiles=profiles,
                            low_vram=True,
                            interactive=True,
                            input_fn=lambda _p="": next(inputs),
                        )
            self.assertEqual(rc, 0)
            self.assertIn("interrupted", out.getvalue().lower())
            # Both primary (before swap) and glimmer (in finally after Ctrl-C) were unloaded
            self.assertTrue(any(sp == "glimmer" for _u, sp in unloaded_calls))

    def test_gpu_command_and_snapshot_output(self):
        fake_snap = {
            "gpu_name": "NVIDIA GeForce RTX 5070 Laptop GPU",
            "vram_used_mib": 7168,
            "vram_total_mib": 8151,
            "gpu_util": 12,
            "ram_used_gib": 10.5,
            "ram_avail_gib": 4.8,
            "ram_total_gib": 15.3,
        }
        fake_rows = [
            {
                "base_url": "http://127.0.0.1:8081/v1",
                "profiles": ["qwen4"],
                "kind": "strata",
                "state": "loaded",
                "loaded_models": ["qwen4-35b-a3b-compact"],
            }
        ]
        with ScriptedServer([]) as srv:
            client = ColliderClient(base_url=srv.base_url, model="qwen4-35b-a3b-compact")
            inputs = iter(["/gpu", "/exit"])
            out = io.StringIO()
            with mock.patch("collider_cli.agent.read_gpu_ram_snapshot", return_value=fake_snap):
                with mock.patch("collider_cli.agent.probe_local_profiles", return_value=fake_rows):
                    with redirect_stdout(out):
                        rc = run_agent_session(
                            client,
                            None,
                            profiles={"qwen4": {"base_url": "http://127.0.0.1:8081/v1", "model": "qwen4-35b-a3b-compact"}},
                            interactive=True,
                            input_fn=lambda _p="": next(inputs),
                        )
            self.assertEqual(rc, 0)
            txt = out.getvalue()
            self.assertIn("RTX 5070 Laptop GPU", txt)
            self.assertIn("7.00 / 7.96 GiB", txt)
            self.assertIn("10.50 / 15.30 GiB", txt)
            self.assertIn("qwen4-35b-a3b-compact", txt)

    def test_config_and_slash_commands_register_phase14(self):
        self.assertIn("top_p", KNOWN_CONFIG_KEYS)
        self.assertIn("top_p", PROFILE_KEYS)
        names = {s.name for s in SLASH_COMMANDS}
        self.assertIn("/feed-ask", names)
        self.assertIn("/gpu", names)
        # Smoke-check real helper returns dict or None without raising
        snap = read_gpu_ram_snapshot(cache_ttl=0.0)
        self.assertTrue(snap is None or isinstance(snap, dict))
        self.assertIsInstance(probe_local_profiles({}), list)


if __name__ == "__main__":
    unittest.main()
