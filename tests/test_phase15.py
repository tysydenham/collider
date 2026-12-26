"""Phase 15 tests: /bench multi-profile shootout, --out reports, Ctrl-C unload, and opt-in auto_compact_pct."""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from collider_cli.agent import (
    AgentSession,
    format_bench_report,
    format_bench_table,
    parse_bench_args,
    run_agent_session,
)
from collider_cli.client import ColliderClient
from collider_cli.config import KNOWN_CONFIG_KEYS, PROFILE_KEYS
from collider_cli.prompt import SLASH_COMMANDS, get_completions

from test_agent_cli import ScriptedServer


class TestPhase15(unittest.TestCase):
    def test_parse_bench_args_profiles_flags_and_prompts(self):
        avail = ["qwen4", "cascade3", "inkling", "glimmer"]

        # Basic two profiles with no prompt (uses /ask handoff)
        t, out_p, prompt, err = parse_bench_args("cascade3 inkling", avail)
        self.assertIsNone(err)
        self.assertEqual(t, ["cascade3", "inkling"])
        self.assertIsNone(out_p)
        self.assertEqual(prompt, "")

        # Profiles + --out + explicit -- prompt (even if prompt starts with a profile name)
        t, out_p, prompt, err = parse_bench_args("cascade3 inkling --out report.md -- qwen4 vs cascade3", avail)
        self.assertIsNone(err)
        self.assertEqual(t, ["cascade3", "inkling"])
        self.assertEqual(out_p, "report.md")
        self.assertEqual(prompt, "qwen4 vs cascade3")

        # Implicit prompt start without -- and duplicate deduplication
        t, out_p, prompt, err = parse_bench_args("cascade3 cascade3 inkling -o out.json check @foo.js:1-10", avail)
        self.assertIsNone(err)
        self.assertEqual(t, ["cascade3", "inkling"])
        self.assertEqual(out_p, "out.json")
        self.assertEqual(prompt, "check @foo.js:1-10")

        # Unknown first profile
        t, _o, _p, err = parse_bench_args("nope inkling", avail)
        self.assertIn("Unknown profile", err or "")
        self.assertEqual(t, [])

    def test_bench_runs_multiple_profiles_hot_swaps_and_exports_reports(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "calc.py"
            src.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            md_out = Path(td) / "shootout.md"
            json_out = Path(td) / "shootout.json"
            seen_models = []
            unloaded = []

            def fake_stream(self_client, messages, **kwargs):
                seen_models.append((self_client.model, kwargs.get("temperature"), kwargs.get("top_p"), messages[-1]["content"]))
                on_ct = kwargs.get("on_content")
                reply = f"{self_client.model}: line 2 subtracts instead of adding."
                if on_ct:
                    on_ct(reply)
                tps = 62.5 if self_client.model == "nemotron-cascade-3" else 42.1
                return {
                    "content": reply,
                    "thinking": "",
                    "finish_reason": "stop",
                    "stats": {"prompt_tokens": 110, "completion_tokens": 18, "decode_tok_s": tps},
                    "ttft_s": 1.2,
                    "total_s": 2.4,
                }

            fake_snap = {"vram_used_mib": 7168, "vram_total_mib": 8151, "ram_avail_gib": 3.5}
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                with ScriptedServer([]) as srv:
                    client = ColliderClient(base_url=srv.base_url, model="qwen4-35b-a3b-compact")
                    profiles = {
                        "cascade3": {
                            "base_url": "http://127.0.0.1:8080/v1",
                            "model": "nemotron-cascade-3",
                            "temp": 0.6,
                            "top_p": 0.95,
                            "no_autostart": True,
                        },
                        "inkling": {
                            "base_url": "http://127.0.0.1:8080/v1",
                            "model": "inkling-2-mini",
                            "no_autostart": True,
                        },
                    }
                    inputs = iter([
                        f"/bench cascade3 inkling --out {md_out.name} -- @calc.py:1-2 find the bug",
                        f"/bench cascade3 --out {json_out.name} -- quick check",
                        "/exit",
                    ])
                    out = io.StringIO()
                    with mock.patch.object(ColliderClient, "stream_chat_completion", fake_stream):
                        with mock.patch("collider_cli.agent.read_gpu_ram_snapshot", return_value=fake_snap):
                            with mock.patch(
                                "collider_cli.agent.stop_local_server",
                                side_effect=lambda c, **kw: unloaded.append((c.base_url, c.model)) or {"stopped": True, "message": "Stopped."},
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
                    self.assertEqual([m[0] for m in seen_models], ["nemotron-cascade-3", "inkling-2-mini", "nemotron-cascade-3"])
                    # Verify temp/top_p and @file expansion were applied
                    self.assertEqual(seen_models[0][1], 0.6)
                    self.assertEqual(seen_models[0][2], 0.95)
                    self.assertIn("2:     return a - b", seen_models[0][3])
                    # Verify summary table printed
                    txt = out.getvalue()
                    self.assertIn("Benchmark Summary", txt)
                    self.assertIn("62.5 tok/s", txt)
                    self.assertIn("42.1 tok/s", txt)
                    # Verify Markdown and JSON reports saved
                    self.assertTrue(md_out.is_file())
                    md_txt = md_out.read_text(encoding="utf-8")
                    self.assertIn("# Collider Model Benchmark", md_txt)
                    self.assertIn("nemotron-cascade-3: line 2 subtracts", md_txt)
                    self.assertTrue(json_out.is_file())
                    jdata = json.loads(json_out.read_text(encoding="utf-8"))
                    self.assertEqual(len(jdata["results"]), 1)
                    self.assertEqual(jdata["results"][0]["profile"], "cascade3")
                    # Primary and benchmark profiles unloaded cleanly under low_vram
                    self.assertTrue(len(unloaded) >= 3)
            finally:
                os.chdir(old_cwd)

    def test_bench_ctrl_c_prints_partial_table_and_unloads(self):
        unloaded = []
        call_n = {"n": 0}

        def fake_stream(self_client, messages, **kwargs):
            call_n["n"] += 1
            if call_n["n"] == 1:
                return {
                    "content": "First done.",
                    "thinking": "",
                    "finish_reason": "stop",
                    "stats": {"prompt_tokens": 50, "completion_tokens": 10, "decode_tok_s": 55.0},
                    "ttft_s": 0.5,
                    "total_s": 1.0,
                }
            raise KeyboardInterrupt()

        with ScriptedServer([]) as srv:
            client = ColliderClient(base_url=srv.base_url, model="qwen4")
            profiles = {
                "cascade3": {"base_url": "http://127.0.0.1:8080/v1", "model": "nemotron-cascade-3", "no_autostart": True},
                "glimmer": {"base_url": "http://127.0.0.1:8082/v1", "model": "glimmer", "strata_profile": "glimmer", "no_autostart": True},
            }
            inputs = iter(["/bench cascade3 glimmer -- test prompt", "/exit"])
            out = io.StringIO()
            with mock.patch.object(ColliderClient, "stream_chat_completion", fake_stream):
                with mock.patch("collider_cli.agent.read_gpu_ram_snapshot", return_value=None):
                    with mock.patch(
                        "collider_cli.agent.stop_local_server",
                        side_effect=lambda c, **kw: unloaded.append(kw.get("strata_profile") or c.model) or {"stopped": True, "message": "ok"},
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
            txt = out.getvalue()
            self.assertIn("interrupted", txt.lower())
            self.assertIn("Benchmark Summary", txt)
            self.assertIn("glimmer", unloaded)

    def test_auto_compact_pct_triggers_proactively_before_turn(self):
        client = ColliderClient(base_url="http://127.0.0.1:1/v1", model="qwen4")
        session = AgentSession(client, None, context_window=1000)
        session.auto_compact_pct = 85.0
        # Seed 2 prior turns so compact_with_model has enough history
        session.messages.extend([
            {"role": "user", "content": "turn 1 " + ("x" * 400)},
            {"role": "assistant", "content": "reply 1 " + ("y" * 400)},
            {"role": "user", "content": "turn 2 " + ("z" * 400)},
            {"role": "assistant", "content": "reply 2 " + ("w" * 400)},
        ])
        session._last_prompt_tokens = 900
        session._last_prompt_chars = session._msg_chars(session.messages)

        compact_called = {"n": 0}
        orig_compact = session.compact_with_model

        def fake_compact(**kwargs):
            compact_called["n"] += 1
            session.messages = [session.messages[0], {"role": "user", "content": "[Compacted summary]"}]
            session._last_prompt_tokens = 120
            return {"compacted": True, "mode": "model", "before_tokens": 900, "after_tokens": 120}

        fake_turn_res = {
            "content": "Turn 3 done.",
            "thinking": "",
            "tool_calls": [],
            "finish_reason": "stop",
            "stats": {"prompt_tokens": 150, "completion_tokens": 10, "decode_tok_s": 50.0},
            "ttft_s": 0.1,
            "total_s": 0.3,
        }
        out = io.StringIO()
        with mock.patch.object(session, "compact_with_model", side_effect=fake_compact):
            with mock.patch.object(client, "stream_chat_completion", return_value=fake_turn_res):
                session.run_turn("turn 3", interactive=True, out_stream=out, err_stream=io.StringIO())
        self.assertEqual(compact_called["n"], 1)
        self.assertIn("Auto-compacted", out.getvalue())

    def test_bench_completions_and_config_keys(self):
        self.assertIn("auto_compact_pct", KNOWN_CONFIG_KEYS)
        self.assertIn("auto_compact_pct", PROFILE_KEYS)
        self.assertIn("/bench", {s.name for s in SLASH_COMMANDS})

        def _prov(prefix: str):
            return [(n, "") for n in ("cascade3", "glimmer", "inkling") if n.startswith(prefix)]

        # Completes second profile while excluding already-chosen first profile
        kind, items = get_completions("/bench cascade3 ", len("/bench cascade3 "), ".", arg_providers={"/bench": _prov})
        self.assertEqual(kind, "arg")
        labels = [it.insert.strip() for it in items]
        self.assertIn("glimmer", labels)
        self.assertIn("inkling", labels)
        self.assertNotIn("cascade3", labels)

        # Table & report helpers smoke check
        rows = [{"profile": "p1", "model": "m1", "status": "stop", "ttft_s": 1.0, "decode_tok_s": 50.0, "total_s": 2.0, "prompt_tokens": 10, "completion_tokens": 20, "vram_mib": 4096, "ram_avail_gib": 4.0, "content": "ok"}]
        self.assertIn("50.0 tok/s", format_bench_table(rows))
        self.assertIn("# Collider Model Benchmark", format_bench_report(rows, "hi", as_json=False))


if __name__ == "__main__":
    unittest.main()
