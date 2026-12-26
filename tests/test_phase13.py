"""Phase 13 tests: /test loop, /ask cross-profile second opinion, /review --staged, /undo --list, /sessions search."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from collider_cli.agent import (
    AgentSession,
    detect_test_command,
    gather_git_diff,
    run_agent_session,
)
from collider_cli.client import ColliderClient
from collider_cli.sessions import save_session, search_sessions
from collider_cli.tools import ToolRegistry, register_builtin_tools
from tests.test_agent_cli import ScriptedServer


class TestPhase13TestLoopAndReview(unittest.TestCase):
    def test_detect_test_command_for_node_python_and_override(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            self.assertEqual(detect_test_command(td, "custom-runner"), "custom-runner")
            self.assertIsNone(detect_test_command(td))
            (p / "package.json").write_text(json.dumps({"scripts": {"test": "node tests/run.cjs"}}), encoding="utf-8")
            self.assertEqual(detect_test_command(td), "npm test")
            (p / "package.json").unlink()
            (p / "tests").mkdir()
            (p / "tests" / "test_sample.py").write_text("", encoding="utf-8")
            self.assertEqual(detect_test_command(td), "python3 -m unittest discover -s tests")

    def test_repl_test_command_pass_and_fail_to_fix_flow(self):
        with tempfile.TemporaryDirectory() as td:
            replies = [{"content": "Fixed the failing test."}]
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                with ScriptedServer(replies) as srv:
                    client = ColliderClient(base_url=srv.base_url)
                    inputs = iter([
                        "/test python3 -c 'print(\"ALL_OK\")'",
                        "/test python3 -c 'import sys; print(\"BOOM_ERR\"); sys.exit(1)'",
                        "y",
                        "/exit",
                    ])
                    out = io.StringIO()
                    with redirect_stdout(out):
                        rc = run_agent_session(
                            client,
                            None,
                            interactive=True,
                            input_fn=lambda _p="": next(inputs),
                        )
                    self.assertEqual(rc, 0)
                    txt = out.getvalue()
                    self.assertIn("Tests passed", txt)
                    self.assertIn("Tests failed", txt)
                    self.assertIn("Fixed the failing test.", txt)
                    bodies = srv.chat_bodies()
                    self.assertEqual(len(bodies), 1)
                    self.assertIn("BOOM_ERR", bodies[0]["messages"][-1]["content"])
            finally:
                os.chdir(old_cwd)

    def test_gather_git_diff_staged_only(self):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=td, check=True)
            f1 = Path(td) / "staged.txt"
            f2 = Path(td) / "unstaged.txt"
            f1.write_text("v1\n", encoding="utf-8")
            f2.write_text("v1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=td, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=td, check=True)
            f1.write_text("v2-staged\n", encoding="utf-8")
            f2.write_text("v2-unstaged\n", encoding="utf-8")
            subprocess.run(["git", "add", "staged.txt"], cwd=td, check=True)

            diff, lbl = gather_git_diff(td, ref="--staged")
            self.assertIsNotNone(diff)
            self.assertIn("staged", lbl)
            self.assertIn("v2-staged", diff)
            self.assertNotIn("v2-unstaged", diff)


class TestPhase13AskUndoListAndSessionSearch(unittest.TestCase):
    def test_ask_queries_secondary_profile_without_mutating_active_session(self):
        primary_replies = [{"content": "Primary plan: delete everything."}]
        reviewer_replies = [{"content": "Second opinion: do NOT delete everything."}]
        with ScriptedServer(primary_replies) as srv1, ScriptedServer(reviewer_replies) as srv2:
            client = ColliderClient(base_url=srv1.base_url, model="neutrino-2")
            profs = {
                "reviewer": {
                    "base_url": srv2.base_url,
                    "model": "gemma-4-26b-a4b",
                    "effort": "none",
                }
            }
            inputs = iter(["give me a plan", "/ask reviewer Check for risks", "/exit"])
            out = io.StringIO()
            with redirect_stdout(out):
                rc = run_agent_session(
                    client,
                    None,
                    profiles=profs,
                    interactive=True,
                    input_fn=lambda _p="": next(inputs),
                )
            self.assertEqual(rc, 0)
            txt = out.getvalue()
            self.assertIn("Second opinion (reviewer · gemma-4-26b-a4b)", txt)
            self.assertIn("do NOT delete everything", txt)
            # Active client stayed on primary server
            self.assertEqual(client.base_url, srv1.base_url)
            self.assertEqual(len(srv2.chat_bodies()), 1)
            self.assertIn("Primary plan: delete everything.", srv2.chat_bodies()[0]["messages"][-1]["content"])

    def test_build_ask_handoff_includes_task_tool_trace_git_status_and_diff(self):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=td, check=True)
            fp = Path(td) / "app.py"
            fp.write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=td, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=td, check=True)
            fp.write_text("x = 2\n", encoding="utf-8")
            (Path(td) / "new_rules.js").write_text("export const SAVE_KEY = 'demo';\n", encoding="utf-8")
            (Path(td) / "stray.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")

            client = ColliderClient(base_url="http://127.0.0.1:9/v1", model="neutrino-2")
            session = AgentSession(client, registry=None, cwd=td)
            session.messages.extend([
                {"role": "user", "content": "Bump x to 2 and extract new_rules.js"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "t0", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "new_rules.js"})}},
                        {"id": "t1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "app.py"})}},
                    ],
                },
                {"role": "tool", "tool_call_id": "t0", "name": "write_file", "content": json.dumps({"ok": True, "path": "new_rules.js"})},
                {"role": "tool", "tool_call_id": "t1", "name": "edit_file", "content": json.dumps({"ok": True, "path": "app.py"})},
                {"role": "assistant", "content": "Updated app.py cleanly."},
            ])

            handoff = session.build_ask_handoff("Check for side effects", max_chars=16000)
            self.assertIsNotNone(handoff)
            self.assertIn("Check for side effects", handoff)
            self.assertIn("Bump x to 2", handoff)
            self.assertIn("edit_file(app.py)", handoff)
            self.assertIn("Updated app.py cleanly.", handoff)
            self.assertIn("stray.png", handoff)
            self.assertIn("+x = 2", handoff)
            self.assertIn("export const SAVE_KEY = 'demo';", handoff)
            self.assertNotIn("File `stray.png`", handoff)
            self.assertLessEqual(len(handoff), 16000)

    def test_build_ask_handoff_parses_terminal_tail_and_scopes_diff_to_turn(self):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=td, check=True)
            (Path(td) / "target.js").write_text("const a = 1;\n", encoding="utf-8")
            (Path(td) / "unrelated.json").write_text('{"k": "v"}\n', encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=td, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=td, check=True)

            # Large pre-existing dirty diff in unrelated.json + small real edit in target.js + 6KB new test file
            (Path(td) / "unrelated.json").write_text("{\n" + '  "noise": "x",\n' * 400 + '  "end": 1\n}\n', encoding="utf-8")
            (Path(td) / "target.js").write_text("const a = 2;\n", encoding="utf-8")
            big_test = "// header\n" + ("assert(true);\n" * 400) + "console.log('FINAL_ASSERTION_LINE');\n"
            (Path(td) / "new_suite.cjs").write_text(big_test, encoding="utf-8")

            client = ColliderClient(base_url="http://127.0.0.1:9/v1", model="qwen4")
            session = AgentSession(client, registry=None, cwd=td)
            session.messages.extend([
                {"role": "user", "content": "Update target.js and add new_suite.cjs"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "target.js"})}},
                        {"id": "c2", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "new_suite.cjs"})}},
                        {"id": "c3", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": "npm test"})}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "edit_file", "content": json.dumps({"ok": True})},
                {"role": "tool", "tool_call_id": "c2", "name": "write_file", "content": json.dumps({"ok": True})},
                {
                    "role": "tool",
                    "tool_call_id": "c3",
                    "name": "terminal",
                    "content": json.dumps({
                        "command": "npm test",
                        "exit_code": 0,
                        "stdout": "lots of lines\n" * 60 + "PASS: all 12 checks succeeded\n",
                        "stderr": "",
                    }),
                },
                {"role": "assistant", "content": "Done and verified."},
            ])

            handoff = session.build_ask_handoff()
            self.assertIsNotNone(handoff)
            # 1. Terminal exit code and PASS tail are preserved cleanly
            self.assertIn("exit=0", handoff)
            self.assertIn("PASS: all 12 checks succeeded", handoff)
            # 2. Diff is scoped to target.js and NOT crowded out by unrelated.json
            self.assertIn("+const a = 2;", handoff)
            self.assertNotIn('"noise": "x"', handoff)
            self.assertIn("unrelated.json", handoff)
            # 3. Full 6KB new test file reaches the final line without mid-file truncation
            self.assertIn("FINAL_ASSERTION_LINE", handoff)

    def test_ask_empty_content_with_thinking_prints_fallback_and_uses_larger_budget(self):
        captured: dict = {}

        def fake_stream(self_c, **kw):
            captured["max_tokens"] = kw.get("max_tokens")
            if kw.get("on_thinking"):
                kw["on_thinking"]("checking diff carefully")
            return {
                "thinking": "checking diff carefully — found one edge case in parser",
                "content": "",
                "tool_calls": [],
                "finish_reason": "length",
                "stats": {},
                "usage": {},
                "stuck": None,
                "ttft_s": 0.1,
                "total_s": 0.2,
            }

        with ScriptedServer([{"content": "primary answer"}]) as srv1:
            client = ColliderClient(base_url=srv1.base_url, model="qwen4")
            profs = {"inkling": {"base_url": srv1.base_url, "model": "inkling-2-mini", "effort": "none", "no_autostart": True}}
            inputs = iter(["do work", "/ask inkling check", "/exit"])
            out = io.StringIO()
            orig_stream = ColliderClient.stream_chat_completion

            def dispatch_stream(self_c, **kw):
                if self_c.model == "inkling-2-mini":
                    return fake_stream(self_c, **kw)
                return orig_stream(self_c, **kw)

            with mock.patch.object(ColliderClient, "stream_chat_completion", dispatch_stream), redirect_stdout(out):
                rc = run_agent_session(
                    client,
                    None,
                    profiles=profs,
                    interactive=True,
                    input_fn=lambda _p="": next(inputs),
                )
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(captured.get("max_tokens", 0), 6144)
            txt = out.getvalue()
            self.assertIn("hit max_tokens while thinking", txt)
            self.assertIn("found one edge case in parser", txt)

    def test_tok_s_from_timings_or_wall_clock_and_cached_tokens_details(self):
        from collider_cli.agent import _format_stats_line

        # 1. Strata / llama.cpp style timings + prompt_tokens_details.cached_tokens
        res_strata = {
            "stats": {"decode_tok_s": 48.9},
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "prompt_tokens_details": {"cached_tokens": 800},
            },
            "ttft_s": 1.2,
            "total_s": 5.3,
        }
        line1 = _format_stats_line(res_strata, color=False)
        self.assertIn("80% cached", line1)
        self.assertIn("@ 48.9 tok/s", line1)

        # 2. Generic OpenAI server without fermion_stats or timings falls back to wall-clock decode tok/s
        res_generic = {
            "stats": {},
            "usage": {"prompt_tokens": 500, "completion_tokens": 100},
            "ttft_s": 1.0,
            "total_s": 3.0,
        }
        line2 = _format_stats_line(res_generic, color=False)
        self.assertIn("@ 50.0 tok/s", line2)

        # 3. AgentSession records _last_decode_tps for the bottom status bar
        client = ColliderClient(base_url="http://127.0.0.1:9/v1", model="qwen4-35b-a3b-compact")
        session = AgentSession(client, registry=None)
        fake_res = {
            "thinking": "",
            "content": "hello",
            "tool_calls": [],
            "finish_reason": "stop",
            "stats": {},
            "usage": {"prompt_tokens": 400, "completion_tokens": 120, "prompt_tokens_details": {"cached_tokens": 200}},
            "stuck": None,
            "ttft_s": 0.5,
            "total_s": 3.5,
        }
        with mock.patch.object(client, "stream_chat_completion", return_value=fake_res):
            session.run_turn("hi", out_stream=io.StringIO(), err_stream=io.StringIO())
        self.assertEqual(session._last_decode_tps, 40.0)
        self.assertEqual(session._last_cached_tokens, 200)

    def test_undo_list_previews_checkpoints_without_reverting(self):
        with tempfile.TemporaryDirectory() as td:
            reg = ToolRegistry()
            register_builtin_tools(reg, include_extra=False)
            replies = [
                {"tool_calls": [{"id": "w1", "name": "write_file", "arguments": json.dumps({"path": "note.txt", "content": "hello\n"})}]},
                {"content": "created note.txt"},
            ]
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                with ScriptedServer(replies) as srv:
                    client = ColliderClient(base_url=srv.base_url)
                    inputs = iter(["create note.txt", "/undo --list", "/exit"])
                    out = io.StringIO()
                    with redirect_stdout(out):
                        rc = run_agent_session(
                            client,
                            reg,
                            interactive=True,
                            input_fn=lambda _p="": next(inputs),
                        )
                    self.assertEqual(rc, 0)
                    self.assertIn("Undo checkpoints (1", out.getvalue())
                    self.assertIn("created note.txt", out.getvalue())
                    # File must still exist because --list only previews!
                    self.assertTrue((Path(td) / "note.txt").is_file())
            finally:
                os.chdir(old_cwd)

    def test_search_sessions_and_repl_sessions_search(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"FERMION_HOME": td}):
                save_session(
                    [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Investigate NEON_VEIL playwright smoke tests"},
                        {"role": "assistant", "content": "Wired Chromium smoke tests into CI."},
                    ],
                    cwd=td,
                    model="neutrino-2",
                    name="neon-veil-ci",
                )
                save_session(
                    [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Fix unrelated Rust compiler warning"},
                        {"role": "assistant", "content": "Done."},
                    ],
                    cwd=td,
                    model="neutrino-2",
                    name="rust-fix",
                )
                hits = search_sessions("playwright", cwd=td)
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["name"], "neon-veil-ci")
                self.assertIn("playwright", hits[0]["snippet"].lower())

                with ScriptedServer([]) as srv:
                    client = ColliderClient(base_url=srv.base_url)
                    old_cwd = os.getcwd()
                    os.chdir(td)
                    try:
                        inputs = iter(["/sessions search Chromium", "/exit"])
                        out = io.StringIO()
                        with redirect_stdout(out):
                            rc = run_agent_session(
                                client,
                                None,
                                interactive=True,
                                input_fn=lambda _p="": next(inputs),
                            )
                        self.assertEqual(rc, 0)
                        self.assertIn("neon-veil-ci", out.getvalue())
                        self.assertIn("Chromium", out.getvalue())
                    finally:
                        os.chdir(old_cwd)

    def test_ask_honors_profile_temp_and_defaults_to_0_3(self):
        captured = []

        def fake_stream(self_client, messages, **kwargs):
            captured.append(kwargs.get("temperature"))
            on_content = kwargs.get("on_content")
            if on_content:
                on_content("Looks good.")
            return {"content": "Looks good.", "thinking": "", "finish_reason": "stop"}

        with ScriptedServer([]) as srv:
            client = ColliderClient(base_url=srv.base_url, model="primary-model")
            profiles = {
                "cascade3": {"base_url": srv.base_url, "model": "nemotron-cascade-3", "temp": 0.6, "no_autostart": True},
                "default_t": {"base_url": srv.base_url, "model": "other-model", "no_autostart": True},
            }
            inputs = iter(["/ask cascade3 check this", "/ask default_t check this", "/exit"])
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
            self.assertEqual(captured, [0.6, 0.3])


if __name__ == "__main__":
    unittest.main()
