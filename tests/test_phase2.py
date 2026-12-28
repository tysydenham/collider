"""Phase 2 tests: persistent config, project instructions, session save/resume, /context, /compact, readline history."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from collider_cli.agent import (
    MAX_UNDO_TOTAL_BYTES,
    MAX_UNDO_TURNS,
    AgentSession,
    _resume_completion_items,
    build_system_prompt,
    format_resume_summary,
    run_agent_session,
)
from collider_cli.cli import _apply_config, build_parser, main
from collider_cli.client import ColliderClient, _rotate_server_log
from collider_cli.config import load_config, load_project_instructions
from collider_cli.sessions import (
    history_file,
    latest_session,
    list_sessions,
    load_session,
    prune_sessions,
    save_session,
    sessions_dir,
)

from test_agent_cli import ScriptedServer, _registry, _session


class TestConfig(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.xdg = self.tmp / "xdg"
        self.xdg.mkdir()
        self.env = mock.patch.dict(
            os.environ,
            {
                "XDG_CONFIG_HOME": str(self.xdg),
                "COLLIDER_CONFIG": "",
                "COLLIDER_BASE_URL": "",
                "OPENAI_BASE_URL": "",
                "COLLIDER_API_KEY": "",
                "OPENAI_API_KEY": "",
                "COLLIDER_MODEL": "",
            },
        )
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self._tmp.cleanup()

    def test_user_and_project_config_merge_and_relative_paths(self):
        user_dir = self.xdg / "collider"
        user_dir.mkdir(parents=True)
        (user_dir / "config.json").write_text(
            json.dumps(
                {
                    "effort": "high",
                    "approval": "edits",
                    "all_tools": True,
                    "tool_modules": ["./u_tool.py"],
                }
            ),
            encoding="utf-8",
        )
        repo = self.tmp / "repo"
        (repo / ".git").mkdir(parents=True)
        sub = repo / "pkg"
        sub.mkdir()
        (repo / ".collider.json").write_text(
            json.dumps(
                {
                    "effort": "low",
                    "mcp_config": "mcp.json",
                    "tool_modules": ["./p_tool.py"],
                }
            ),
            encoding="utf-8",
        )
        # untrusted repository: only its cosmetic keys apply
        untrusted = load_config(sub, trusted=False)
        self.assertEqual(untrusted["effort"], "low")
        self.assertNotIn("mcp_config", untrusted)
        self.assertEqual(untrusted["tool_modules"], [str((user_dir / "u_tool.py").resolve())])
        cfg = load_config(sub, trusted=True)
        self.assertEqual(cfg["effort"], "low")
        self.assertEqual(cfg["approval"], "edits")
        self.assertTrue(cfg["all_tools"])
        self.assertEqual(cfg["mcp_config"], str((repo / "mcp.json").resolve()))
        self.assertEqual(
            cfg["tool_modules"],
            [str((user_dir / "u_tool.py").resolve()), str((repo / "p_tool.py").resolve())],
        )

    def test_precedence_cli_over_env_over_config(self):
        user_dir = self.xdg / "collider"
        user_dir.mkdir(parents=True)
        (user_dir / "config.json").write_text(
            json.dumps(
                {
                    "model": "cfg-model",
                    "effort": "high",
                    "approval": "ask",
                    "all_tools": True,
                    "show_diff": False,
                }
            ),
            encoding="utf-8",
        )
        raw = ["cli", "--effort", "low"]
        with mock.patch.dict(os.environ, {"COLLIDER_MODEL": "env-model"}):
            parser = build_parser()
            args = parser.parse_args(raw)
            _apply_config(parser, raw, args, cwd=str(self.tmp))
        self.assertEqual(args.effort, "low")  # CLI wins
        self.assertEqual(args.model, "env-model")  # env wins over config
        self.assertEqual(args.approval, "ask")  # config applied
        self.assertTrue(args.all_tools)
        self.assertFalse(args.show_diff)

        # --no-config ignores config completely
        parser = build_parser()
        raw_no = ["cli", "--no-config"]
        args_no = parser.parse_args(raw_no)
        _apply_config(parser, raw_no, args_no, cwd=str(self.tmp))
        self.assertEqual(args_no.effort, "medium")
        self.assertEqual(args_no.approval, "workspace")
        self.assertFalse(args_no.all_tools)

    def test_invalid_json_config_warns_without_crashing(self):
        user_dir = self.xdg / "collider"
        user_dir.mkdir(parents=True)
        (user_dir / "config.json").write_text("{not valid json", encoding="utf-8")
        warnings: list[str] = []
        cfg = load_config(self.tmp, warn=warnings.append)
        self.assertEqual(cfg, {})
        self.assertEqual(len(warnings), 1)
        self.assertIn("not valid JSON", warnings[0])


class TestProjectInstructions(unittest.TestCase):
    def test_discovers_root_and_subdir_with_priority_and_budget(self):
        with tempfile.TemporaryDirectory() as td:
            xdg = Path(td, "xdg")
            xdg.mkdir()
            repo = Path(td, "repo")
            (repo / ".git").mkdir(parents=True)
            (repo / "AGENTS.md").write_text("Always run unit tests.", encoding="utf-8")
            (repo / "CLAUDE.md").write_text("Ignored because AGENTS.md has higher priority.", encoding="utf-8")
            sub = repo / "sub"
            sub.mkdir()
            (sub / "COLLIDER.md").write_text("Subdir specific rule.", encoding="utf-8")

            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg), "COLLIDER_CONFIG": ""}):
                text, loaded = load_project_instructions(sub)
                self.assertEqual(len(loaded), 2)
                self.assertIn("Always run unit tests.", text)
                self.assertIn("Subdir specific rule.", text)
                self.assertNotIn("Ignored because AGENTS.md", text)

                # Global ~/.config/collider/COLLIDER.md loads before project instructions
                gdir = xdg / "collider"
                gdir.mkdir(parents=True)
                (gdir / "COLLIDER.md").write_text("Global self-check gate: run tests fresh.", encoding="utf-8")
                gtext, gloaded = load_project_instructions(sub)
                self.assertEqual(len(gloaded), 3)
                self.assertIn("Global instructions", gtext)
                self.assertIn("Global self-check gate: run tests fresh.", gtext)
                self.assertLess(gtext.index("Global self-check gate"), gtext.index("Always run unit tests."))

                # Budget truncation
                (sub / "COLLIDER.md").write_text("x" * 2000, encoding="utf-8")
                trunc_text, _ = load_project_instructions(sub, max_bytes=600)
                self.assertIn("truncated to fit project instruction budget", trunc_text)

    def test_build_system_prompt_places_instructions_before_cwd(self):
        prompt = build_system_prompt("/work/repo", project_instructions="## Project instructions\nUse pytest.")
        idx_inst = prompt.index("Use pytest.")
        idx_cwd = prompt.index("Current working directory: /work/repo")
        self.assertLess(idx_inst, idx_cwd)
        self.assertTrue(prompt.endswith("Current working directory: /work/repo"))

        # Custom prompt bypasses project instructions
        custom = build_system_prompt("/work/repo", custom_prompt="Custom.", project_instructions="Ignored.")
        self.assertNotIn("Ignored.", custom)


class TestSessions(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.fhome = self.tmp / "fermion_home"
        self.env = mock.patch.dict(
            os.environ,
            {"FERMION_HOME": str(self.fhome), "XDG_CONFIG_HOME": str(self.tmp / "xdg"), "COLLIDER_CONFIG": ""},
        )
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self._tmp.cleanup()

    def test_save_load_list_and_latest_by_cwd(self):
        ws_a = self.tmp / "ws_a"
        ws_b = self.tmp / "ws_b"
        ws_a.mkdir()
        ws_b.mkdir()

        r1 = save_session(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello a"}],
            cwd=str(ws_a),
            model="neutrino-2",
            name="alpha",
        )
        r2 = save_session(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello b"}],
            cwd=str(ws_b),
            model="neutrino-2",
            name="beta",
        )
        self.assertEqual(load_session("alpha", cwd=str(ws_a))["id"], r1["id"])
        self.assertEqual(load_session(r1["id"][:-2])["id"], r1["id"])
        with self.assertRaises(RuntimeError):
            load_session(r1["id"][:8])  # ambiguous same-day prefix
        self.assertEqual(latest_session(cwd=str(ws_a))["id"], r1["id"])
        self.assertEqual(latest_session(cwd=str(ws_b))["id"], r2["id"])
        self.assertEqual(len(list_sessions(cwd=str(ws_a))), 1)
        self.assertEqual(len(list_sessions(cwd=None)), 2)

    def test_repl_save_sessions_clear_and_resume(self):
        ws = self.tmp / "proj"
        ws.mkdir()
        replies = [
            {"content": "Remembered 42."},
            {"content": "Still remember 42."},
        ]
        inputs = iter(["remember 42", "/save secret", "/sessions", "/clear", "/resume secret", "what number?", "/exit"])
        with ScriptedServer(replies) as srv:
            old_cwd = os.getcwd()
            os.chdir(ws)
            try:
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = run_agent_session(
                        ColliderClient(base_url=srv.base_url),
                        _registry(),
                        interactive=True,
                        input_fn=lambda _p="": next(inputs),
                    )
                bodies = srv.chat_bodies()
            finally:
                os.chdir(old_cwd)
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Saved session: secret", out)
        self.assertIn("Resumed session: secret", out)
        # Second turn after /clear + /resume should include the first turn's messages
        second_msgs = [m.get("content") for m in bodies[1]["messages"]]
        self.assertIn("remember 42", second_msgs)
        self.assertIn("Remembered 42.", second_msgs)

    def test_cli_continue_and_resume_flags(self):
        ws = self.tmp / "cli_ws"
        ws.mkdir()
        save_session(
            [
                {"role": "system", "content": "old sys"},
                {"role": "user", "content": "earlier task"},
                {"role": "assistant", "content": "earlier answer"},
            ],
            cwd=str(ws),
            model="neutrino-2",
            name="work1",
        )
        with ScriptedServer([{"content": "continued ok"}]) as srv:
            old_cwd = os.getcwd()
            os.chdir(ws)
            try:
                out = io.StringIO()
                with mock.patch("sys.stdout", out):
                    rc = main(["cli", "--base-url", srv.base_url, "--no-autostart", "--no-config", "--continue", "next step"])
                bodies = srv.chat_bodies()
            finally:
                os.chdir(old_cwd)
        self.assertEqual(rc, 0)
        sent = [m.get("content") for m in bodies[0]["messages"]]
        self.assertIn("earlier task", sent)
        self.assertIn("earlier answer", sent)
        self.assertIn("next step", sent)

        # --continue in an empty workspace returns 1 with clear message
        empty = self.tmp / "empty_ws"
        empty.mkdir()
        old_cwd = os.getcwd()
        os.chdir(empty)
        try:
            err = io.StringIO()
            with mock.patch("sys.stderr", err):
                rc_empty = main(["cli", "--no-autostart", "--no-config", "--continue", "hi"])
        finally:
            os.chdir(old_cwd)
        self.assertEqual(rc_empty, 1)
        self.assertIn("No saved session found", err.getvalue())

    def test_resume_completion_shows_local_then_other_workspaces(self):
        ws_a = self.tmp / "alpha_repo"
        ws_b = self.tmp / "neon_veil"
        ws_a.mkdir()
        ws_b.mkdir()
        save_session(
            [{"role": "user", "content": "local chat"}],
            cwd=str(ws_a),
            model="neutrino-2",
            name="local-one",
        )
        save_session(
            [{"role": "user", "content": "other chat"}],
            cwd=str(ws_b),
            model="neutrino-2",
            name="other-one",
        )
        items = _resume_completion_items(str(ws_a), "")
        refs = [ref for ref, _desc in items]
        self.assertEqual(refs, ["local-one", "other-one"])
        self.assertNotIn("[alpha_repo]", items[0][1])
        self.assertIn("[neon_veil]", items[1][1])

        # Typing the other folder's name filters to its sessions
        filtered = _resume_completion_items(str(ws_a), "neon")
        self.assertEqual([ref for ref, _ in filtered], ["other-one"])

    def test_cross_workspace_resume_switches_cwd_in_repl_and_cli(self):
        ws_start = self.tmp / "home_dir"
        ws_target = self.tmp / "target_proj"
        ws_start.mkdir()
        ws_target.mkdir()
        (ws_target / "COLLIDER.md").write_text("Target workspace rule: always verify.", encoding="utf-8")
        save_session(
            [
                {"role": "system", "content": "old sys"},
                {"role": "user", "content": "target task"},
                {"role": "assistant", "content": "target reply"},
            ],
            cwd=str(ws_target),
            model="neutrino-2",
            name="target-sess",
        )

        # 1. Interactive /resume --cd from ws_start switches into ws_target (plain /resume keeps the workspace)
        inputs = iter(["/resume target-sess --cd", "continue here", "/exit"])
        with ScriptedServer([{"content": "done in target"}]) as srv:
            old_cwd = os.getcwd()
            os.chdir(ws_start)
            try:
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = run_agent_session(
                        ColliderClient(base_url=srv.base_url),
                        _registry(),
                        interactive=True,
                        input_fn=lambda _p="": next(inputs),
                    )
                bodies = srv.chat_bodies()
            finally:
                os.chdir(old_cwd)
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Resumed session: target-sess", out)
        self.assertIn(f"Workspace switched: {os.path.realpath(ws_target)}", out)
        sys_msg = bodies[0]["messages"][0]["content"]
        self.assertIn(f"Current working directory: {os.path.realpath(ws_target)}", sys_msg)
        self.assertIn("Target workspace rule: always verify.", sys_msg)

        # 2. CLI --resume --use-session-cwd from ws_start also switches into ws_target
        with ScriptedServer([{"content": "cli resumed"}]) as srv:
            old_cwd = os.getcwd()
            os.chdir(ws_start)
            try:
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc2 = main(["cli", "--base-url", srv.base_url, "--no-autostart", "--no-config", "--resume", "target-sess", "--use-session-cwd", "next"])
                bodies2 = srv.chat_bodies()
            finally:
                os.chdir(old_cwd)
        self.assertEqual(rc2, 0)
        sys_msg2 = bodies2[0]["messages"][0]["content"]
        self.assertIn(f"Current working directory: {os.path.realpath(ws_target)}", sys_msg2)
        self.assertIn("Target workspace rule: always verify.", sys_msg2)

    def test_resume_missing_workspace_stays_in_current_cwd(self):
        ws_start = self.tmp / "stay_here"
        ws_gone = self.tmp / "deleted_proj"
        ws_start.mkdir()
        ws_gone.mkdir()
        save_session(
            [
                {"role": "user", "content": "old work"},
                {"role": "assistant", "content": "old answer"},
            ],
            cwd=str(ws_gone),
            model="neutrino-2",
            name="gone-sess",
        )
        ws_gone.rmdir()

        inputs = iter(["/resume gone-sess", "ping", "/exit"])
        with ScriptedServer([{"content": "still ok"}]) as srv:
            old_cwd = os.getcwd()
            os.chdir(ws_start)
            try:
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = run_agent_session(
                        ColliderClient(base_url=srv.base_url),
                        _registry(),
                        interactive=True,
                        input_fn=lambda _p="": next(inputs),
                    )
                bodies = srv.chat_bodies()
            finally:
                os.chdir(old_cwd)
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("saved workspace not found", out)
        sys_msg = bodies[0]["messages"][0]["content"]
        self.assertIn(f"Current working directory: {os.path.realpath(ws_start)}", sys_msg)

    def test_prune_sessions_bounds_count_bytes_and_stale_tmp(self):
        ws = self.tmp / "prune_ws"
        ws.mkdir()
        # Named session must ALWAYS survive pruning
        named = save_session(
            [{"role": "user", "content": "keep me forever"}],
            cwd=str(ws),
            model="neutrino-2",
            name="important-plan",
            session_id="20260101-000001-named",
        )
        # Create 4 unnamed sessions with distinct timestamps/sizes
        u_ids = []
        for idx in range(4):
            rec = save_session(
                [{"role": "user", "content": f"unnamed {idx} " + ("x" * 2000)}],
                cwd=str(ws),
                model="neutrino-2",
                session_id=f"20260101-00001{idx}-u{idx}",
            )
            # Rewrite updated_at so ordering is deterministic
            p = sessions_dir() / f"{rec['id']}.json"
            data = json.loads(p.read_text(encoding="utf-8"))
            data["updated_at"] = f"2026-01-01T00:0{idx}:00Z"
            p.write_text(json.dumps(data), encoding="utf-8")
            u_ids.append(rec["id"])

        # Drop one stale .tmp file (2 hours old) and one fresh .tmp file
        stale_tmp = sessions_dir() / ".old-orphan.tmp"
        fresh_tmp = sessions_dir() / ".active-write.tmp"
        stale_tmp.write_text("partial", encoding="utf-8")
        fresh_tmp.write_text("partial", encoding="utf-8")
        old_t = os.path.getmtime(stale_tmp) - 7200
        os.utime(stale_tmp, (old_t, old_t))

        # Prune down to 2 unnamed, protecting the oldest one explicitly via keep_ids
        res = prune_sessions(max_unnamed=2, max_bytes=10 * 1024 * 1024, keep_ids=(u_ids[0],))
        self.assertEqual(res["removed_tmp"], 1)
        self.assertFalse(stale_tmp.exists())
        self.assertTrue(fresh_tmp.exists())
        self.assertEqual(res["kept_named"], 1)
        remaining = {r["id"] for r in list_sessions(cwd=None, limit=20)}
        self.assertIn(named["id"], remaining)
        self.assertIn(u_ids[0], remaining)  # protected via keep_ids
        self.assertIn(u_ids[3], remaining)  # newest unnamed kept
        self.assertIn(u_ids[2], remaining)  # second newest unnamed kept
        self.assertNotIn(u_ids[1], remaining)

        # Byte cap prunes further while still preserving named session
        res2 = prune_sessions(max_unnamed=10, max_bytes=100)
        self.assertGreaterEqual(res2["removed"], 1)
        remaining2 = {r["id"] for r in list_sessions(cwd=None, limit=20)}
        self.assertIn(named["id"], remaining2)

    def test_repl_sessions_prune_command(self):
        ws = self.tmp / "repl_prune"
        ws.mkdir()
        for idx in range(3):
            save_session(
                [{"role": "user", "content": f"chat {idx}"}],
                cwd=str(ws),
                model="neutrino-2",
                session_id=f"20260101-00010{idx}-r{idx}",
            )
        inputs = iter(["/sessions prune 1", "/exit"])
        with ScriptedServer([]) as srv:
            old_cwd = os.getcwd()
            os.chdir(ws)
            try:
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = run_agent_session(
                        ColliderClient(base_url=srv.base_url),
                        _registry(),
                        interactive=True,
                        input_fn=lambda _p="": next(inputs),
                    )
            finally:
                os.chdir(old_cwd)
        self.assertEqual(rc, 0)
        self.assertIn("Pruned 2 unnamed session(s)", buf.getvalue())
        self.assertEqual(len(list_sessions(cwd=None, limit=20)), 1)

    def test_rotate_server_log_and_bounded_undo_stack(self):
        log_p = self.tmp / "collider-serve.log"
        log_p.write_bytes(b"a" * 512)
        _rotate_server_log(str(log_p), max_bytes=256)
        self.assertFalse(log_p.exists())
        self.assertTrue((self.tmp / "collider-serve.log.1").is_file())
        self.assertEqual((self.tmp / "collider-serve.log.1").stat().st_size, 512)

        # Undo stack caps turn count and clears evicted turn_history blobs
        with ScriptedServer([]) as srv:
            s = _session(srv, _registry())
            for i in range(MAX_UNDO_TURNS + 5):
                ch = [{"path": f"f{i}.txt", "before_bytes": b"x" * 16}]
                s._turn_history.append({"msg_start": i, "changes": ch, "prompt": f"p{i}"})
                s._push_undo(ch)
            self.assertEqual(len(s._undo_stack), MAX_UNDO_TURNS)
            self.assertEqual(s._turn_history[0]["changes"], [])
            self.assertTrue(len(s._turn_history[-1]["changes"]) == 1)

            # Byte cap evicts older heavy checkpoints while keeping newest
            s._undo_stack.clear()
            s._turn_history.clear()
            chunk = b"y" * (MAX_UNDO_TOTAL_BYTES // 2 + 1024)
            c1 = [{"path": "big1.bin", "before_bytes": chunk}]
            c2 = [{"path": "big2.bin", "before_bytes": chunk}]
            s._turn_history.append({"msg_start": 1, "changes": c1, "prompt": "big1"})
            s._push_undo(c1)
            s._turn_history.append({"msg_start": 2, "changes": c2, "prompt": "big2"})
            s._push_undo(c2)
            self.assertEqual(len(s._undo_stack), 1)
            self.assertEqual(s._undo_stack[0][0]["path"], "big2.bin")
            self.assertEqual(s._turn_history[0]["changes"], [])

    def test_format_resume_summary_normal_and_compacted(self):
        with ScriptedServer([]) as srv:
            s = _session(srv, _registry(), context_window=32768)
            normal_rec = {
                "id": "20261226-120000-norm",
                "model": "qwen4-gsq",
                "updated_at": "2026-12-26T12:00:00Z",
                "messages": [
                    {"role": "user", "content": "audit the save loader"},
                    {"role": "assistant", "content": "Checked save-rules.js — all assertions pass."},
                    {"role": "user", "content": "plan slice 1 next"},
                    {"role": "assistant", "content": "Slice 1 plan:\n- Add chip state\n- Wire tests"},
                ],
            }
            s.load_from_record(normal_rec)
            txt = format_resume_summary(s, normal_rec, color=False)
            self.assertIn("ctx ~", txt)
            self.assertIn("/ 32.8k", txt)
            self.assertIn("Started with: audit the save loader", txt)
            self.assertIn("Last prompt:  plan slice 1 next", txt)
            self.assertIn("Last reply:", txt)
            self.assertIn("Add chip state", txt)

            compacted_rec = {
                "id": "20261227-005946-cmp",
                "model": "qwen4-gsq",
                "updated_at": "2026-12-27T01:22:16Z",
                "messages": [
                    {
                        "role": "user",
                        "content": "[Compacted conversation summary]\n\n## Summary\n- Audited 6 files\n- Next: implement Samurai Chip Slice 1",
                    },
                    {
                        "role": "assistant",
                        "content": "Understood. I have the summary of our earlier work and am ready to continue.",
                    },
                ],
            }
            s.load_from_record(compacted_rec)
            ctxt = format_resume_summary(s, compacted_rec, color=False)
            self.assertIn("Compacted summary:", ctxt)
            self.assertIn("Audited 6 files", ctxt)
            self.assertIn("implement Samurai Chip Slice 1", ctxt)
            self.assertNotIn("Understood. I have the summary", ctxt)


class TestContextAndCompact(unittest.TestCase):
    def test_context_stats_and_formatted_meter(self):
        with ScriptedServer([{"content": "hello"}]) as srv:
            s = _session(srv, _registry(), context_window=32768)
            s.run_turn("hi", out_stream=io.StringIO(), err_stream=io.StringIO())
            st = s.context_stats()
            txt = s.format_context_status(color=False)
        self.assertEqual(st["context_window"], 32768)
        self.assertEqual(st["last_prompt_tokens"], 10)
        self.assertEqual(st["last_cached_tokens"], 4)
        self.assertEqual(st["last_cache_pct"], 40)
        self.assertEqual(st["user_turns"], 1)
        self.assertIn("32,768 tokens", txt)
        self.assertIn("40% KV cached", txt)

    def test_compact_with_model_preserves_recent_turn_and_resets_cache(self):
        replies = [
            {"content": "Answer 1"},
            {"content": "Answer 2"},
            {"content": "Answer 3"},
            {"content": "Summary: did 1 and 2."},
        ]
        with ScriptedServer(replies) as srv:
            s = _session(srv, _registry(), context_window=32768)
            for i in (1, 2, 3):
                s.run_turn(f"Question {i} " + ("detail " * 40), out_stream=io.StringIO(), err_stream=io.StringIO())
            res = s.compact_with_model(focus="keep file paths")
            reset_calls = [r for r in srv.requests if r["path"] == "/api/reset"]
        self.assertTrue(res["compacted"])
        self.assertEqual(res["mode"], "llm")
        self.assertGreaterEqual(len(reset_calls), 1)
        self.assertIn("Summary: did 1 and 2.", s.messages[1]["content"])
        # Latest user turn (Question 3 + Answer 3) preserved verbatim
        self.assertTrue(any("Question 3" in str(m.get("content") or "") for m in s.messages))
        self.assertTrue(any("Answer 3" in str(m.get("content") or "") for m in s.messages))
        self.assertFalse(any("Question 1" in str(m.get("content") or "") for m in s.messages))

    def test_compact_falls_back_to_heuristic_when_server_fails(self):
        replies = [
            {"content": "Answer 1"},
            {"content": "Answer 2"},
            {"status": 500, "error": "server overloaded"},
        ]
        with ScriptedServer(replies) as srv:
            s = _session(srv, _registry())
            s.run_turn("Q1 " + ("x" * 1000), out_stream=io.StringIO(), err_stream=io.StringIO())
            s.run_turn("Q2", out_stream=io.StringIO(), err_stream=io.StringIO())
            err = io.StringIO()
            res = s.compact_with_model(err_stream=err)
        self.assertEqual(res["mode"], "heuristic")
        self.assertIn("heuristic trim", err.getvalue())


class TestReadlineHistory(unittest.TestCase):
    def test_history_file_uses_fermion_home(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"FERMION_HOME": td}):
                self.assertEqual(history_file(), Path(td) / "collider_history")


if __name__ == "__main__":
    unittest.main()
