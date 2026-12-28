"""Agent loop, chat mode, Ctrl-C, auto-start and doctor tests (mock OpenAI server, no GPU)."""
from __future__ import annotations

import io
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from collider_cli import agent as agent_mod
from collider_cli.agent import (
    SYSTEM_PROMPT_CHAT,
    AgentSession,
    extract_text_tool_calls,
    run_agent_session,
)
from collider_cli.cli import build_parser, main
from collider_cli.client import ColliderClient, ensure_local_server
from collider_cli.tools import ToolRegistry, register_builtin_tools, run_shell_command

REPO_ROOT = Path(__file__).resolve().parent.parent


class ScriptedServer:
    """OpenAI-compatible SSE server that answers each request with the next scripted reply.

    A reply is a dict: {"content": str, "reasoning": str, "tool_calls": [...], "chunk": int,
    "finish_reason": str, "status": int, "error": str, "delay": float}.
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests: list = []
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, code, obj):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path in ("/health", "/api/status"):
                    self._json(200, {"status": "ok", "model": "neutrino-2", "kv_label": "Fermion-KV (Balanced)"})
                elif self.path == "/v1/models":
                    self._json(200, {"object": "list", "data": [{"id": "neutrino-2"}]})
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}")
                outer.requests.append({"path": self.path, "body": body})
                if self.path != "/v1/chat/completions":
                    self._json(200, {"ok": True})
                    return
                r = outer.replies.pop(0) if outer.replies else {"content": "done"}
                if r.get("status"):
                    self._json(r["status"], {"error": {"message": r.get("error", "boom"), "type": "invalid_request_error"}})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def emit(delta, fin=None, extra=None):
                    obj = {"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
                    if extra:
                        obj.update(extra)
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                    self.wfile.flush()

                try:
                    step = max(1, int(r.get("chunk", 7)))
                    for i in range(0, len(r.get("reasoning", "")), step):
                        emit({"reasoning_content": r["reasoning"][i:i + step]})
                    for i in range(0, len(r.get("content", "")), step):
                        emit({"content": r["content"][i:i + step]})
                        if r.get("delay"):
                            time.sleep(r["delay"])
                    if r.get("drop"):
                        return  # the server dies mid-answer: no finish_reason, no [DONE]
                    for idx, tc in enumerate(r.get("tool_calls", [])):
                        args = tc["arguments"]
                        # split arguments across deltas like real streaming servers do
                        emit({"tool_calls": [{"index": idx, "id": tc.get("id", f"call_{idx}"), "type": "function",
                                              "function": {"name": tc["name"], "arguments": args[: len(args) // 2]}}]})
                        emit({"tool_calls": [{"index": idx, "function": {"arguments": args[len(args) // 2:]}}]})
                    if r.get("error"):
                        emit({}, extra={"error": {"message": r["error"]}})
                    fin = r.get("finish_reason") or ("tool_calls" if r.get("tool_calls") else "stop")
                    final = {"usage": {"prompt_tokens": 10, "completion_tokens": 5},
                             "fermion_stats": {"prompt_tokens": 10, "cached_tokens": 4, "completion_tokens": 5}}
                    final.update(r.get("final_extra") or {})
                    emit({}, fin, final)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.base_url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"

    def __enter__(self):
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()

    def chat_bodies(self):
        return [r["body"] for r in self.requests if r["path"] == "/v1/chat/completions"]


def _registry():
    reg = ToolRegistry()
    register_builtin_tools(reg)
    return reg


def _session(srv, reg=None, **kw):
    return AgentSession(ColliderClient(base_url=srv.base_url), reg, **kw)


class TestChatMode(unittest.TestCase):
    def test_chat_mode_prompt_promises_no_tools_and_sends_none(self):
        with ScriptedServer([{"content": "Hi there."}]) as srv:
            s = _session(srv, None)
            out = io.StringIO()
            s.run_turn("hi", out_stream=out, err_stream=out)
            body = srv.chat_bodies()[0]
        self.assertNotIn("tools", body)
        sys_prompt = body["messages"][0]["content"]
        self.assertTrue(sys_prompt.startswith(SYSTEM_PROMPT_CHAT))
        self.assertIn("no tools", sys_prompt)
        self.assertNotIn("using your tools", sys_prompt)
        self.assertNotIn("read_file", sys_prompt)

    def test_agent_mode_prompt_mentions_tools(self):
        with ScriptedServer([{"content": "ok"}]) as srv:
            s = _session(srv, _registry())
            s.run_turn("hi", out_stream=io.StringIO(), err_stream=io.StringIO())
            body = srv.chat_bodies()[0]
        self.assertEqual(len(body["tools"]), 6)
        self.assertIn("read_file", body["messages"][0]["content"])

    def test_chat_subcommand_defaults_to_no_tools(self):
        args = build_parser().parse_args(["chat"])
        self.assertTrue(args.no_tools)
        args = build_parser().parse_args(["cli"])
        self.assertFalse(args.no_tools)

    def test_chat_mode_never_prints_raw_tool_json(self):
        raw = '{"name": "run_shell_command", "arguments": {"command": "ls -la"}}'
        with ScriptedServer([{"content": raw}]) as srv:
            s = _session(srv, None)
            out = io.StringIO()
            s.run_turn("list files", out_stream=out, err_stream=out)
        text = out.getvalue()
        self.assertNotIn('"arguments"', text)
        self.assertIn("tools are off in chat mode", text)
        self.assertIn("run_shell_command", text)


class TestTextToolCalls(unittest.TestCase):
    def test_extract_variants(self):
        self.assertEqual(extract_text_tool_calls('{"name":"list_dir","arguments":{"path":"."}}')[0]["name"], "list_dir")
        self.assertEqual(json.loads(extract_text_tool_calls('```json\n{"name":"read_file","args":{"path":"a"}}\n```')[0]["arguments"]), {"path": "a"})
        self.assertEqual(len(extract_text_tool_calls('[{"name":"a","arguments":{}},{"name":"b","arguments":{}}]')), 2)
        self.assertEqual(extract_text_tool_calls('{"tool_calls":[{"function":{"name":"x","arguments":"{\\"k\\":1}"}}]}')[0]["name"], "x")
        self.assertEqual(extract_text_tool_calls('{"name": "Bob", "age": 3}'), [])  # flat form, unknown tool
        self.assertEqual(extract_text_tool_calls('{"name": "read_file", "path": "a"}', {"read_file"})[0]["name"], "read_file")
        self.assertEqual(extract_text_tool_calls('{"type": "object"}'), [])
        self.assertEqual(extract_text_tool_calls('Here is JSON: {"name":"x","arguments":{}}'), [])
        self.assertEqual(extract_text_tool_calls('{"name":"list_dir","arguments":{"path":'), [])

    def test_prefix_state(self):
        st = agent_mod._toolish_prefix_state
        self.assertEqual(st("Hello"), "release")
        self.assertEqual(st("```python\nprint(1)"), "release")
        self.assertEqual(st("```"), "hold")
        self.assertEqual(st('{"na'), "hold")
        self.assertEqual(st('{"result": 1}'), "release")
        self.assertEqual(st("  "), "hold")

    def test_agent_runs_tool_call_written_as_text(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "marker.txt").write_text("x")
            raw = '{"name": "list_dir", "arguments": {"path": "."}}'
            with ScriptedServer([{"content": raw}, {"content": "There is marker.txt."}]) as srv:
                s = _session(srv, _registry(), cwd=td)
                out, err = io.StringIO(), io.StringIO()
                res = s.run_turn("what files?", out_stream=out, err_stream=err)
                bodies = srv.chat_bodies()
        self.assertEqual(res["tools"], ["list_dir"])
        self.assertNotIn('"arguments"', out.getvalue())
        self.assertIn("There is marker.txt.", out.getvalue())
        tool_msg = [m for m in bodies[1]["messages"] if m["role"] == "tool"][0]
        self.assertIn("marker.txt", tool_msg["content"])

    def test_agent_unknown_text_tool_gets_error_listing_tools(self):
        raw = '{"name": "run_shell_command", "arguments": {"command": "ls"}}'
        with ScriptedServer([{"content": raw}, {"content": "Sorry, using terminal next time."}]) as srv:
            s = _session(srv, _registry())
            out = io.StringIO()
            s.run_turn("ls", out_stream=out, err_stream=out)
            bodies = srv.chat_bodies()
        tool_msg = [m for m in bodies[1]["messages"] if m["role"] == "tool"][0]
        self.assertIn("Unknown tool", tool_msg["content"])
        self.assertIn("terminal", tool_msg["content"])
        self.assertNotIn('"command": "ls"}}', out.getvalue())

    def test_malformed_tool_json_is_printed_not_swallowed(self):
        raw = '{"name": "list_dir", "arguments": {"path": '
        with ScriptedServer([{"content": raw}]) as srv:
            s = _session(srv, _registry())
            out = io.StringIO()
            res = s.run_turn("x", out_stream=out, err_stream=out)
        self.assertEqual(res["tools"], [])
        self.assertIn(raw, out.getvalue())

    def test_normal_answers_stream_immediately_and_code_blocks_print(self):
        with ScriptedServer([{"content": "```python\nprint('hi')\n```\nDone."}]) as srv:
            s = _session(srv, _registry())
            out = io.StringIO()
            s.run_turn("code", out_stream=out, err_stream=out)
        self.assertIn("print('hi')", out.getvalue())


class TestToolLoop(unittest.TestCase):
    def test_streamed_split_tool_call_deltas_and_multiple_calls(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "a.txt").write_text("alpha\n")
            replies = [
                {"reasoning": "think", "tool_calls": [
                    {"name": "read_file", "arguments": json.dumps({"path": "a.txt"})},
                    {"name": "list_dir", "arguments": json.dumps({"path": "."})},
                ]},
                {"content": "a.txt says alpha"},
            ]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td)
                res = s.run_turn("read", out_stream=io.StringIO(), err_stream=io.StringIO())
                bodies = srv.chat_bodies()
        self.assertEqual(res["tools"], ["read_file", "list_dir"])
        tool_msgs = [m for m in bodies[1]["messages"] if m["role"] == "tool"]
        self.assertEqual(tool_msgs[0]["content"], "alpha\n")
        ids = [tc["id"] for tc in bodies[1]["messages"][2]["tool_calls"]]
        self.assertEqual(len(set(ids)), 2)

    def test_server_error_rolls_back_turn(self):
        with ScriptedServer([{"status": 400, "error": "Prompt too long"}, {"content": "fine"}]) as srv:
            s = _session(srv, None)
            with self.assertRaises(RuntimeError) as cm:
                s.run_turn("x", out_stream=io.StringIO(), err_stream=io.StringIO())
            self.assertIn("Prompt too long", str(cm.exception))
            self.assertEqual(len(s.messages), 1)
            s.run_turn("y", out_stream=io.StringIO(), err_stream=io.StringIO())
            self.assertEqual([m["role"] for m in s.messages], ["system", "user", "assistant"])

    def test_server_dying_mid_answer_is_reported(self):
        with ScriptedServer([{"content": "partial answ", "drop": True}, {"content": "ok"}]) as srv:
            s = _session(srv, None)
            with self.assertRaises(RuntimeError) as cm:
                s.run_turn("x", out_stream=io.StringIO(), err_stream=io.StringIO())
            self.assertIn("Lost connection", str(cm.exception))
            self.assertEqual(len(s.messages), 1)  # the broken turn is not kept

    def test_cache_label_on_nvidia(self):
        from collider_cli import client as client_mod
        with mock.patch.object(client_mod.sys, "platform", "linux"):
            self.assertEqual(client_mod.local_cache_label("auto"), "BF16 or Fermion-KV 4-bit cache (whichever fits the GPU)")
            self.assertEqual(client_mod.local_cache_label("fp16"), "BF16 cache")
            self.assertEqual(client_mod.local_cache_label("compact"), "Fermion-KV 4-bit cache")
        with mock.patch.object(client_mod.sys, "platform", "darwin"), mock.patch("platform.machine", return_value="arm64"):
            self.assertEqual(client_mod.local_cache_label("auto"), "Fermion-KV (Balanced)")

    def test_ctx_parsing(self):
        from collider_cli.client import parse_ctx_tokens
        self.assertEqual(parse_ctx_tokens("1M"), 1048576)
        self.assertEqual(parse_ctx_tokens("512K"), 524288)
        self.assertEqual(parse_ctx_tokens("256k"), 262144)
        self.assertEqual(parse_ctx_tokens("131k"), 131072)
        with self.assertRaises(ValueError):
            parse_ctx_tokens("big")

    def test_effort_xhigh_accepted(self):
        args = build_parser().parse_args(["cli", "--effort", "xhigh"])
        self.assertEqual(args.effort, "xhigh")
        with ScriptedServer([{"content": "ok"}]) as srv:
            s = _session(srv, None, effort="xhigh")
            s.run_turn("x", out_stream=io.StringIO(), err_stream=io.StringIO())
            self.assertEqual(srv.chat_bodies()[0]["reasoning_effort"], "xhigh")

    def test_tool_call_cut_by_token_limit_is_not_run(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "marker.txt").write_text("x")
            cut = {"tool_calls": [{"name": "list_dir", "arguments": '{"path": "./mark'}], "finish_reason": "length"}
            with ScriptedServer([cut, {"content": "never asked"}]) as srv:
                s = _session(srv, _registry(), cwd=td, max_tokens=5)
                out = io.StringIO()
                res = s.run_turn("what files?", out_stream=out, err_stream=out)
                n_chat = len([r for r in srv.requests if r["path"] == "/v1/chat/completions"])
        self.assertEqual(res["tools"], [])
        self.assertIn("cut off a tool call (list_dir); it was not run", out.getvalue())
        self.assertEqual(n_chat, 1)

    def test_length_finish_is_reported(self):
        with ScriptedServer([{"content": "partial", "finish_reason": "length"}]) as srv:
            s = _session(srv, None, max_tokens=5)
            out = io.StringIO()
            s.run_turn("x", out_stream=out, err_stream=out)
        self.assertIn("5-token limit", out.getvalue())


class TestThinkingDisplay(unittest.TestCase):
    def test_flags(self):
        p = build_parser()
        self.assertTrue(p.parse_args(["cli"]).show_thinking)
        self.assertTrue(p.parse_args(["chat"]).show_thinking)
        self.assertFalse(p.parse_args(["cli", "--hide-thinking"]).show_thinking)
        self.assertFalse(p.parse_args(["chat", "--hide-thinking"]).show_thinking)
        self.assertTrue(p.parse_args(["cli", "--show-thinking"]).show_thinking)
        self.assertNotIn("--show-thinking", p._subparsers._group_actions[0].choices["cli"].format_help())

    def test_thinking_shown_by_default_then_answer_and_stats(self):
        with ScriptedServer([{"reasoning": "\nFirst idea.\nSecond idea.", "content": "The answer is 4."}]) as srv:
            s = _session(srv, None)
            out = io.StringIO()
            s.run_turn("2+2?", interactive=True, out_stream=out, err_stream=out)
        text = out.getvalue()
        self.assertIn("thinking…", text)
        self.assertIn("┊ First idea.\n", text)
        self.assertIn("┊ Second idea.\n", text)
        self.assertIn("thought for", text)
        self.assertLess(text.index("thought for"), text.index("The answer is 4."))
        self.assertIn("in (", text.splitlines()[-1])  # stats line last, on its own line
        self.assertNotIn("Second idea.The answer", text)

    def test_hidden_thinking(self):
        with ScriptedServer([{"reasoning": "secret plan", "content": "ok"}]) as srv:
            s = _session(srv, None, show_thinking=False)
            out = io.StringIO()
            s.run_turn("x", interactive=True, out_stream=out, err_stream=out)
        self.assertNotIn("secret plan", out.getvalue())
        self.assertNotIn("thinking…", out.getvalue())

    def test_one_shot_thinking_goes_to_stderr(self):
        with ScriptedServer([{"reasoning": "plan", "content": "ok"}]) as srv:
            s = _session(srv, None)
            out, err = io.StringIO(), io.StringIO()
            s.run_turn("x", interactive=False, out_stream=out, err_stream=err)
        self.assertEqual(out.getvalue().strip(), "ok")
        self.assertIn("plan", err.getvalue())

    def test_thinking_then_tool_call_display(self):
        with tempfile.TemporaryDirectory() as td:
            replies = [{"reasoning": "I should list the dir", "tool_calls": [{"name": "list_dir", "arguments": "{}"}]},
                       {"reasoning": "now answer", "content": "Empty."}]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td)
                out = io.StringIO()
                s.run_turn("ls", interactive=True, out_stream=out, err_stream=out)
        lines = out.getvalue().splitlines()
        tool_line = [ln for ln in lines if "⚙ list_dir" in ln]
        self.assertEqual(len(tool_line), 1)
        self.assertTrue(tool_line[0].lstrip().startswith("⚙"))
        self.assertEqual(out.getvalue().count("thought for"), 2)
        self.assertIn("in (", lines[-1])

    def test_ctrl_c_during_thinking(self):
        def stream(self, **kw):
            kw["on_thinking"]("thinking hard")
            raise KeyboardInterrupt

        with mock.patch.object(ColliderClient, "stream_chat_completion", stream):
            with ScriptedServer([]) as srv:
                s = _session(srv, None)
                out = io.StringIO()
                with self.assertRaises(KeyboardInterrupt):
                    s.run_turn("x", interactive=True, out_stream=out, err_stream=out)
        self.assertEqual([m["role"] for m in s.messages], ["system"])


class TestCtrlC(unittest.TestCase):
    def _run_repl(self, inputs, srv_replies=None, reg=None):
        it = iter(inputs)

        def fake_input(_prompt=""):
            v = next(it)
            if isinstance(v, BaseException) or (isinstance(v, type) and issubclass(v, BaseException)):
                raise v
            return v

        with ScriptedServer(srv_replies or []) as srv:
            client = ColliderClient(base_url=srv.base_url)
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(out):
                rc = run_agent_session(client, reg, interactive=True, input_fn=fake_input)
        return rc, out.getvalue()

    def test_double_ctrl_c_at_prompt_exits(self):
        rc, text = self._run_repl([KeyboardInterrupt, KeyboardInterrupt])
        self.assertEqual(rc, 0)
        self.assertIn("Ctrl-C again to exit", text)
        self.assertIn("Goodbye", text)

    def test_single_ctrl_c_then_slow_second_does_not_exit(self):
        with mock.patch.object(agent_mod, "CTRL_C_EXIT_WINDOW_S", 0.0):
            rc, text = self._run_repl([KeyboardInterrupt, KeyboardInterrupt, EOFError])
        self.assertEqual(rc, 0)
        self.assertEqual(text.count("Ctrl-C again to exit"), 2)

    def test_ctrl_d_exits(self):
        rc, text = self._run_repl([EOFError])
        self.assertEqual(rc, 0)
        self.assertIn("Goodbye", text)

    def test_ctrl_c_during_generation_interrupts_turn_and_keeps_repl(self):
        calls = {"n": 0}
        real = ColliderClient.stream_chat_completion

        def flaky(self, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise KeyboardInterrupt
            return real(self, **kw)

        with mock.patch.object(ColliderClient, "stream_chat_completion", flaky):
            rc, text = self._run_repl(["first question", "second question", "/exit"], [{"content": "second answer"}])
        self.assertEqual(rc, 0)
        self.assertIn("[interrupted]", text)
        self.assertIn("second answer", text)

    def test_interrupted_tool_call_history_is_repaired(self):
        with ScriptedServer([{"tool_calls": [{"name": "terminal", "arguments": json.dumps({"command": "sleep 5"})}]}]) as srv:
            s = _session(srv, _registry())
            with mock.patch("collider_cli.tools.run_shell_command", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    s.run_turn("run it", out_stream=io.StringIO(), err_stream=io.StringIO())
        # nothing finished: the interrupted question is dropped
        self.assertEqual([m["role"] for m in s.messages], ["system"])

    def test_interrupt_after_a_tool_ran_closes_the_turn(self):
        with tempfile.TemporaryDirectory() as td:
            replies = [
                {"tool_calls": [{"name": "list_dir", "arguments": "{}"}]},
                {"tool_calls": [{"name": "terminal", "arguments": json.dumps({"command": "sleep 5"})}]},
                {"content": "fresh answer"},
            ]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td)
                with mock.patch("collider_cli.tools.run_shell_command", side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        s.run_turn("do work", out_stream=io.StringIO(), err_stream=io.StringIO())
                roles = [m["role"] for m in s.messages]
                self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"])
                self.assertIn("interrupted", s.messages[5]["content"])
                self.assertEqual(s.messages[-1]["content"], AgentSession.INTERRUPTED_NOTE)
                s.run_turn("new question", out_stream=io.StringIO(), err_stream=io.StringIO())
                last_req = srv.chat_bodies()[-1]["messages"]
        self.assertEqual(last_req[-1], {"role": "user", "content": "new question"})
        self.assertEqual(last_req[-2]["content"], AgentSession.INTERRUPTED_NOTE)

    def test_interrupted_question_is_not_resent(self):
        calls = {"n": 0}
        real = ColliderClient.stream_chat_completion

        def flaky(self, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                kw["on_thinking"]("half a thought")
                raise KeyboardInterrupt
            return real(self, **kw)

        with ScriptedServer([{"content": "answer two"}]) as srv:
            s = _session(srv, None)
            with mock.patch.object(ColliderClient, "stream_chat_completion", flaky):
                with self.assertRaises(KeyboardInterrupt):
                    s.run_turn("question one", out_stream=io.StringIO(), err_stream=io.StringIO())
                s.run_turn("question two", out_stream=io.StringIO(), err_stream=io.StringIO())
            sent = srv.chat_bodies()[0]["messages"]
        self.assertNotIn("question one", json.dumps(sent))
        self.assertEqual(sent[-1]["content"], "question two")

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_ctrl_c_kills_running_shell_command_and_children(self):
        with tempfile.TemporaryDirectory() as td:
            pidfile = Path(td, "child.pid")
            cmd = f"sleep 60 & echo $! > {pidfile}; wait"
            timer = threading.Timer(1.0, lambda: os.kill(os.getpid(), signal.SIGINT))
            t0 = time.time()
            timer.start()
            with self.assertRaises(KeyboardInterrupt):
                run_shell_command(cmd, td, 30)
            self.assertLess(time.time() - t0, 10)
            child = int(pidfile.read_text().strip())
            time.sleep(0.3)
            alive = True
            try:
                os.kill(child, 0)
                # zombie or gone? check state via ps
                st = subprocess.run(["ps", "-o", "stat=", "-p", str(child)], capture_output=True, text=True).stdout.strip()
                alive = bool(st) and not st.startswith("Z")
            except ProcessLookupError:
                alive = False
            self.assertFalse(alive, "background child of the tool command survived Ctrl-C")

    def test_shell_command_timeout_and_no_stdin(self):
        with tempfile.TemporaryDirectory() as td:
            res = run_shell_command("cat; echo done", td, 5)
            self.assertEqual(res["exit_code"], 0)
            self.assertIn("done", res["stdout"])
            res = run_shell_command("sleep 30", td, 1)
            self.assertTrue(res["timed_out"])
            self.assertIsNone(res["exit_code"])


def _write_fake_fermion(bindir: Path, doctor_json: dict, serve_ok: bool = True) -> Path:
    """A stand-in `fermion` command: `doctor --json` prints a report, `serve` runs a tiny OpenAI server."""
    script = bindir / "fermion"
    script.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, sys, os
        args = sys.argv[1:]
        if args[:1] == ["doctor"]:
            print(r'''{json.dumps(doctor_json)}''')
            sys.exit(0)
        if args[:1] == ["serve"]:
            if not {serve_ok!r}:
                print("[Neutrino-2] no NVIDIA GPU found (CUDA is not available to PyTorch). CPU-only Linux is not supported in this release.", file=sys.stderr)
                sys.exit(1)
            port = int(args[args.index("--port") + 1])
            with open(os.environ["FAKE_FERMION_PIDFILE"], "w") as f:
                f.write(str(os.getpid()))
            from http.server import BaseHTTPRequestHandler, HTTPServer
            class H(BaseHTTPRequestHandler):
                def log_message(self, *a): pass
                def do_GET(self):
                    raw = json.dumps({{"status": "ok", "model": "neutrino-2"}}).encode()
                    self.send_response(200); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
            HTTPServer(("127.0.0.1", port), H).serve_forever()
        sys.exit(2)
        """))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


UNAVAILABLE = {"ok": True, "checks": [{"check": "neutrino2_runtime", "ok": True, "status": "unavailable",
                                        "detail": "not available: no NVIDIA GPU found (CUDA is not available to PyTorch) (speech models still work)"}]}
AVAILABLE = {"ok": True, "checks": [{"check": "neutrino2_runtime", "ok": True, "status": "ok", "detail": "NVIDIA L4 (23.7 GB)"}]}


@unittest.skipUnless(os.name == "posix", "fake fermion script needs a POSIX shebang")
class TestDoctorAndAutostart(unittest.TestCase):
    def _env(self, bindir):
        return mock.patch.dict(os.environ, {"PATH": f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"})

    def _doctor(self, report):
        with tempfile.TemporaryDirectory() as td:
            _write_fake_fermion(Path(td), report)
            port = _free_port()
            out = io.StringIO()
            with self._env(td), redirect_stdout(out):
                rc = main(["doctor", "--base-url", f"http://127.0.0.1:{port}/v1", "--json"])
        return rc, json.loads(out.getvalue())

    def test_doctor_reports_unsupported_machine(self):
        rc, rep = self._doctor(UNAVAILABLE)
        self.assertEqual(rc, 1)
        self.assertFalse(rep["ok"])
        eng = [c for c in rep["checks"] if c["check"] == "neutrino2_engine"][0]
        self.assertFalse(eng["ok"])
        self.assertIn("cannot run on this machine", eng["detail"])
        self.assertIn("no NVIDIA GPU", eng["detail"])

    def test_doctor_ok_on_supported_machine(self):
        rc, rep = self._doctor(AVAILABLE)
        self.assertEqual(rc, 0)
        self.assertTrue(rep["ok"])

    def test_doctor_missing_runtime_is_not_ok(self):
        port = _free_port()
        out = io.StringIO()
        with mock.patch("collider_cli.cli.find_fermion_command", return_value=None), redirect_stdout(out):
            rc = main(["doctor", "--base-url", f"http://127.0.0.1:{port}/v1", "--json"])
        rep = json.loads(out.getvalue())
        self.assertEqual(rc, 1)
        rt = [c for c in rep["checks"] if c["check"] == "fermion_runtime"][0]
        self.assertFalse(rt["ok"])
        self.assertIn("not installed", rt["detail"])

    def test_fermion_next_to_python_wins_over_path(self):
        from collider_cli import client as client_mod
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as other:
            own = _write_fake_fermion(Path(td), AVAILABLE)
            _write_fake_fermion(Path(other), AVAILABLE)
            with mock.patch.object(client_mod.sys, "executable", str(Path(td, "python"))), self._env(other):
                self.assertEqual(client_mod.find_fermion_command(), [str(own)])

    def test_autostart_failure_shows_reason_not_traceback(self):
        with tempfile.TemporaryDirectory() as td:
            _write_fake_fermion(Path(td), AVAILABLE, serve_ok=False)
            port = _free_port()
            err = io.StringIO()
            with self._env(td), mock.patch.dict(os.environ, {"FERMION_HOME": td, "FAKE_FERMION_PIDFILE": str(Path(td, "pid"))}), redirect_stderr(err), redirect_stdout(io.StringIO()):
                rc = main(["--base-url", f"http://127.0.0.1:{port}/v1", "hello"])
        self.assertEqual(rc, 1)
        self.assertIn("no NVIDIA GPU found", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_autostarted_server_is_stopped_on_exit(self):
        with tempfile.TemporaryDirectory() as td:
            _write_fake_fermion(Path(td), AVAILABLE)
            pidfile = Path(td, "serve.pid")
            port = _free_port()
            client = ColliderClient(base_url=f"http://127.0.0.1:{port}/v1")
            with self._env(td), mock.patch.dict(os.environ, {"FERMION_HOME": td, "FAKE_FERMION_PIDFILE": str(pidfile)}), redirect_stderr(io.StringIO()):
                managed = ensure_local_server(client, startup_timeout=30)
            self.assertIsNotNone(managed.process)
            self.assertIsNotNone(client.status())
            managed.stop()
            self.assertIsNotNone(managed.process.poll())
            self.assertIsNone(client.status(timeout=0.5))

    def test_ctrl_c_while_autostarting_stops_server(self):
        with tempfile.TemporaryDirectory() as td:
            _write_fake_fermion(Path(td), AVAILABLE)
            port = _free_port()
            client = ColliderClient(base_url=f"http://127.0.0.1:{port}/v1")
            started = {}
            real_popen = subprocess.Popen

            def spy(*a, **k):
                p = real_popen(*a, **k)
                started["p"] = p
                return p

            calls = {"n": 0}
            real_status = ColliderClient.status

            def status(self, timeout=1.5):
                calls["n"] += 1
                if calls["n"] >= 3:
                    raise KeyboardInterrupt
                return None

            with self._env(td), mock.patch.dict(os.environ, {"FERMION_HOME": td, "FAKE_FERMION_PIDFILE": str(Path(td, "pid"))}), \
                    mock.patch("collider_cli.client.subprocess.Popen", side_effect=spy), \
                    mock.patch.object(ColliderClient, "status", status), redirect_stderr(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt):
                    ensure_local_server(client, startup_timeout=30)
            self.assertIsNotNone(started["p"].poll())


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(os.name == "posix", "pty")
class TestPaste(unittest.TestCase):
    def test_multiline_paste_is_one_message(self):
        import pty, select as _sel
        with tempfile.TemporaryDirectory() as fermion_tmp, ScriptedServer([{"content": "got it"}]) as srv:
            pid, fd = pty.fork()
            if pid == 0:
                os.environ["FERMION_HOME"] = fermion_tmp
                os.execv(sys.executable, [sys.executable, "-c",
                         f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); from collider_cli.cli import main; "
                         f"sys.exit(main(['chat', '--no-autostart', '--base-url', {srv.base_url!r}]))"])
            buf = b""

            def until(pat, t=20):
                nonlocal buf
                end = time.time() + t
                while time.time() < end:
                    r, _, _ = _sel.select([fd], [], [], 0.1)
                    if r:
                        try:
                            buf += os.read(fd, 4096)
                        except OSError:
                            return False
                        if pat.encode() in buf:
                            return True
                return False

            self.assertTrue(until("❯"))
            os.write(fd, b"line one\rline two\rline three\r")
            self.assertTrue(until("got it"))
            os.write(fd, b"/exit\r")
            until("Goodbye", 10)
            os.waitpid(pid, 0)
        bodies = srv.chat_bodies()
        self.assertEqual(len(bodies), 1)
        self.assertEqual(bodies[0]["messages"][-1]["content"], "line one\nline two\nline three")


class TestLongerTasks(unittest.TestCase):
    def test_flooding_command_is_stopped(self):
        with tempfile.TemporaryDirectory() as td:
            t0 = time.time()
            res = run_shell_command("yes", td, 30, max_bytes=100_000)
            self.assertLess(time.time() - t0, 10)
            self.assertTrue(res["flooded"])
            self.assertLessEqual(len(res["stdout"]), 100_100)
            self.assertIn("command was stopped", res["stderr"])

    def test_edit_file_needs_a_unique_match(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "a.py")
            f.write_text("x = 1\nx = 1\n")
            out = json.loads(reg.execute("edit_file", {"path": "a.py", "old_text": "x = 1", "new_text": "x = 2"}, td))
            self.assertIn("appears 2 times", out["error"])
            self.assertEqual(f.read_text(), "x = 1\nx = 1\n")
            out = json.loads(reg.execute("edit_file", {"path": "a.py", "old_text": "x = 1", "new_text": "x = 2", "replace_all": True}, td))
            self.assertEqual(out["replacements"], 2)
            self.assertEqual(f.read_text(), "x = 2\nx = 2\n")

    def _write_outside(self, **kw):
        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as other:
            target = Path(other, "x.txt")
            replies = [{"tool_calls": [{"name": "write_file", "arguments": json.dumps({"path": str(target), "content": "hi"})}]},
                       {"content": "done"}]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=ws, **kw)
                if "confirm" in kw:
                    s.confirm = kw["confirm"]
                s.run_turn("write it", out_stream=io.StringIO(), err_stream=io.StringIO())
                tool_msg = [m for m in s.messages if m["role"] == "tool"][0]["content"]
            return target.exists(), tool_msg

    def test_writes_outside_workspace_need_permission(self):
        written, msg = self._write_outside()
        self.assertFalse(written)
        self.assertIn("outside the workspace", msg)
        written, _ = self._write_outside(allow_outside_workspace=True)
        self.assertTrue(written)

    def test_interactive_confirm(self):
        with tempfile.TemporaryDirectory() as ws, tempfile.TemporaryDirectory() as other:
            target = Path(other, "y.txt")
            replies = [{"tool_calls": [{"name": "write_file", "arguments": json.dumps({"path": str(target), "content": "hi"})}]},
                       {"content": "done"}]
            asked = []
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=ws)
                s.confirm = lambda q: (asked.append(q), "y")[1]
                s.run_turn("write it", out_stream=io.StringIO(), err_stream=io.StringIO())
            self.assertTrue(target.exists())
            self.assertIn(str(target.resolve()), asked[0])

    def test_inside_workspace_needs_no_permission(self):
        with tempfile.TemporaryDirectory() as ws:
            replies = [{"tool_calls": [{"name": "write_file", "arguments": json.dumps({"path": "sub/z.txt", "content": "hi"})}]},
                       {"content": "done"}]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=ws)
                s.run_turn("write it", out_stream=io.StringIO(), err_stream=io.StringIO())
            self.assertTrue(Path(ws, "sub", "z.txt").exists())

    def test_context_overflow_trims_old_tool_output_and_retries(self):
        replies = [{"status": 400, "error": "Prompt length 40000 exceeds active context window 32768."}, {"content": "fits now"}]
        with ScriptedServer(replies) as srv:
            s = _session(srv, _registry())
            for i in range(5):
                s.messages += [{"role": "user", "content": f"q{i}"},
                               {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                               {"role": "tool", "tool_call_id": f"c{i}", "name": "read_file", "content": "x" * 1000},
                               {"role": "assistant", "content": "ok"}]
            err = io.StringIO()
            res = s.run_turn("next", out_stream=io.StringIO(), err_stream=err)
            self.assertEqual(res["content"], "fits now")
            self.assertIn("context full", err.getvalue())
            trimmed = [m for m in srv.chat_bodies()[-1]["messages"] if m.get("role") == "tool" and m["content"].endswith(AgentSession.TRIMMED_NOTE)]
            self.assertGreaterEqual(len(trimmed), 1)

    def test_context_overflow_with_nothing_to_trim_explains(self):
        with ScriptedServer([{"status": 400, "error": "Prompt length 40000 exceeds active context window 32768."}]) as srv:
            s = _session(srv, None)
            with self.assertRaises(RuntimeError) as cm:
                s.run_turn("huge", out_stream=io.StringIO(), err_stream=io.StringIO())
            self.assertIn("/clear", str(cm.exception))
