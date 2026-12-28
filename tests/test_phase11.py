"""Phase 11 tests: Lifecycle hooks (hooks.json), zero-key web_search, and /stats telemetry."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from collider_cli.agent import AgentSession, run_agent_session
from collider_cli.cli import build_parser
from collider_cli.client import ColliderClient
from collider_cli.config import clear_session_repo_trust, set_session_repo_trust
from collider_cli.hooks import HookRunner, HookSpec, load_hooks
from collider_cli.tools import ToolRegistry, parse_ddg_lite_html, register_builtin_tools

from test_agent_cli import ScriptedServer, _registry


def _tc(name: str, **args) -> dict:
    return {"name": name, "arguments": json.dumps(args)}


class TestLifecycleHooks(unittest.TestCase):
    def test_load_hooks_from_project_and_user_config(self):
        with tempfile.TemporaryDirectory() as td:
            xdg = Path(td, "xdg")
            user_dir = xdg / "collider"
            user_dir.mkdir(parents=True)
            (user_dir / "hooks.json").write_text(
                json.dumps({"pre_tool": [{"match": "terminal", "command": "echo user-pre"}]}),
                encoding="utf-8",
            )
            proj = Path(td, "proj")
            (proj / ".collider").mkdir(parents=True)
            (proj / ".collider" / "hooks.json").write_text(
                json.dumps({"post_tool": [{"match": "edit_file|write_file", "command": "echo proj-post"}]}),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg)}):
                untrusted = load_hooks(cwd=proj)
                set_session_repo_trust(proj, True)
                try:
                    runner = load_hooks(cwd=proj)
                finally:
                    clear_session_repo_trust()
            # a repository's own hooks only load once that repository is trusted
            self.assertEqual([h.source for h in untrusted.hooks], ["user"])
            self.assertTrue(runner.active)
            self.assertEqual(len(runner.hooks), 2)
            self.assertEqual(runner.hooks[0].source, "user")
            self.assertEqual(runner.hooks[1].source, "project")
            self.assertTrue(runner.hooks[1].matches("edit_file"))
            self.assertTrue(runner.hooks[1].matches("write_file"))
            self.assertFalse(runner.hooks[1].matches("read_file"))

    def test_pre_tool_block_and_post_tool_feedback_in_session(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td, "safe.txt")
            target.write_text("hello\n", encoding="utf-8")
            secret = Path(td, ".env")
            secret.write_text("TOKEN=123\n", encoding="utf-8")

            # pre_tool blocks writes to `.env`; post_tool emits a lint note on `write_file`/`edit_file`
            pre_cmd = (
                f'"{sys.executable}" -c '
                '"import os, sys; p = os.environ.get(\'COLLIDER_TOOL_PATH\', \'\'); '
                'sys.exit(2) if p.endswith(\'.env\') else sys.exit(0)"'
            )
            post_cmd = (
                f'"{sys.executable}" -c '
                '"import os; print(\'checked:\' + os.environ.get(\'COLLIDER_TOOL_NAME\', \'\') + \':\' + os.environ.get(\'COLLIDER_TOOL_PATH\', \'\'))"'
            )
            runner = HookRunner(
                [
                    HookSpec(event="pre_tool", match="write_file|edit_file", command=pre_cmd),
                    HookSpec(event="post_tool", match="edit_file", command=post_cmd),
                ]
            )
            replies = [
                # Step 1: blocked attempt on .env
                {"tool_calls": [_tc("write_file", path=".env", content="TOKEN=hacked\n")]},
                # Step 2: allowed edit on safe.txt (triggers post_tool feedback)
                {"tool_calls": [_tc("edit_file", path="safe.txt", old_text="hello", new_text="world")]},
                # Step 3: done
                {"content": "Updated safe.txt only."},
            ]
            with ScriptedServer(replies) as srv:
                s = AgentSession(
                    ColliderClient(base_url=srv.base_url),
                    _registry(),
                    cwd=td,
                    hook_runner=runner,
                )
                res = s.run_turn("update files", out_stream=io.StringIO(), err_stream=io.StringIO())

            self.assertEqual(res["content"], "Updated safe.txt only.")
            # .env was untouched because pre_tool exited 2
            self.assertEqual(secret.read_text(encoding="utf-8"), "TOKEN=123\n")
            # safe.txt was edited
            self.assertEqual(target.read_text(encoding="utf-8"), "world\n")
            tool_msgs = [m["content"] for m in s.messages if m.get("role") == "tool"]
            self.assertEqual(len(tool_msgs), 2)
            self.assertIn("blocked by pre_tool hook", tool_msgs[0])
            self.assertIn("checked:edit_file:safe.txt", tool_msgs[1])


class TestWebSearch(unittest.TestCase):
    def test_parse_ddg_lite_html_unwraps_redirects_and_snippets(self):
        html = """
        <html><body><table>
          <tr><td><a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F&amp;rut=abc">Python 3 Docs</a></td></tr>
          <tr><td class="result-snippet">Official Python 3 documentation &amp; stdlib reference.</td></tr>
          <tr><td><a class="result-link" href="https://example.org/guide">Example Guide</a></td></tr>
          <tr><td class="result-snippet">A concise example guide.</td></tr>
        </table></body></html>
        """
        items = parse_ddg_lite_html(html, max_results=5)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["title"], "Python 3 Docs")
        self.assertEqual(items[0]["url"], "https://docs.python.org/3/")
        self.assertIn("stdlib reference", items[0]["snippet"])
        self.assertEqual(items[1]["url"], "https://example.org/guide")

    def test_web_search_tool_supports_searxng_json_and_html_endpoints(self):
        class _SearchHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                if self.path.startswith("/json"):
                    payload = json.dumps(
                        {
                            "results": [
                                {"title": "Fermion Collider", "url": "https://github.com/fermionresearch/collider", "content": "Zero-dep agent CLI."}
                            ]
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    body = (
                        '<table><tr><td><a class="result-link" href="https://example.com/a">HTML Result</a></td></tr>'
                        '<tr><td class="result-snippet">Snippet from HTML.</td></tr></table>'
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), _SearchHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            reg = ToolRegistry()
            register_builtin_tools(reg, include_extra=True)

            with mock.patch.dict(os.environ, {"COLLIDER_SEARCH_URL": f"http://127.0.0.1:{port}/json"}):
                out_json = reg.execute("web_search", {"query": "fermion collider", "max_results": 3}, os.getcwd())
            self.assertIn("Fermion Collider", out_json)
            self.assertIn("https://github.com/fermionresearch/collider", out_json)
            self.assertIn("Zero-dep agent CLI.", out_json)

            with mock.patch.dict(os.environ, {"COLLIDER_SEARCH_URL": f"http://127.0.0.1:{port}/html"}):
                out_html = reg.execute("web_search", {"query": "example", "max_results": 3}, os.getcwd())
            self.assertIn("HTML Result", out_html)
            self.assertIn("https://example.com/a", out_html)
            self.assertIn("Snippet from HTML.", out_html)
        finally:
            srv.shutdown()
            srv.server_close()


class TestSessionStatsAndCli(unittest.TestCase):
    def test_stats_command_tracks_tokens_calls_and_tools(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "a.txt").write_text("abc\n", encoding="utf-8")
            replies = [
                {
                    "tool_calls": [_tc("read_file", path="a.txt")],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 15, "prompt_tokens_details": {"cached_tokens": 60}},
                },
                {
                    "content": "Read a.txt successfully.",
                    "usage": {"prompt_tokens": 200, "completion_tokens": 25, "prompt_tokens_details": {"cached_tokens": 140}},
                },
            ]
            with ScriptedServer(replies) as srv:
                old_cwd = os.getcwd()
                os.chdir(td)
                try:
                    inputs = iter(["read a.txt", "/stats", "/exit"])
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
            out = buf.getvalue()
            self.assertIn("Session Telemetry", out)
            self.assertIn("2 model call(s)", out)
            self.assertIn("20 in (40% KV cached)", out)
            self.assertIn("10 out", out)
            self.assertIn("read_file×1", out)

    def test_cli_parses_no_hooks_flag(self):
        args = build_parser().parse_args(["cli", "--no-hooks"])
        self.assertTrue(args.no_hooks)


if __name__ == "__main__":
    unittest.main()
