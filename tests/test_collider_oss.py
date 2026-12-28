"""Unit tests for open-source Fermion Collider CLI (100% mocked local HTTP/SSE, zero GPU)."""
from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import threading
import unittest
from unittest import mock
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from collider_cli.agent import AgentSession
from collider_cli.cli import build_parser, main
from collider_cli.client import ColliderClient, KV_PUBLIC_CHOICES, kv_display_label, resolve_kv_alias
from collider_cli.mcp import MCPServerBridge
from collider_cli.tools import ToolRegistry, register_builtin_tools

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MockOpenAIServer:
    """In-process mocked OpenAI `/v1/chat/completions` SSE server for deterministic tests."""

    def __init__(self):
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *a):
                pass

            def _send_json(self, code: int, obj: dict):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path in ("/health", "/api/status"):
                    self._send_json(200, {"status": "ok", "model": "neutrino-2", "kv_label": "Fermion-KV (Balanced)", "max_seq": 32768, "phys_footprint_gb": 5.13})
                elif self.path == "/v1/models":
                    self._send_json(200, {"object": "list", "data": [{"id": "neutrino-2", "object": "model"}]})
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self):
                clen = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen else {}
                outer.requests.append({"path": self.path, "body": body})
                if self.path == "/api/reset":
                    self._send_json(200, {"status": "ok"})
                    return
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"error": "not found"})
                    return

                messages = body.get("messages") or []
                has_tool_result = any(m.get("role") == "tool" for m in messages)

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def emit(chunk: dict):
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                if not has_tool_result and body.get("tools"):
                    # Turn 1: emit a tool_call for word_stats
                    emit({
                        "id": "mock-1",
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_mock_1",
                                    "type": "function",
                                    "function": {"name": "word_stats", "arguments": '{"text": "hello fermion world"}'},
                                }]
                            },
                            "finish_reason": None,
                        }],
                    })
                    emit({
                        "id": "mock-1",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    })
                else:
                    # Turn 2: return final answer summarizing tool output
                    tool_msg = next((m["content"] for m in reversed(messages) if m.get("role") == "tool"), "{}")
                    emit({
                        "id": "mock-2",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": f"Verified result: {tool_msg}"}, "finish_reason": None}],
                    })
                    emit({
                        "id": "mock-2",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132},
                    })
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._srv = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._srv.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> "_MockOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._srv.shutdown()
        self._srv.server_close()


class TestColliderOSS(unittest.TestCase):
    def test_kv_flag_and_clean_help(self):
        parser = build_parser()
        for kv in KV_PUBLIC_CHOICES:
            args = parser.parse_args(["cli", "--kv", kv, "--ctx", "131k", "--no-spec"])
            self.assertEqual(args.kv, kv)
            self.assertEqual(args.ctx, "131k")
            self.assertTrue(args.no_spec)
            self.assertEqual(args.max_tokens, 16384)
            self.assertEqual(args.effort, "medium")
        args_none = parser.parse_args(["cli", "--effort", "none"])
        self.assertEqual(args_none.effort, "none")
        # Apple silicon: `auto` picks the compact cache from 98,304 tokens.
        with mock.patch.object(sys, "platform", "darwin"), mock.patch("platform.machine", return_value="arm64"):
            self.assertEqual(kv_display_label("auto"), "Fermion-KV (Balanced)")
            self.assertEqual(kv_display_label("auto", ctx="32k"), "Fermion-KV (Balanced)")
            self.assertEqual(kv_display_label("auto", ctx="65k"), "Fermion-KV (Balanced)")
            self.assertEqual(kv_display_label("auto", ctx="98304"), "Fermion-KV (Compact)")
            self.assertEqual(kv_display_label("auto", ctx="131k"), "Fermion-KV (Compact)")
            self.assertEqual(resolve_kv_alias("auto", ctx="32k"), "auto")
            self.assertEqual(resolve_kv_alias("auto", ctx="65k"), "auto")
            self.assertEqual(resolve_kv_alias("auto", ctx="131k"), "compact")
        # NVIDIA (Linux): `auto` stays `auto`; the server picks BF16 or 4-bit by what fits.
        with mock.patch.object(sys, "platform", "linux"), mock.patch("platform.machine", return_value="x86_64"):
            self.assertEqual(resolve_kv_alias("auto", ctx="131k"), "auto")
        self.assertEqual(resolve_kv_alias("fkv5", ctx="131k"), "fkv5")
        self.assertEqual(resolve_kv_alias("compact", ctx="32k"), "compact")
        self.assertEqual(resolve_kv_alias("fp16", ctx="131k"), "fp16")
        self.assertEqual(kv_display_label("compact"), "Fermion-KV (Compact)")
        self.assertEqual(kv_display_label("fp16"), "FP16 (Standard)")

        # Ensure zero internal codenames appear in any --help output
        for name, subp in parser._subparsers._group_actions[0].choices.items():
            h = subp.format_help()
            allowed_kv = {"auto", "compact", "balanced", "fp16", "fkv5"}
            kv_act = [a for a in subp._actions if "--kv" in a.option_strings]
            if kv_act and kv_act[0].choices:
                self.assertEqual(set(kv_act[0].choices), allowed_kv)
            self.assertIsNone(re.search(r"\bk\dv\d\b", h, re.I), f"Internal cache code in `collider {name} --help`")

    def test_custom_tool_plugin_and_builtin_tools(self):
        reg = ToolRegistry()
        register_builtin_tools(reg, include_extra=False)
        self.assertEqual(len(reg.names()), 6)

        added = reg.load_plugin_module(str(REPO_ROOT / "examples" / "custom_tool.py"))
        self.assertIn("file_sha256", added)
        self.assertIn("word_stats", added)

        res = json.loads(reg.execute("word_stats", {"text": "one two three"}, str(REPO_ROOT)))
        self.assertEqual(res, {"lines": 1, "words": 3, "chars": 13})

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "sample.txt"
            reg.execute("write_file", {"path": str(f), "content": "alpha\nbeta\n"}, td)
            self.assertEqual(reg.execute("read_file", {"path": str(f)}, td), "alpha\nbeta\n")
            sha_out = json.loads(reg.execute("file_sha256", {"path": str(f)}, td))
            self.assertEqual(sha_out["bytes"], 11)
            self.assertEqual(len(sha_out["sha256"]), 64)

    def test_mocked_http_tool_loop(self):
        reg = ToolRegistry()
        reg.load_plugin_module(str(REPO_ROOT / "examples" / "custom_tool.py"))

        with _MockOpenAIServer() as srv:
            client = ColliderClient(base_url=srv.base_url, model="neutrino-2")
            st = client.status()
            self.assertIsNotNone(st)
            self.assertEqual(st["kv_label"], "Fermion-KV (Balanced)")

            session = AgentSession(client, reg)
            out_buf, err_buf = io.StringIO(), io.StringIO()
            turn = session.run_turn("Count words", interactive=False, out_stream=out_buf, err_stream=err_buf)
            self.assertTrue(turn["ok"])
            self.assertEqual(turn["tools"], ["word_stats"])
            self.assertEqual(turn["steps"], 2)
            self.assertIn('"words": 3', out_buf.getvalue())

    def test_mcp_stdio_bridge_end_to_end(self):
        reg = ToolRegistry()
        server_script = str(REPO_ROOT / "examples" / "mcp_tool_example.py")
        with MCPServerBridge("demo", sys.executable, [server_script]) as bridge:
            added = bridge.register_into(reg)
            self.assertEqual(added, ["mcp_add"])
            out = json.loads(reg.execute("mcp_add", {"a": 17, "b": 23}, str(REPO_ROOT)))
            self.assertEqual(out["sum"], 40)

    def test_cli_status_and_doctor_against_mock(self):
        with _MockOpenAIServer() as srv:
            rc_st = main(["status", "--base-url", srv.base_url, "--json"])
            rc_doc = main(["doctor", "--base-url", srv.base_url, "--json"])
            self.assertEqual(rc_st, 0)
            self.assertEqual(rc_doc, 0)


if __name__ == "__main__":
    unittest.main()
