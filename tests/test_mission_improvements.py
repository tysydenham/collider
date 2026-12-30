"""Unit tests for streaming usage telemetry, model-aware prompts, /ask diff budget, /status enrichment, and terminal loop/RAM guards."""
from __future__ import annotations

import http.server
import io
import json
import threading
import unittest
from unittest import mock

from collider_cli.agent import (
    AgentSession,
    _HEAVY_RAM_CMD_RE,
    _terminal_output_failed,
    build_system_prompt,
)
from collider_cli.client import ColliderClient
from collider_cli.tools import ToolRegistry, ToolSpec


class _TelemetryHandler(http.server.BaseHTTPRequestHandler):
    last_payload: dict = {}

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/api/status":
            self.send_response(404)
            self.end_headers()
            return
        if self.path == "/health":
            body = json.dumps({"status": "ok", "version": "ninfer-test"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/v1/models":
            body = json.dumps({
                "data": [{"id": "qwen4-ninfer", "max_model_len": 131072}]
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length).decode("utf-8")
        type(self).last_payload = json.loads(raw)
        # Simulate ninfer-serve / llama.cpp SSE stream that returns timings without usage.
        chunks = [
            {"choices": [{"delta": {"content": "hello"}, "finish_reason": None}]},
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "timings": {
                    "prompt_n": 1200,
                    "cache_n": 97000,
                    "predicted_n": 42,
                    "predicted_per_second": 148.5,
                },
            },
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        encoded = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class TestMissionImprovements(unittest.TestCase):
    def setUp(self):
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TelemetryHandler)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        self.client = ColliderClient(base_url=f"http://127.0.0.1:{self.port}", model="qwen4-ninfer")

    def tearDown(self):
        self.client.close()
        self.srv.shutdown()
        self.srv.server_close()

    def test_stream_requests_include_usage_and_falls_back_to_timings(self):
        res = self.client.stream_chat_completion(
            messages=[{"role": "user", "content": "hi"}],
        )
        self.assertEqual(
            _TelemetryHandler.last_payload.get("stream_options"),
            {"include_usage": True},
        )
        self.assertEqual(res["usage"].get("prompt_tokens"), 98200)
        self.assertEqual(res["usage"].get("completion_tokens"), 42)
        self.assertEqual(res["stats"].get("cached_tokens"), 97000)
        self.assertAlmostEqual(res["stats"].get("decode_tok_s"), 148.5, places=1)

    def test_status_enriches_health_only_servers(self):
        st = self.client.status(timeout=2.0)
        self.assertIsInstance(st, dict)
        self.assertEqual(st["status"], "ok")
        self.assertEqual(st["version"], "ninfer-test")
        self.assertEqual(st["model"], "qwen4-ninfer")
        self.assertEqual(st["models"], ["qwen4-ninfer"])
        self.assertEqual(st["context_window"], 131072)

    def test_build_system_prompt_adapts_identity_for_non_neutrino_models(self):
        p_default = build_system_prompt("/tmp/repo")
        self.assertIn("Neutrino-2", p_default)
        p_neutrino = build_system_prompt("/tmp/repo", model="neutrino-2")
        self.assertIn("Neutrino-2", p_neutrino)

        p_qwen = build_system_prompt("/tmp/repo", model="qwen4-ninfer")
        self.assertNotIn("Neutrino-2", p_qwen)
        self.assertIn("qwen4-ninfer", p_qwen)
        self.assertIn("Fermion Collider", p_qwen)

        p_chat = build_system_prompt("/tmp/repo", tools_enabled=False, model="glimmer-1.5")
        self.assertNotIn("Neutrino-2", p_chat)
        self.assertIn("glimmer-1.5", p_chat)

    def test_switch_model_updates_system_prompt(self):
        reg = ToolRegistry()
        sess = AgentSession(self.client, reg, cwd="/tmp")
        self.assertIn("qwen4-ninfer", sess.messages[0]["content"])
        sess.switch_model("neutrino-2")
        self.assertIn("Neutrino-2", sess.messages[0]["content"])

    def test_terminal_failure_detection_and_consecutive_nudge(self):
        self.assertTrue(_terminal_output_failed('{"error": "boom"}'))
        self.assertTrue(_terminal_output_failed('{"exit_code": 1, "stdout": "", "stderr": "fail"}'))
        self.assertTrue(_terminal_output_failed('{"exit_code": null, "timed_out": true}'))
        self.assertFalse(_terminal_output_failed('{"exit_code": 0, "stdout": "ok"}'))
        self.assertTrue(bool(_HEAVY_RAM_CMD_RE.search("bash scripts/run_tests.sh --browser")))
        self.assertTrue(bool(_HEAVY_RAM_CMD_RE.search("playwright test")))
        self.assertFalse(bool(_HEAVY_RAM_CMD_RE.search("git status --short")))

        reg = ToolRegistry()
        calls = {"n": 0}

        def _fake_terminal(args, cwd):
            calls["n"] += 1
            return json.dumps({"exit_code": 1, "stdout": "", "stderr": f"err-{calls['n']}"})

        reg.register(
            ToolSpec(
                name="terminal",
                description="run shell",
                parameters={"type": "object", "properties": {"command": {"type": "string"}}},
                handler=_fake_terminal,
                read_only=False,
            )
        )
        sess = AgentSession(self.client, reg, cwd="/tmp", approval="all")
        step_responses = [
            {"thinking": "", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "pytest a"}'}}], "finish_reason": "tool_calls", "stats": {}, "usage": {}, "ttft_s": 0.01, "total_s": 0.02},
            {"thinking": "", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "pytest b"}'}}], "finish_reason": "tool_calls", "stats": {}, "usage": {}, "ttft_s": 0.01, "total_s": 0.02},
            {"thinking": "", "content": "", "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "pytest c"}'}}], "finish_reason": "tool_calls", "stats": {}, "usage": {}, "ttft_s": 0.01, "total_s": 0.02},
            {"thinking": "", "content": "Done diagnosing.", "tool_calls": [], "finish_reason": "stop", "stats": {}, "usage": {}, "ttft_s": 0.01, "total_s": 0.02},
        ]
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with mock.patch.object(self.client, "stream_chat_completion", side_effect=step_responses), \
             mock.patch("collider_cli.agent._available_ram_gib", return_value=0.35):
            sess.run_turn("fix tests", out_stream=out_buf, err_stream=err_buf, interactive=False)
        tool_msgs = [m["content"] for m in sess.messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 3)
        self.assertNotIn("consecutive terminal commands failed", tool_msgs[0])
        self.assertIn("3 consecutive terminal commands failed", tool_msgs[2])
        self.assertIn("low RAM: 0.35 GiB free", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
