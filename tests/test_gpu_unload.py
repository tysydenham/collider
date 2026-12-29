"""Tests for GPU model unloading & crash-proof server shutdown (PR_SET_PDEATHSIG, collider stop, /unload)."""
from __future__ import annotations

import http.server
import io
import json
import os
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from collider_cli.agent import AgentSession, run_agent_session
from collider_cli.cli import build_parser, main
from collider_cli.client import (
    ColliderClient,
    ManagedServer,
    _pid_alive,
    ensure_local_server,
    find_local_fermion_pid,
    stop_local_server,
    unload_other_local_profiles,
)
from tests.test_agent_cli import ScriptedServer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeOllamaServer:
    def __init__(self, loaded_models: list[str]):
        self.loaded = list(loaded_models)
        self.unloaded: list[dict] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                if self.path == "/api/ps":
                    body = json.dumps({"models": [{"name": m} for m in outer.loaded]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                ln = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(ln)
                obj = json.loads(raw.decode("utf-8"))
                if self.path == "/api/generate":
                    outer.unloaded.append(obj)
                    body = json.dumps({"done": True}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        class _Reuse(socketserver.ThreadingMixIn, http.server.HTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._srv = _Reuse(("127.0.0.1", 0), Handler)
        self.port = self._srv.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._th = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *_a):
        self._srv.shutdown()
        self._srv.server_close()


class TestGpuUnloadAndShutdown(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "PR_SET_PDEATHSIG is Linux-only")
    def test_autostarted_server_dies_even_when_parent_sigkilled(self):
        """Even if collider dies via SIGKILL (or abrupt terminal close), Linux PR_SET_PDEATHSIG stops fermion serve."""
        with tempfile.TemporaryDirectory() as td:
            port = _free_port()
            child_pid_file = Path(td) / "child.pid"
            fake_fermion = Path(td) / "fermion"
            fake_fermion.write_text(
                f"#!{sys.executable}\n"
                "import http.server, json, os, signal, sys, threading\n"
                "from pathlib import Path\n"
                f"Path({str(child_pid_file)!r}).write_text(str(os.getpid()))\n"
                "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                "    def log_message(self, *a): pass\n"
                "    def do_GET(self):\n"
                "        b = json.dumps({'status': 'ok', 'model': 'neutrino-2'}).encode()\n"
                "        self.send_response(200); self.send_header('Content-Type', 'application/json')\n"
                "        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "srv = http.server.ThreadingHTTPServer(('127.0.0.1', port), H)\n"
                "signal.signal(signal.SIGTERM, lambda *a: os._exit(0))\n"
                "srv.serve_forever()\n",
                encoding="utf-8",
            )
            fake_fermion.chmod(0o755)

            parent_code = (
                f"import os, sys, time; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "from collider_cli.client import ColliderClient, ensure_local_server; "
                f"c = ColliderClient(base_url='http://127.0.0.1:{port}/v1'); "
                "m = ensure_local_server(c, autostart=True, quiet=True, startup_timeout=15.0); "
                "print('READY', flush=True); time.sleep(60)"
            )
            env = dict(os.environ)
            env["PATH"] = f"{td}:{env.get('PATH', '')}"
            env["FERMION_HOME"] = td
            parent = subprocess.Popen(
                [sys.executable, "-c", parent_code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                line = parent.stdout.readline().strip() if parent.stdout else ""
                self.assertEqual(line, "READY")
                child_pid = int(child_pid_file.read_text().strip())
                self.assertTrue(_pid_alive(child_pid))

                # Kill parent abruptly with SIGKILL so Python finally/atexit CANNOT run
                os.kill(parent.pid, signal.SIGKILL)
                parent.wait(timeout=5.0)

                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and _pid_alive(child_pid):
                    time.sleep(0.05)
                self.assertFalse(_pid_alive(child_pid), "Child server survived parent SIGKILL!")
            finally:
                if parent.poll() is None:
                    parent.kill()
                    parent.wait(timeout=3.0)
                for strm in (parent.stdout, parent.stderr):
                    if strm is not None:
                        try:
                            strm.close()
                        except Exception:
                            pass
                if child_pid_file.exists():
                    try:
                        cpid = int(child_pid_file.read_text().strip())
                        if _pid_alive(cpid):
                            os.kill(cpid, signal.SIGKILL)
                    except Exception:
                        pass

    def test_managed_server_stop_survives_keyboard_interrupt(self):
        proc = subprocess.Popen(
            [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"],
            start_new_session=(os.name == "posix"),
        )
        managed = ManagedServer(process=proc, status={})
        real_wait = proc.wait
        calls = {"n": 0}

        def flaky_wait(timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise KeyboardInterrupt
            return real_wait(timeout=0.05)

        try:
            with mock.patch.object(proc, "wait", side_effect=flaky_wait), mock.patch(
                "collider_cli.client.time.monotonic", side_effect=[0.0, 0.1, 0.2, 6.0, 6.0, 6.0]
            ):
                stopped = managed.stop()
            self.assertTrue(stopped)
            proc.wait(timeout=3.0)
            self.assertIsNotNone(proc.poll())
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3.0)

    def test_stop_local_server_stops_fermion_pid_file(self):
        with tempfile.TemporaryDirectory() as td:
            port = _free_port()
            studio = Path(td) / "studio"
            studio.mkdir(parents=True)
            fake_bin = Path(td) / "fermion"
            fake_bin.write_text(f"#!{sys.executable}\nimport time; time.sleep(60)\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            proc = subprocess.Popen([str(fake_bin), "serve", "neutrino-2", "--port", str(port)], start_new_session=(os.name == "posix"))
            try:
                pid_file = studio / f"server_{port}.pid"
                pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
                client = ColliderClient(base_url=f"http://127.0.0.1:{port}/v1")
                with mock.patch.dict(os.environ, {"FERMION_HOME": td}):
                    self.assertEqual(find_local_fermion_pid(port), proc.pid)
                    res = stop_local_server(client, unload_ollama=False)
                self.assertTrue(res["stopped"])
                self.assertEqual(res["kind"], "fermion")
                self.assertEqual(res["pid"], proc.pid)
                proc.wait(timeout=3.0)
                self.assertFalse(pid_file.exists())
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3.0)

    def test_stop_local_server_unloads_ollama_models(self):
        with _FakeOllamaServer(["qwen3:8b", "nomic-embed-text"]) as srv:
            client = ColliderClient(base_url=srv.base_url, model="qwen3:8b")
            res = stop_local_server(client, stop_fermion=False, unload_ollama=True)
            self.assertTrue(res["stopped"])
            self.assertEqual(res["kind"], "ollama")
            self.assertEqual(res["models"], ["qwen3:8b", "nomic-embed-text"])
            self.assertEqual(
                srv.unloaded,
                [
                    {"model": "qwen3:8b", "keep_alive": 0},
                    {"model": "nomic-embed-text", "keep_alive": 0},
                ],
            )

    def test_cli_stop_subcommand_and_unload_on_exit_flag(self):
        parser = build_parser()
        args = parser.parse_args(["cli", "--unload-on-exit"])
        self.assertTrue(args.unload_on_exit)

        with _FakeOllamaServer(["qwen3:8b"]) as srv:
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(["stop", "--no-config", "--base-url", srv.base_url, "--model", "qwen3:8b", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["stopped"])
            self.assertEqual(payload["kind"], "ollama")

    def test_low_vram_autostart_passes_parallel_1_nospec_ctx_and_attn_env(self):
        args = build_parser().parse_args(["cli", "--low-vram"])
        self.assertTrue(args.low_vram)

        captured: dict = {}

        class _FakeProc:
            pid = 12345

            def poll(self):
                return None

        def fake_popen(cmd, **kw):
            captured["cmd"] = list(cmd)
            captured["env"] = kw.get("env") or {}
            return _FakeProc()

        client = ColliderClient(base_url="http://127.0.0.1:8123/v1")
        with mock.patch.object(ColliderClient, "status", side_effect=[None, {"status": "ok", "model": "neutrino-2"}]), \
             mock.patch("collider_cli.client._is_port_open", return_value=False), \
             mock.patch("collider_cli.client.find_fermion_command", return_value=["/usr/bin/fermion"]), \
             mock.patch("collider_cli.client.subprocess.Popen", side_effect=fake_popen):
            managed = ensure_local_server(client, autostart=True, low_vram=True, quiet=True, startup_timeout=5.0)
            # Clear fake process so atexit doesn't signal pid 12345
            managed.process = None

        cmd = captured["cmd"]
        self.assertIn("--parallel", cmd)
        self.assertEqual(cmd[cmd.index("--parallel") + 1], "1")
        self.assertIn("--no-spec", cmd)
        self.assertEqual(cmd[cmd.index("--kv") + 1], "compact")
        self.assertEqual(cmd[cmd.index("--ctx") + 1], "32k")
        self.assertEqual(captured["env"].get("N2_ATTN_ELEMS_FIXED"), "1")
        self.assertEqual(captured["env"].get("N2_ATTN_ELEMS"), "1000000")

    def test_gpu_prefill_oom_triggers_auto_compact_and_learns_ceiling(self):
        client = ColliderClient(base_url="http://127.0.0.1:9/v1")
        session = AgentSession(client, registry=None, context_window=48128)
        session.messages.extend([
            {"role": "user", "content": "explore the codebase"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "A" * 20000},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "B" * 20000},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c3", "content": "C" * 20000},
            {"role": "assistant", "content": "summarized so far"},
        ])
        calls = {"n": 0}

        def fake_stream(**_kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError(
                    "Server error HTTP 400: not enough free GPU memory to read a 18,000-token prompt on this GPU; "
                    "send a shorter prompt, or restart the server with a smaller --ctx to leave more memory free"
                )
            return {
                "thinking": "",
                "content": "recovered cleanly",
                "tool_calls": [],
                "finish_reason": "stop",
                "stats": {"prompt_tokens": 6000, "completion_tokens": 12},
                "usage": {"prompt_tokens": 6000, "completion_tokens": 12},
                "stuck": None,
                "ttft_s": 0.1,
                "total_s": 0.2,
            }

        err = io.StringIO()
        with mock.patch.object(client, "stream_chat_completion", side_effect=fake_stream):
            res = session.run_turn("keep exploring", out_stream=io.StringIO(), err_stream=err)

        self.assertEqual(res["content"], "recovered cleanly")
        self.assertEqual(calls["n"], 2)
        self.assertIn("GPU memory tight", err.getvalue())
        self.assertEqual(session.context_window, int(18000 * 0.85))
        compacted_markers = [
            m for m in session.messages
            if AgentSession.TRIMMED_NOTE in str(m.get("content") or "")
            or AgentSession.DROPPED_NOTE in str(m.get("content") or "")
        ]
        self.assertGreaterEqual(len(compacted_markers), 1)

    def test_stop_local_server_unloads_llama_router_models(self):
        unloaded: list[dict] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_GET(self):
                if self.path == "/models":
                    body = json.dumps({
                        "data": [
                            {"id": "inkling-2-mini", "status": {"value": "loaded"}},
                            {"id": "gemma-4-26b-a4b", "status": {"value": "unloaded"}},
                        ]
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
                ln = int(self.headers.get("Content-Length") or "0")
                obj = json.loads(self.rfile.read(ln).decode("utf-8"))
                if self.path == "/models/unload":
                    unloaded.append(obj)
                    body = json.dumps({"success": True}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        class _Reuse(socketserver.ThreadingMixIn, http.server.HTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        srv = _Reuse(("127.0.0.1", 0), Handler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            port = srv.server_address[1]
            client = ColliderClient(base_url=f"http://127.0.0.1:{port}/v1", model="inkling-2-mini")
            res = stop_local_server(client, stop_fermion=False, unload_ollama=False, unload_llama=True)
            self.assertTrue(res["stopped"])
            self.assertEqual(res["kind"], "llama")
            self.assertEqual(res["models"], ["inkling-2-mini"])
            self.assertEqual(unloaded, [{"model": "inkling-2-mini"}])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_low_vram_ask_hot_swaps_primary_and_reloads_on_next_turn(self):
        events: list[str] = []

        with ScriptedServer([{"content": "first reply"}, {"content": "continued after reload"}]) as srv1, \
             ScriptedServer([{"content": "inkling review"}]) as srv2:
            client = ColliderClient(base_url=srv1.base_url, model="neutrino-2")
            profs = {
                "inkling": {
                    "base_url": srv2.base_url,
                    "model": "inkling-2-mini",
                    "effort": "none",
                }
            }

            def fake_unload(c):
                events.append(f"unload:{c.base_url}")
                return "Unloaded primary."

            def fake_ensure(c):
                events.append(f"reload:{c.base_url}")
                return {"status": "ok", "model": "neutrino-2", "max_seq": 32768}

            inputs = iter(["initial question", "/ask inkling check this", "follow up", "/exit"])
            out = io.StringIO()
            with mock.patch(
                "collider_cli.agent.stop_local_server",
                side_effect=lambda c, **_kw: (events.append(f"stop_alt:{c.base_url}"), {"stopped": True, "message": "Unloaded inkling."})[1],
            ), redirect_stdout(out):
                rc = run_agent_session(
                    client,
                    None,
                    profiles=profs,
                    interactive=True,
                    low_vram=True,
                    on_unload=fake_unload,
                    on_ensure_primary=fake_ensure,
                    input_fn=lambda _p="": next(inputs),
                )

            self.assertEqual(rc, 0)
            self.assertEqual(
                events,
                [
                    f"unload:{srv1.base_url}",
                    f"stop_alt:{srv2.base_url}",
                    f"reload:{srv1.base_url}",
                ],
            )
            txt = out.getvalue()
            self.assertIn("inkling review", txt)
            self.assertIn("continued after reload", txt)

    def test_strata_ensure_stop_and_unload_other_profiles(self):
        calls: list[list[str]] = []

        def fake_run(cmd, **_kw):
            calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        client = ColliderClient(base_url="http://127.0.0.1:8081/v1", model="qwen4-35b-a3b-compact")
        with mock.patch.object(ColliderClient, "status", side_effect=[None, {"status": "ok", "service": "strata", "max_context": 65536}]), \
             mock.patch("collider_cli.client.find_strata_command", return_value=["/usr/local/bin/strata"]), \
             mock.patch("collider_cli.client.subprocess.run", side_effect=fake_run):
            managed = ensure_local_server(client, autostart=True, strata_profile="qwen4-compact", quiet=True)
            self.assertTrue(managed.strata_started)
            self.assertEqual(managed.status["max_context"], 65536)
            self.assertTrue(managed.stop())

        self.assertEqual(
            calls,
            [
                ["/usr/local/bin/strata", "runtime", "start", "--profile", "qwen4-compact", "--wait", "180"],
                ["/usr/local/bin/strata", "runtime", "stop", "--profile", "qwen4-compact"],
            ],
        )

        # Verify unload_other_local_profiles stops a Strata profile on another port
        calls.clear()
        profiles = {
            "neutrino": {"base_url": "http://127.0.0.1:8000/v1", "model": "neutrino-2"},
            "qwen4": {"base_url": "http://127.0.0.1:8081/v1", "model": "qwen4-35b-a3b-compact", "strata_profile": "qwen4-compact"},
        }
        with mock.patch("collider_cli.client._is_port_open", return_value=True), \
             mock.patch("collider_cli.client.find_strata_command", return_value=["/usr/local/bin/strata"]), \
             mock.patch("collider_cli.client.subprocess.run", side_effect=fake_run):
            unloaded = unload_other_local_profiles(profiles, "http://127.0.0.1:8000/v1", quiet=True)
        self.assertEqual(len(unloaded), 1)
        self.assertEqual(unloaded[0]["kind"], "strata")
        self.assertEqual(calls, [["/usr/local/bin/strata", "runtime", "stop", "--profile", "qwen4-compact"]])

    def test_low_vram_ask_strata_autostarts_and_stops_and_reloads_primary(self):
        events: list[str] = []

        with ScriptedServer([{"content": "primary reply"}, {"content": "back on primary"}]) as srv1, \
             ScriptedServer([{"content": "qwen4 second opinion"}]) as srv2:
            client = ColliderClient(base_url=srv1.base_url, model="neutrino-2")
            profs = {
                "qwen4": {
                    "base_url": srv2.base_url,
                    "model": "qwen4-35b-a3b-compact",
                    "effort": "medium",
                    "strata_profile": "qwen4-compact",
                    "no_autostart": False,
                }
            }

            def fake_unload(c):
                events.append(f"unload:{c.base_url}")
                return "Unloaded primary."

            def fake_ensure(c):
                events.append(f"reload:{c.base_url}")
                return {"status": "ok", "model": "neutrino-2", "max_seq": 32768}

            def fake_start_strata(prof, c, **_kw):
                events.append(f"start_strata:{prof}:{c.base_url}")
                return {"status": "ok", "service": "strata", "max_context": 65536}

            def fake_stop_local(c, strata_profile=None, **_kw):
                events.append(f"stop_strata:{strata_profile}:{c.base_url}")
                return {"stopped": True, "kind": "strata", "message": f"Stopped {strata_profile}."}

            # Simulate Strata not yet running when /ask checks alt_client.status()
            orig_status = ColliderClient.status
            alt_checked = {"n": 0}

            def fake_status(self_c, timeout=2.0):
                if self_c.base_url == srv2.base_url and alt_checked["n"] == 0:
                    alt_checked["n"] += 1
                    return None
                return orig_status(self_c, timeout=timeout)

            inputs = iter(["hello", "/ask qwen4 review this", "next turn", "/exit"])
            out = io.StringIO()
            with mock.patch.object(ColliderClient, "status", fake_status), \
                 mock.patch("collider_cli.agent.start_strata_profile", side_effect=fake_start_strata), \
                 mock.patch("collider_cli.agent.stop_local_server", side_effect=fake_stop_local), \
                 redirect_stdout(out):
                rc = run_agent_session(
                    client,
                    None,
                    profiles=profs,
                    interactive=True,
                    low_vram=True,
                    on_unload=fake_unload,
                    on_ensure_primary=fake_ensure,
                    input_fn=lambda _p="": next(inputs),
                )

            self.assertEqual(rc, 0)
            self.assertEqual(
                events,
                [
                    f"unload:{srv1.base_url}",
                    f"start_strata:qwen4-compact:{srv2.base_url}",
                    f"stop_strata:qwen4-compact:{srv2.base_url}",
                    f"reload:{srv1.base_url}",
                ],
            )
            txt = out.getvalue()
            self.assertIn("qwen4 second opinion", txt)
            self.assertIn("back on primary", txt)

    def test_orochi_autostart_and_pid_stop(self):
        from collider_cli.client import find_local_orochi_pid, _parse_ctx_tokens

        self.assertEqual(_parse_ctx_tokens("16k"), 16384)
        self.assertEqual(_parse_ctx_tokens("8k"), 8192)
        self.assertEqual(_parse_ctx_tokens("32768"), 32768)

        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "Muse-Glimmer.gguf"
            model_file.write_bytes(b"GGUF")
            port = _free_port()
            captured: dict = {}

            class _FakeProc:
                pid = 23456

                def poll(self):
                    return None

            def fake_popen(cmd, **kw):
                captured["cmd"] = list(cmd)
                captured["env"] = kw.get("env") or {}
                return _FakeProc()

            client = ColliderClient(base_url=f"http://127.0.0.1:{port}/v1", model="Muse-Glimmer.gguf")
            with mock.patch.dict(os.environ, {"FERMION_HOME": td}), \
                 mock.patch.object(ColliderClient, "status", side_effect=[None, {"status": "ok", "model": "Muse-Glimmer.gguf"}]), \
                 mock.patch("collider_cli.client._is_port_open", return_value=False), \
                 mock.patch("collider_cli.client.find_orochi_command", return_value=["/usr/local/bin/orochi"]), \
                 mock.patch("collider_cli.client.subprocess.Popen", side_effect=fake_popen):
                managed = ensure_local_server(
                    client,
                    autostart=True,
                    ctx="16k",
                    orochi_model=str(model_file),
                    orochi_vram_cap_mb=7000,
                    quiet=True,
                    startup_timeout=5.0,
                )
                pid_file = Path(td) / "studio" / f"orochi_{port}.pid"
                self.assertTrue(pid_file.exists())
                self.assertEqual(pid_file.read_text().strip(), "23456")
                managed.process = None
                managed._unlink_pid_file()
                self.assertFalse(pid_file.exists())

            self.assertEqual(
                captured["cmd"],
                ["/usr/local/bin/orochi", "run", str(model_file), "--port", str(port), "--ctx", "16384"],
            )
            self.assertEqual(captured["env"].get("OROCHI_VRAM_CAP_MB"), "7000")

            # Verify stop_local_server cleanly terminates a real Orochi-named subprocess via PID file
            fake_bin = Path(td) / "orochi"
            fake_bin.write_text(f"#!{sys.executable}\nimport time; time.sleep(60)\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            proc = subprocess.Popen([str(fake_bin), "run", str(model_file), "--port", str(port)], start_new_session=(os.name == "posix"))
            try:
                studio = Path(td) / "studio"
                studio.mkdir(parents=True, exist_ok=True)
                pid_file = studio / f"orochi_{port}.pid"
                pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
                with mock.patch.dict(os.environ, {"FERMION_HOME": td}):
                    self.assertEqual(find_local_orochi_pid(port), proc.pid)
                    res = stop_local_server(client, stop_fermion=False, unload_ollama=False)
                self.assertTrue(res["stopped"])
                self.assertEqual(res["kind"], "orochi")
                proc.wait(timeout=3.0)
                self.assertFalse(pid_file.exists())
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3.0)

    def test_ninfer_autostart_and_pid_stop(self):
        from collider_cli.client import find_local_ninfer_pid

        with tempfile.TemporaryDirectory() as td:
            model_file = Path(td) / "Ternary-Bonsai-2.5.ninfer"
            model_file.write_bytes(b"NINF")
            port = _free_port()
            captured: dict = {}

            class _FakeProc:
                pid = 34567

                def poll(self):
                    return None

            def fake_popen(cmd, **kw):
                captured["cmd"] = list(cmd)
                return _FakeProc()

            client = ColliderClient(base_url=f"http://127.0.0.1:{port}/v1", model="bonsai2.5-27b")
            with mock.patch.dict(os.environ, {"FERMION_HOME": td}), \
                 mock.patch.object(ColliderClient, "status", side_effect=[None, {"status": "ok", "model": "bonsai2.5-27b"}]), \
                 mock.patch("collider_cli.client._is_port_open", return_value=False), \
                 mock.patch("collider_cli.client.find_ninfer_command", return_value=["/opt/ninfer/ninfer-serve"]), \
                 mock.patch("collider_cli.client.subprocess.Popen", side_effect=fake_popen):
                managed = ensure_local_server(
                    client,
                    autostart=True,
                    ctx="32k",
                    ninfer_model=str(model_file),
                    ninfer_args=["--kv-dtype", "rk4v4", "--spec", "mtp", "--vision"],
                    quiet=True,
                    startup_timeout=5.0,
                )
                pid_file = Path(td) / "studio" / f"ninfer_{port}.pid"
                self.assertTrue(pid_file.exists())
                self.assertEqual(pid_file.read_text().strip(), "34567")
                managed.process = None
                managed._unlink_pid_file()
                self.assertFalse(pid_file.exists())

            self.assertEqual(
                captured["cmd"],
                [
                    "/opt/ninfer/ninfer-serve",
                    str(model_file),
                    "--model-id", "bonsai2.5-27b",
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "--max-context", "32768",
                    "--kv-capacity", "32768",
                    "--kv-dtype", "rk4v4",
                    "--spec", "mtp",
                    "--vision",
                ],
            )

            fake_bin = Path(td) / "ninfer-serve"
            fake_bin.write_text(f"#!{sys.executable}\nimport time; time.sleep(60)\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            proc = subprocess.Popen([str(fake_bin), str(model_file), "--port", str(port)], start_new_session=(os.name == "posix"))
            try:
                studio = Path(td) / "studio"
                studio.mkdir(parents=True, exist_ok=True)
                pid_file = studio / f"ninfer_{port}.pid"
                pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
                with mock.patch.dict(os.environ, {"FERMION_HOME": td}):
                    self.assertEqual(find_local_ninfer_pid(port), proc.pid)
                    res = stop_local_server(client, stop_fermion=False, unload_ollama=False)
                self.assertTrue(res["stopped"])
                self.assertEqual(res["kind"], "ninfer")
                proc.wait(timeout=3.0)
                self.assertFalse(pid_file.exists())
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
