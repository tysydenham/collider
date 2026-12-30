"""Zero-dependency OpenAI-compatible HTTP/SSE client and optional `fermion serve` launcher."""
from __future__ import annotations

import atexit
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_API_KEY = "fermion-local"
DEFAULT_MODEL = "neutrino-2"

KV_PUBLIC_CHOICES = ("auto", "compact", "balanced", "fp16", "fkv5")
KV_AUTO_COMPACT_MIN_CTX = 98304

_KV_LABELS = {
    "auto": "Fermion-KV (Balanced)",
    "4bit": "Fermion-KV 4-bit",
    "fkv5": "Fermion-KV v5",
    "compact": "Fermion-KV (Compact)",
    "balanced": "Fermion-KV (Balanced)",
    "fp16": "FP16 (Standard)",
}


def parse_ctx_tokens(spec: Optional[str]) -> Optional[int]:
    """Parse user-friendly `--ctx` values like 32k, 65k, 131k, or integer token counts."""
    if spec is None:
        return None
    s = str(spec).strip().lower()
    if not s:
        return None
    named = {
        "8k": 8192,
        "16k": 16384,
        "32k": 32768,
        "64k": 65536,
        "65k": 65536,
        "128k": 131072,
        "131k": 131072,
        "256k": 262144,
        "512k": 524288,
        "1m": 1048576,
    }
    if s in named:
        return named[s]
    if s.endswith("k") and s[:-1].isdigit():
        return int(s[:-1]) * 1024
    if s.endswith("m") and s[:-1].isdigit() and int(s[:-1]) > 0:
        return int(s[:-1]) * 1024 * 1024
    if s.isdigit():
        val = int(s)
        if val >= 512:
            return val
    raise ValueError(f"Invalid --ctx value {spec!r}. Valid examples: 32k, 65k, 131k, 512k, 1M.")


def resolve_kv_alias(kv_alias: str = "auto", ctx: Optional[str] = None) -> str:
    """Resolve context-aware `--kv` alias: on Apple silicon `auto` picks `compact` at >= 98,304 tokens (131K)."""
    import platform

    key = str(kv_alias or "auto").strip().lower()
    if key not in KV_PUBLIC_CHOICES:
        raise ValueError(f"Unknown --kv mode {kv_alias!r}. Valid choices: {', '.join(KV_PUBLIC_CHOICES)}")
    if key == "auto" and sys.platform == "darwin" and platform.machine().lower() == "arm64":
        ctx_tok = parse_ctx_tokens(ctx)
        if ctx_tok is not None and ctx_tok >= KV_AUTO_COMPACT_MIN_CTX:
            return "compact"
    return key


def kv_display_label(kv_alias: str, ctx: Optional[str] = None) -> str:
    eff = resolve_kv_alias(kv_alias, ctx=ctx)
    return _KV_LABELS.get(eff, "Fermion-KV (Balanced)")


def local_cache_label(kv_alias: str, ctx: Optional[str] = None) -> str:
    """The cache `fermion serve` will really use on this machine (Apple silicon: Fermion-KV; NVIDIA: BF16, 4-bit, or opt-in fkv5 3.48b)."""
    import platform

    if sys.platform == "darwin" and platform.machine().lower() == "arm64":
        return kv_display_label(kv_alias, ctx=ctx)
    key = str(kv_alias or "auto").strip().lower()
    if key == "fp16":
        return "BF16 cache"
    if key == "fkv5":
        return "Fermion-KV v5 cache"
    if key in ("4bit", "compact", "balanced"):
        return "Fermion-KV 4-bit cache"
    return "BF16 or Fermion-KV 4-bit cache (whichever fits the GPU)"


def normalize_base_url(base_url: str) -> str:
    url = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url


def _split_url(base_url: str) -> tuple[str, str, int, str]:
    parsed = urlparse(normalize_base_url(base_url))
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    return scheme, host, port, prefix


def _make_conn(scheme: str, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


class ColliderClient:
    """Minimal, inspectable OpenAI-compatible HTTP + SSE client."""

    _RETRYABLE_HTTP_STATUS = frozenset({429, 502, 503, 504})

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = DEFAULT_API_KEY,
        model: str = DEFAULT_MODEL,
        timeout: float = 300.0,
        max_retries: int = 2,
        retry_backoff_s: float = 0.4,
    ):
        self.base_url = normalize_base_url(base_url)
        self.api_key = api_key or DEFAULT_API_KEY
        self.model = model or DEFAULT_MODEL
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self._scheme, self._host, self._port, self._prefix = _split_url(self.base_url)
        self._conn_lock = threading.Lock()
        self._keepalive_conn: Optional[http.client.HTTPConnection] = None

    def close(self) -> None:
        """Close any cached HTTP keep-alive connection."""
        with self._conn_lock:
            conn = self._keepalive_conn
            self._keepalive_conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _borrow_conn(self, timeout: float) -> http.client.HTTPConnection:
        with self._conn_lock:
            conn = self._keepalive_conn
            self._keepalive_conn = None
        if conn is not None:
            conn.timeout = timeout
            if getattr(conn, "sock", None) is not None:
                try:
                    conn.sock.settimeout(timeout)
                except OSError:
                    pass
            return conn
        return _make_conn(self._scheme, self._host, self._port, timeout)

    def _return_conn(self, conn: http.client.HTTPConnection, resp: http.client.HTTPResponse) -> None:
        if getattr(resp, "will_close", True):
            try:
                conn.close()
            except Exception:
                pass
            return
        with self._conn_lock:
            if self._keepalive_conn is None:
                self._keepalive_conn = conn
                return
        try:
            conn.close()
        except Exception:
            pass

    def _json_request(
        self,
        method: str,
        path: str,
        *,
        body: Optional[bytes] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        timeout: float = 3.0,
    ) -> Optional[dict]:
        """Execute a JSON HTTP request reusing keep-alive connections with transparent stale-socket reconnect."""
        headers = self._headers(extra_headers)
        for attempt in range(2):
            conn = self._borrow_conn(timeout)
            reused = getattr(conn, "sock", None) is not None
            try:
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                self._return_conn(conn, resp)
                if resp.status == 200:
                    return json.loads(raw)
                return None
            except (http.client.RemoteDisconnected, http.client.BadStatusLine, BrokenPipeError, ConnectionResetError):
                try:
                    conn.close()
                except Exception:
                    pass
                if reused and attempt == 0:
                    continue
                return None
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                return None
        return None

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {"Accept": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            h.update(extra)
        return h

    def _root_path(self, path: str) -> str:
        return path if path.startswith("/") else "/" + path

    def _v1_path(self, suffix: str) -> str:
        clean = suffix if suffix.startswith("/") else "/" + suffix
        if self._prefix:
            return f"{self._prefix}{clean}"
        return f"/v1{clean}"

    def get_json(self, path: str, timeout: float = 3.0) -> Optional[dict]:
        return self._json_request("GET", path, timeout=timeout)

    def post_json(self, path: str, payload: dict, timeout: float = 15.0) -> Optional[dict]:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return self._json_request(
            "POST",
            path,
            body=raw,
            extra_headers={"Content-Type": "application/json"},
            timeout=timeout,
        )

    def status(self, timeout: float = 1.5) -> Optional[dict]:
        """Probe `/api/status` or `/health`, falling back to `/v1/models` for generic OpenAI servers."""
        res = self.get_json(self._root_path("/api/status"), timeout=timeout)
        if isinstance(res, dict):
            return res
        health = self.get_json(self._root_path("/health"), timeout=timeout)
        if isinstance(health, dict):
            enriched = dict(health)
            enriched.setdefault("model", self.model)
            if "models" not in enriched:
                models = self.list_models(timeout=min(timeout, 1.0))
                if models:
                    enriched["models"] = [m.get("id") for m in models if isinstance(m, dict) and m.get("id")]
                    if "context_window" not in enriched and "max_seq" not in enriched:
                        for m in models:
                            if not isinstance(m, dict):
                                continue
                            ctx = m.get("context_window") or m.get("max_model_len") or m.get("n_ctx") or m.get("max_seq")
                            if isinstance(ctx, int) and ctx > 0:
                                enriched["context_window"] = ctx
                                break
            return enriched
        models = self.list_models(timeout=timeout)
        if models is not None:
            return {"status": "ok", "model": self.model, "models": models}
        return None

    def list_models(self, timeout: float = 2.0) -> Optional[List[dict]]:
        res = self.get_json(self._v1_path("/models"), timeout=timeout)
        if isinstance(res, dict) and isinstance(res.get("data"), list):
            return res["data"]
        return None

    def reset_cache(self) -> Optional[dict]:
        return self.post_json(self._root_path("/api/reset"), {}, timeout=5.0)

    def warm_prefix(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: str = "medium",
    ) -> Optional[dict]:
        payload: Dict[str, Any] = {"messages": messages, "reasoning_effort": effort}
        if tools:
            payload["tools"] = tools
        return self.post_json(self._root_path("/api/warm_prefix"), payload, timeout=120.0)

    def stream_chat_completion(
        self,
        *,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: str = "medium",
        temperature: float = 0.4,
        top_p: Optional[float] = None,
        max_tokens: int = 16384,
        on_thinking: Optional[Callable[[str], None]] = None,
        on_content: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Stream `/v1/chat/completions` SSE chunks (content, reasoning_content, tool_calls)."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if effort:
            payload["reasoning_effort"] = effort
        if tools:
            payload["tools"] = tools

        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        t_req = time.perf_counter()

        # Bounded retry with backoff for transient connection / 5xx errors before any token is streamed.
        last_exc: Optional[RuntimeError] = None
        for attempt in range(self.max_retries + 1):
            conn = _make_conn(self._scheme, self._host, self._port, max(self.timeout, 3600.0))
            try:
                resp = None
                try:
                    conn.request(
                        "POST",
                        self._v1_path("/chat/completions"),
                        body=raw_body,
                        headers=self._headers(
                            {"Content-Type": "application/json", "Accept": "text/event-stream"}
                        ),
                    )
                    resp = conn.getresponse()
                except (ConnectionError, OSError, http.client.HTTPException) as exc:
                    last_exc = RuntimeError(f"Lost connection to the server at {self.base_url} ({exc})")
                    if attempt < self.max_retries:
                        time.sleep(self.retry_backoff_s * (2 ** attempt))
                        continue
                    raise last_exc from None

                if resp.status != 200:
                    err_body = resp.read().decode("utf-8", errors="replace")
                    last_exc = RuntimeError(f"Server error HTTP {resp.status}: {_error_message(err_body)}")
                    if resp.status in self._RETRYABLE_HTTP_STATUS and attempt < self.max_retries:
                        time.sleep(self.retry_backoff_s * (2 ** attempt))
                        continue
                    raise last_exc

                return self._consume_chat_response(
                    resp,
                    t_req=t_req,
                    on_thinking=on_thinking,
                    on_content=on_content,
                )
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        raise last_exc or RuntimeError(f"Request to {self.base_url} failed")

    def _consume_chat_response(
        self,
        resp: http.client.HTTPResponse,
        *,
        t_req: float,
        on_thinking: Optional[Callable[[str], None]] = None,
        on_content: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        first_tok_t: Optional[float] = None
        thinking_parts: List[str] = []
        content_parts: List[str] = []
        tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
        finish_reason = "stop"
        got_finish = False
        stats: Dict[str, Any] = {}
        timings: Dict[str, Any] = {}
        usage: Dict[str, Any] = {}
        stuck: Any = None

        ctype = (resp.getheader("Content-Type") or "").lower()
        if "application/json" in ctype and "text/event-stream" not in ctype:
            obj = json.loads(resp.read().decode("utf-8", errors="replace"))
            choice = (obj.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            rc = msg.get("reasoning_content") or ""
            ct = msg.get("content") or ""
            if rc and on_thinking:
                on_thinking(rc)
            if ct and on_content:
                on_content(ct)
            j_stats = dict(obj.get("fermion_stats") or {})
            j_usage = dict(obj.get("usage") or {}) if isinstance(obj.get("usage"), dict) else {}
            j_timings = obj.get("timings") if isinstance(obj.get("timings"), dict) else {}
            if j_timings:
                if not j_stats.get("decode_tok_s") and j_timings.get("predicted_per_second"):
                    j_stats["decode_tok_s"] = float(j_timings["predicted_per_second"])
                if not j_stats.get("cached_tokens") and j_timings.get("cache_n"):
                    j_stats["cached_tokens"] = int(j_timings["cache_n"])
                if not j_usage.get("prompt_tokens") and (j_timings.get("prompt_n") or j_timings.get("cache_n")):
                    j_usage["prompt_tokens"] = int(j_timings.get("prompt_n") or 0) + int(j_timings.get("cache_n") or 0)
                if not j_usage.get("completion_tokens") and j_timings.get("predicted_n"):
                    j_usage["completion_tokens"] = int(j_timings["predicted_n"])
            return {
                "thinking": rc,
                "content": ct,
                "tool_calls": msg.get("tool_calls") or [],
                "finish_reason": choice.get("finish_reason") or "stop",
                "stats": j_stats,
                "timings": j_timings,
                "usage": j_usage,
                "stuck": obj.get("fermion_stuck"),
                "ttft_s": round(time.perf_counter() - t_req, 3),
                "total_s": round(time.perf_counter() - t_req, 3),
            }

        while True:
            try:
                raw_line = resp.readline()
            except (ConnectionError, OSError, http.client.HTTPException) as exc:
                raise RuntimeError(f"Lost connection to the server at {self.base_url} ({exc})") from None
            if not raw_line:
                if not got_finish:
                    # the stream ended without [DONE] or a finish_reason: the server went away mid-answer
                    raise RuntimeError(
                        f"Lost connection to the server at {self.base_url}: it stopped before the answer finished"
                    )
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                got_finish = True
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("error"):
                raise RuntimeError(f"Server error: {_error_message(obj)}")
            if obj.get("fermion_stats"):
                stats = dict(obj["fermion_stats"])
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            if obj.get("fermion_stuck"):
                stuck = obj["fermion_stuck"]
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
                got_finish = True
            delta = ch.get("delta") or {}
            rc = delta.get("reasoning_content")
            if rc:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                thinking_parts.append(rc)
                if on_thinking:
                    on_thinking(rc)
            ct = delta.get("content")
            if ct:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                content_parts.append(ct)
                if on_content:
                    on_content(ct)
            tcs = delta.get("tool_calls")
            if tcs:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    try:
                        idx = int(tc.get("index", len(tool_calls_by_idx)))
                    except (TypeError, ValueError):
                        idx = len(tool_calls_by_idx)
                    entry = tool_calls_by_idx.get(idx)
                    if entry is None:
                        entry = {
                            "id": tc.get("id") or f"call_{idx}",
                            "type": tc.get("type") or "function",
                            "function": {"name": "", "arguments": ""},
                        }
                        tool_calls_by_idx[idx] = entry
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        a = fn["arguments"]
                        entry["function"]["arguments"] += a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)

        t_end = time.perf_counter()
        ttft_s = round((first_tok_t - t_req), 3) if first_tok_t is not None else round(t_end - t_req, 3)
        total_s = round(t_end - t_req, 3)
        if timings:
            if not stats.get("decode_tok_s") and timings.get("predicted_per_second"):
                try:
                    stats["decode_tok_s"] = float(timings["predicted_per_second"])
                except (TypeError, ValueError):
                    pass
            if not stats.get("cached_tokens") and timings.get("cache_n"):
                try:
                    stats["cached_tokens"] = int(timings["cache_n"])
                except (TypeError, ValueError):
                    pass
            if not usage.get("prompt_tokens") and (timings.get("prompt_n") or timings.get("cache_n")):
                try:
                    usage["prompt_tokens"] = int(timings.get("prompt_n") or 0) + int(timings.get("cache_n") or 0)
                except (TypeError, ValueError):
                    pass
            if not usage.get("completion_tokens") and timings.get("predicted_n"):
                try:
                    usage["completion_tokens"] = int(timings["predicted_n"])
                except (TypeError, ValueError):
                    pass
        if not stats.get("cached_tokens") and isinstance(usage, dict):
            ptd = usage.get("prompt_tokens_details")
            if isinstance(ptd, dict) and ptd.get("cached_tokens"):
                try:
                    stats["cached_tokens"] = int(ptd["cached_tokens"])
                except (TypeError, ValueError):
                    pass
        if not stats.get("decode_tok_s"):
            gen_tok = int(stats.get("completion_tokens") or (usage.get("completion_tokens") if isinstance(usage, dict) else 0) or 0)
            decode_s = (t_end - first_tok_t) if first_tok_t is not None else (t_end - t_req)
            if gen_tok >= 2 and decode_s >= 0.05:
                stats["decode_tok_s"] = round(gen_tok / decode_s, 2)
        ordered_tcs = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx.keys())]
        return {
            "thinking": "".join(thinking_parts),
            "content": "".join(content_parts),
            "tool_calls": ordered_tcs,
            "finish_reason": finish_reason,
            "stats": stats,
            "timings": timings,
            "usage": usage,
            "stuck": stuck,
            "ttft_s": ttft_s,
            "total_s": total_s,
        }


def _error_message(body: Any) -> str:
    """Pull the human-readable message out of an OpenAI-style error body."""
    obj = body
    if isinstance(body, (str, bytes)):
        try:
            obj = json.loads(body)
        except Exception:
            txt = body.decode("utf-8", "replace") if isinstance(body, bytes) else body
            return txt.strip()[:500] or "no details"
    if isinstance(obj, dict):
        err = obj.get("error", obj)
        if isinstance(err, dict):
            return str(err.get("message") or err.get("detail") or json.dumps(err))[:500]
        if err:
            return str(err)[:500]
    return json.dumps(obj)[:500]


def _make_linux_pdeathsig_preexec(parent_pid: int) -> Optional[Callable[[], None]]:
    """Return a preexec_fn on Linux that sets PR_SET_PDEATHSIG=SIGTERM on the child.

    Because `fermion serve` runs in its own session (`start_new_session=True`), terminal SIGHUP
    or an abrupt parent death (SIGKILL, SIGQUIT, crash) would otherwise orphan it in GPU VRAM.
    `PR_SET_PDEATHSIG` instructs the Linux kernel to send SIGTERM to the child the instant the
    parent process exits for any reason.
    """
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        libc = ctypes.CDLL(None)
        prctl = libc.prctl
        prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        prctl.restype = ctypes.c_int
        pr_set_pdeathsig = 1
        sig = int(signal.SIGTERM)
    except Exception:
        return None

    def _set_pdeathsig() -> None:
        try:
            prctl(pr_set_pdeathsig, sig, 0, 0, 0)
            if os.getppid() != parent_pid:
                os.kill(os.getpid(), sig)
        except Exception:
            pass

    return _set_pdeathsig


@dataclass
class ManagedServer:
    """Handle for a `fermion serve` child process or Strata runtime started automatically by Collider."""

    process: Optional[subprocess.Popen]
    status: Dict[str, Any]
    log_path: Optional[str] = None
    strata_profile: Optional[str] = None
    strata_started: bool = False
    pid_file: Optional[str] = None
    _atexit_registered: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.process is not None or (self.strata_started and self.strata_profile):
            try:
                atexit.register(self.stop)
                self._atexit_registered = True
            except Exception:
                pass

    def stop(self) -> bool:
        """Stop the server Collider started (and anything it spawned). Safe to call more than once.

        Returns True if a live child process or Strata runtime was stopped.
        """
        if self._atexit_registered:
            self._atexit_registered = False
            try:
                atexit.unregister(self.stop)
            except Exception:
                pass
        if self.strata_started and self.strata_profile:
            prof = self.strata_profile
            self.strata_started = False
            res = stop_strata_profile(prof)
            return bool(res.get("stopped"))
        proc = self.process
        if proc is None or proc.poll() is not None:
            self._unlink_pid_file()
            return False
        posix = os.name == "posix"
        try:
            if posix:
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except BaseException:
            try:
                proc.terminate()
            except BaseException:
                pass
        # Wait even if a stray Ctrl-C (KeyboardInterrupt) arrives during shutdown so we always
        # reach the SIGKILL fallback instead of leaving the model resident in GPU VRAM.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                self._unlink_pid_file()
                return True
            try:
                proc.wait(timeout=min(0.25, max(0.05, deadline - time.monotonic())))
                self._unlink_pid_file()
                return True
            except subprocess.TimeoutExpired:
                continue
            except BaseException:
                continue
        try:
            if posix:
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except BaseException:
            try:
                proc.kill()
            except BaseException:
                pass
        try:
            proc.wait(timeout=3.0)
        except BaseException:
            pass
        self._unlink_pid_file()
        return True

    def _unlink_pid_file(self) -> None:
        if self.pid_file:
            try:
                if os.path.exists(self.pid_file):
                    os.unlink(self.pid_file)
            except OSError:
                pass
            self.pid_file = None


def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1")


def _fermion_studio_dir() -> str:
    home = os.environ.get("FERMION_HOME", "").strip()
    base = os.path.expanduser(home) if home else os.path.join(os.path.expanduser("~"), ".fermion")
    return os.path.join(base, "studio")


def _fermion_pid_files(port: int) -> tuple[str, str]:
    d = _fermion_studio_dir()
    if int(port) == 8000:
        return os.path.join(d, "server.pid"), os.path.join(d, "server.json")
    return os.path.join(d, f"server_{int(port)}.pid"), os.path.join(d, f"server_{int(port)}.json")


def _pid_alive(pid: int) -> bool:
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="replace") as f:
                stat = f.read()
            rp = stat.rfind(")")
            if rp != -1 and stat[rp + 2 : rp + 3] == "Z":
                return False
        except OSError:
            pass
    return True


def _pid_looks_like_fermion_serve(pid: int) -> bool:
    if not _pid_alive(pid):
        return False
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read().replace(b"\x00", b" ").decode("utf-8", errors="replace").lower()
            return ("fermion" in raw) and ("serve" in raw)
        except OSError:
            return False
    if os.name == "posix":
        try:
            proc = subprocess.run(
                ["ps", "-p", str(pid), "-o", "args="],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            low = (proc.stdout or "").lower()
            return ("fermion" in low) and ("serve" in low)
        except Exception:
            return False
    return True


def find_local_fermion_pid(port: int) -> Optional[int]:
    """Return the live PID of a local `fermion serve` on `port` from its PID file, if verified."""
    pid_path, _ = _fermion_pid_files(port)
    try:
        with open(pid_path, "r", encoding="utf-8") as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return None
    if _pid_looks_like_fermion_serve(pid):
        return pid
    return None


def _orochi_pid_file(port: int) -> str:
    return os.path.join(_fermion_studio_dir(), f"orochi_{int(port)}.pid")


def _pid_looks_like_orochi(pid: int) -> bool:
    if not _pid_alive(pid):
        return False
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read().replace(b"\x00", b" ").decode("utf-8", errors="replace").lower()
            return "orochi" in raw
        except OSError:
            return False
    if os.name == "posix":
        try:
            proc = subprocess.run(
                ["ps", "-p", str(pid), "-o", "args="],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            return "orochi" in (proc.stdout or "").lower()
        except Exception:
            return False
    return True


def find_local_orochi_pid(port: int) -> Optional[int]:
    """Return the live PID of a Collider-managed local `orochi` server on `port`, if verified."""
    pid_path = _orochi_pid_file(port)
    try:
        with open(pid_path, "r", encoding="utf-8") as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return None
    if _pid_looks_like_orochi(pid):
        return pid
    return None


def find_orochi_command() -> Optional[List[str]]:
    """Locate the `orochi` CLI binary on PATH or in `~/.local/bin`."""
    exe = shutil.which("orochi")
    if exe:
        return [exe]
    cand = os.path.join(os.path.expanduser("~"), ".local", "bin", "orochi")
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return [cand]
    return None


def _ninfer_pid_file(port: int) -> str:
    return os.path.join(_fermion_studio_dir(), f"ninfer_{int(port)}.pid")


def _pid_looks_like_ninfer(pid: int) -> bool:
    if not _pid_alive(pid):
        return False
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read().replace(b"\x00", b" ").decode("utf-8", errors="replace").lower()
            return "ninfer-serve" in raw or "ninfer" in raw
        except OSError:
            return False
    if os.name == "posix":
        try:
            proc = subprocess.run(
                ["ps", "-p", str(pid), "-o", "args="],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            low = (proc.stdout or "").lower()
            return "ninfer-serve" in low or "ninfer" in low
        except Exception:
            return False
    return True


def find_local_ninfer_pid(port: int) -> Optional[int]:
    """Return the live PID of a Collider-managed local `ninfer-serve` on `port`, if verified."""
    pid_path = _ninfer_pid_file(port)
    try:
        with open(pid_path, "r", encoding="utf-8") as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return None
    if _pid_looks_like_ninfer(pid):
        return pid
    return None


def find_ninfer_command() -> Optional[List[str]]:
    """Locate `ninfer-serve` on PATH, in `~/.local/bin`, or under `~/.local/opt/ninfer-all`."""
    exe = shutil.which("ninfer-serve")
    if exe:
        return [exe]
    home = os.path.expanduser("~")
    cand = os.path.join(home, ".local", "bin", "ninfer-serve")
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return [cand]
    opt_root = os.path.join(home, ".local", "opt", "ninfer-all")
    if os.path.isdir(opt_root):
        direct = os.path.join(opt_root, "ninfer-serve")
        if os.path.isfile(direct) and os.access(direct, os.X_OK):
            return [direct]
        try:
            for entry in sorted(os.listdir(opt_root), reverse=True):
                sub = os.path.join(opt_root, entry, "ninfer-serve")
                if os.path.isfile(sub) and os.access(sub, os.X_OK):
                    return [sub]
        except OSError:
            pass
    return None


def _parse_ctx_tokens(ctx: Optional[str], default: int = 16384) -> int:
    if ctx is None:
        return default
    raw = str(ctx).strip().lower()
    if not raw:
        return default
    try:
        if raw.endswith("k"):
            return max(2048, int(float(raw[:-1]) * 1024))
        return max(2048, int(raw))
    except ValueError:
        return default


def find_strata_command() -> Optional[List[str]]:
    """Locate the `strata` CLI command on PATH or in `~/.local/bin`."""
    exe = shutil.which("strata")
    if exe:
        return [exe]
    cand = os.path.join(os.path.expanduser("~"), ".local", "bin", "strata")
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return [cand]
    return None


def start_strata_profile(
    profile_name: str,
    client: ColliderClient,
    *,
    quiet: bool = False,
    wait_s: int = 180,
    check_first: bool = True,
) -> Dict[str, Any]:
    """Start a saved Strata profile via `strata runtime start --profile <name>` and wait until ready."""
    if check_first:
        st = client.status(timeout=1.5)
        if st is not None:
            return st
    strata_cmd = find_strata_command()
    if not strata_cmd:
        raise RuntimeError(
            f"No server is running at {client.base_url} and the `strata` CLI was not found on PATH."
        )
    if not quiet:
        print(
            f"[collider] Starting Strata profile `{profile_name}` on {client.base_url} ...",
            file=sys.stderr,
            flush=True,
        )
    try:
        proc = subprocess.run(
            [*strata_cmd, "runtime", "start", "--profile", profile_name, "--wait", str(int(wait_s))],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(wait_s) + 30.0,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Timed out waiting for Strata profile `{profile_name}` to start.") from None
    except OSError as exc:
        raise RuntimeError(f"Could not run `strata runtime start`: {exc}") from None
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"`strata runtime start --profile {profile_name}` failed (exit {proc.returncode})"
            + (f": {detail[:400]}" if detail else ".")
        )
    st = client.status(timeout=3.0)
    if st is None:
        raise RuntimeError(
            f"Strata profile `{profile_name}` started but {client.base_url} did not respond."
        )
    return st


def stop_strata_profile(profile_name: str, *, timeout: float = 40.0) -> Dict[str, Any]:
    """Stop a running saved Strata profile via `strata runtime stop --profile <name>`."""
    strata_cmd = find_strata_command()
    if not strata_cmd:
        return {
            "stopped": False,
            "kind": "strata",
            "profile": profile_name,
            "message": "Strata CLI not found on PATH.",
        }
    try:
        proc = subprocess.run(
            [*strata_cmd, "runtime", "stop", "--profile", profile_name],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "stopped": False,
            "kind": "strata",
            "profile": profile_name,
            "message": f"Failed to stop Strata profile `{profile_name}`: {exc}",
        }
    out = (proc.stdout or proc.stderr or "").strip()
    low = out.lower()
    if proc.returncode == 0 and "not running" not in low:
        return {
            "stopped": True,
            "kind": "strata",
            "profile": profile_name,
            "message": f"Stopped Strata profile `{profile_name}`; GPU memory freed.",
        }
    return {
        "stopped": False,
        "kind": "strata",
        "profile": profile_name,
        "message": out or f"Strata profile `{profile_name}` was not running.",
    }


def _detect_strata_profile_for_client(client: ColliderClient) -> Optional[str]:
    """If `client` points at a running local Strata server, identify its saved profile name."""
    st = client.status(timeout=1.0)
    if not isinstance(st, dict) or str(st.get("service") or "").lower() != "strata":
        return None
    strata_cmd = find_strata_command()
    if not strata_cmd:
        return None
    try:
        proc = subprocess.run(
            [*strata_cmd, "profile", "list", "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode != 0:
            return None
        data = json.loads(proc.stdout or "{}")
        profiles = data.get("profiles") if isinstance(data, dict) else None
        if not isinstance(profiles, list):
            return None
    except Exception:
        return None
    target_port = int(client.port)
    for item in profiles:
        pname = item.get("name") if isinstance(item, dict) else (item if isinstance(item, str) else None)
        if not pname:
            continue
        try:
            sp = subprocess.run(
                [*strata_cmd, "runtime", "status", "--profile", str(pname), "--json"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            if sp.returncode != 0:
                continue
            sdata = json.loads(sp.stdout or "{}")
            api_url = str(sdata.get("api_url") or "")
            parsed = urllib.parse.urlparse(api_url)
            if parsed.port == target_port and str(sdata.get("state") or "").lower() not in ("", "stopped"):
                return str(pname)
        except Exception:
            continue
    return None


def stop_local_server(
    client: ColliderClient,
    *,
    stop_fermion: bool = True,
    unload_ollama: bool = True,
    unload_llama: bool = True,
    unload_strata: bool = True,
    strata_profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Stop a running local `fermion serve` or Strata runtime, or unload Ollama / llama-server models.

    Only operates on loopback addresses (`127.0.0.1`, `localhost`, `::1`).
    """
    if not _is_loopback(client.host):
        return {
            "stopped": False,
            "kind": "remote",
            "message": f"Refusing to stop non-local server at {client.base_url}.",
        }

    if unload_strata and strata_profile:
        s_res = stop_strata_profile(strata_profile)
        if s_res.get("stopped"):
            return s_res

    orochi_pid = find_local_orochi_pid(client.port)
    if orochi_pid is not None:
        opid_path = _orochi_pid_file(client.port)
        sent_o = False
        if os.name == "posix":
            try:
                pgid = os.getpgid(orochi_pid)
                os.killpg(pgid, signal.SIGTERM) if pgid == orochi_pid else os.kill(orochi_pid, signal.SIGTERM)
                sent_o = True
            except ProcessLookupError:
                sent_o = True
            except OSError:
                try:
                    os.kill(orochi_pid, signal.SIGTERM)
                    sent_o = True
                except OSError:
                    pass
        else:
            try:
                os.kill(orochi_pid, signal.SIGTERM)
                sent_o = True
            except OSError:
                pass
        if sent_o:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and _pid_alive(orochi_pid):
                time.sleep(0.1)
            if _pid_alive(orochi_pid) and os.name == "posix":
                try:
                    pgid = os.getpgid(orochi_pid)
                    os.killpg(pgid, signal.SIGKILL) if pgid == orochi_pid else os.kill(orochi_pid, signal.SIGKILL)
                except OSError:
                    try:
                        os.kill(orochi_pid, signal.SIGKILL)
                    except OSError:
                        pass
                end_k = time.monotonic() + 2.0
                while time.monotonic() < end_k and _pid_alive(orochi_pid):
                    time.sleep(0.1)
            if not _pid_alive(orochi_pid):
                try:
                    if os.path.exists(opid_path):
                        os.unlink(opid_path)
                except OSError:
                    pass
                return {
                    "stopped": True,
                    "kind": "orochi",
                    "pid": orochi_pid,
                    "message": f"Stopped local Orochi server (pid {orochi_pid}) on port {client.port}; GPU memory freed.",
                }

    ninfer_pid = find_local_ninfer_pid(client.port)
    if ninfer_pid is not None:
        npid_path = _ninfer_pid_file(client.port)
        sent_n = False
        if os.name == "posix":
            try:
                pgid = os.getpgid(ninfer_pid)
                os.killpg(pgid, signal.SIGTERM) if pgid == ninfer_pid else os.kill(ninfer_pid, signal.SIGTERM)
                sent_n = True
            except ProcessLookupError:
                sent_n = True
            except OSError:
                try:
                    os.kill(ninfer_pid, signal.SIGTERM)
                    sent_n = True
                except OSError:
                    pass
        else:
            try:
                os.kill(ninfer_pid, signal.SIGTERM)
                sent_n = True
            except OSError:
                pass
        if sent_n:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and _pid_alive(ninfer_pid):
                time.sleep(0.1)
            if _pid_alive(ninfer_pid) and os.name == "posix":
                try:
                    pgid = os.getpgid(ninfer_pid)
                    os.killpg(pgid, signal.SIGKILL) if pgid == ninfer_pid else os.kill(ninfer_pid, signal.SIGKILL)
                except OSError:
                    try:
                        os.kill(ninfer_pid, signal.SIGKILL)
                    except OSError:
                        pass
                end_k = time.monotonic() + 2.0
                while time.monotonic() < end_k and _pid_alive(ninfer_pid):
                    time.sleep(0.1)
            if not _pid_alive(ninfer_pid):
                try:
                    if os.path.exists(npid_path):
                        os.unlink(npid_path)
                except OSError:
                    pass
                return {
                    "stopped": True,
                    "kind": "ninfer",
                    "pid": ninfer_pid,
                    "message": f"Stopped local ninfer-serve (pid {ninfer_pid}) on port {client.port}; GPU memory freed.",
                }

    if stop_fermion:
        pid = find_local_fermion_pid(client.port)
        if pid is not None:
            pid_path, meta_path = _fermion_pid_files(client.port)
            sent = False
            if os.name == "posix":
                try:
                    pgid = os.getpgid(pid)
                    if pgid == pid:
                        os.killpg(pid, signal.SIGTERM)
                    else:
                        os.kill(pid, signal.SIGTERM)
                    sent = True
                except ProcessLookupError:
                    sent = True
                except OSError:
                    try:
                        os.kill(pid, signal.SIGTERM)
                        sent = True
                    except OSError:
                        pass
            else:
                try:
                    os.kill(pid, signal.SIGTERM)
                    sent = True
                except OSError:
                    pass

            if sent:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and _pid_alive(pid):
                    time.sleep(0.1)
                if _pid_alive(pid) and os.name == "posix":
                    try:
                        pgid = os.getpgid(pid)
                        if pgid == pid:
                            os.killpg(pid, signal.SIGKILL)
                        else:
                            os.kill(pid, signal.SIGKILL)
                    except OSError:
                        try:
                            os.kill(pid, signal.SIGKILL)
                        except OSError:
                            pass
                    end_k = time.monotonic() + 2.0
                    while time.monotonic() < end_k and _pid_alive(pid):
                        time.sleep(0.1)
                if not _pid_alive(pid):
                    for p in (pid_path, meta_path):
                        try:
                            if os.path.exists(p):
                                os.unlink(p)
                        except OSError:
                            pass
                    return {
                        "stopped": True,
                        "kind": "fermion",
                        "pid": pid,
                        "message": f"Stopped local fermion server (pid {pid}) on port {client.port}; GPU memory freed.",
                    }

    if unload_ollama:
        ps_info = client.get_json("/api/ps", timeout=1.0)
        tags_info = None if isinstance(ps_info, dict) else client.get_json("/api/tags", timeout=1.0)
        if isinstance(ps_info, dict) or isinstance(tags_info, dict):
            targets: List[str] = []
            if isinstance(ps_info, dict) and isinstance(ps_info.get("models"), list):
                for m in ps_info["models"]:
                    if isinstance(m, dict):
                        name = str(m.get("name") or m.get("model") or "").strip()
                        if name and name not in targets:
                            targets.append(name)
            if not targets and client.model:
                targets.append(client.model)
            unloaded: List[str] = []
            for mname in targets:
                res = client.post_json("/api/generate", {"model": mname, "keep_alive": 0}, timeout=10.0)
                if res is not None:
                    unloaded.append(mname)
            if unloaded:
                return {
                    "stopped": True,
                    "kind": "ollama",
                    "models": unloaded,
                    "message": f"Unloaded Ollama model(s) from GPU: {', '.join(unloaded)}.",
                }
            return {
                "stopped": False,
                "kind": "ollama",
                "models": [],
                "message": f"No Ollama models were loaded on {client.base_url}.",
            }

    if unload_llama:
        # llama.cpp router mode (`llama-server --models-preset ...`) exposes GET /models and POST /models/unload
        models_info = client.get_json("/models", timeout=1.0)
        if not isinstance(models_info, dict):
            models_info = client.get_json(client._v1_path("/models"), timeout=1.0)
        if isinstance(models_info, dict) and isinstance(models_info.get("data"), list):
            loaded_ids: List[str] = []
            is_router = False
            for m in models_info["data"]:
                if not isinstance(m, dict):
                    continue
                st_obj = m.get("status")
                if isinstance(st_obj, dict):
                    is_router = True
                    if str(st_obj.get("value") or "").lower() in ("loaded", "loading"):
                        mid = str(m.get("id") or "").strip()
                        if mid and mid not in loaded_ids:
                            loaded_ids.append(mid)
            if not loaded_ids and is_router and client.model:
                loaded_ids.append(client.model)
            if is_router:
                unloaded_l: List[str] = []
                for mid in loaded_ids:
                    res_u = client.post_json("/models/unload", {"model": mid}, timeout=10.0)
                    if res_u is not None:
                        unloaded_l.append(mid)
                if unloaded_l:
                    return {
                        "stopped": True,
                        "kind": "llama",
                        "models": unloaded_l,
                        "message": f"Unloaded llama-server model(s) from GPU: {', '.join(unloaded_l)}.",
                    }
                return {
                    "stopped": False,
                    "kind": "llama",
                    "models": [],
                    "message": f"No llama-server models were loaded on {client.base_url}.",
                }

    if unload_strata and not strata_profile and _is_port_open(client.host, client.port):
        detected_sp = _detect_strata_profile_for_client(client)
        if detected_sp:
            s_res = stop_strata_profile(detected_sp)
            if s_res.get("stopped"):
                return s_res

    return {
        "stopped": False,
        "kind": "none",
        "message": f"No managed local fermion, Strata, Ollama, or llama-server model found at {client.base_url}.",
    }


def unload_other_local_profiles(
    profiles: Dict[str, Dict[str, Any]],
    target_base_url: str,
    *,
    quiet: bool = False,
) -> List[Dict[str, Any]]:
    """In low-VRAM mode, unload/stop any OTHER configured local profile holding GPU VRAM."""
    target_norm = normalize_base_url(target_base_url)
    seen: set[tuple[str, str]] = set()
    results: List[Dict[str, Any]] = []
    for pname, pcfg in (profiles or {}).items():
        if not isinstance(pcfg, dict):
            continue
        raw_base = str(pcfg.get("base_url") or "").strip()
        if not raw_base:
            continue
        norm_base = normalize_base_url(raw_base)
        if norm_base == target_norm:
            continue
        sp = str(pcfg.get("strata_profile") or "").strip() or None
        dedup_key = (norm_base, sp or "")
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        c = ColliderClient(
            base_url=norm_base,
            api_key=str(pcfg.get("api_key") or DEFAULT_API_KEY),
            model=str(pcfg.get("model") or DEFAULT_MODEL),
        )
        try:
            if not _is_loopback(c.host):
                continue
            if (
                not _is_port_open(c.host, c.port)
                and find_local_fermion_pid(c.port) is None
                and find_local_orochi_pid(c.port) is None
                and find_local_ninfer_pid(c.port) is None
            ):
                continue
            res = stop_local_server(c, strata_profile=sp)
            if res.get("stopped"):
                results.append(res)
                if not quiet:
                    print(f"[collider] GPU swap ({pname}): {res.get('message')}", file=sys.stderr, flush=True)
        finally:
            c.close()
    return results


def _is_port_open(host: str, port: int) -> bool:
    try:
        infos = socket.getaddrinfo(host, int(port), type=socket.SOCK_STREAM)
    except OSError:
        return False
    for fam, stype, proto, _cn, addr in infos:
        try:
            with socket.socket(fam, stype, proto) as s:
                s.settimeout(0.25)
                if s.connect_ex(addr) == 0:
                    return True
        except OSError:
            continue
    return False


def find_fermion_command() -> Optional[List[str]]:
    """Locate the `fermion` command from fermion-research: next to this Python, on PATH, or as a module."""
    # Prefer the `fermion` installed next to this Python (same environment as Collider), then PATH.
    bindir = os.path.dirname(os.path.abspath(sys.executable))
    for name in ("fermion", "fermion.exe"):
        cand = os.path.join(bindir, name)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return [cand]
    exe = shutil.which("fermion")
    if exe:
        return [exe]
    try:
        import importlib.util

        if importlib.util.find_spec("fermion") is not None and importlib.util.find_spec("fermion.cli") is not None:
            return [sys.executable, "-c", "import sys; from fermion.cli import main; sys.argv[0] = 'fermion'; sys.exit(main())"]
    except Exception:
        pass
    return None


MAX_SERVER_LOG_BYTES = 2 * 1024 * 1024  # 2 MiB per log file (1 backup => <= 4 MiB total)


def _rotate_server_log(log_path: str, max_bytes: int = MAX_SERVER_LOG_BYTES) -> None:
    """Rotate `collider-serve.log` to `.1` once it exceeds `max_bytes` so logs stay bounded."""
    try:
        if os.path.isfile(log_path) and os.path.getsize(log_path) >= max(1, int(max_bytes)):
            os.replace(log_path, log_path + ".1")
    except OSError:
        pass


def _server_log_path() -> str:
    home = os.environ.get("FERMION_HOME", "").strip()
    base = os.path.expanduser(home) if home else os.path.join(os.path.expanduser("~"), ".fermion")
    d = os.path.join(base, "studio")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        import tempfile

        d = tempfile.gettempdir()
    return os.path.join(d, "collider-serve.log")


def _log_reason(log_path: str) -> str:
    """The last meaningful lines of the auto-started server's log (no Python traceback frames)."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 8192))
            txt = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    lines = [ln.rstrip() for ln in txt.replace("\r", "\n").splitlines() if ln.strip()]
    keep = [ln for ln in lines if not ln.startswith(("Traceback", "  File ", "    ")) and "%|" not in ln]
    return "\n".join(keep[-3:])


def ensure_local_server(
    client: ColliderClient,
    *,
    autostart: bool = True,
    kv: str = "auto",
    ctx: Optional[str] = None,
    no_spec: bool = False,
    low_vram: bool = False,
    effort: str = "medium",
    strata_profile: Optional[str] = None,
    orochi_model: Optional[str] = None,
    orochi_vram_cap_mb: Optional[int] = None,
    orochi_vram_reserve: Optional[float] = None,
    ninfer_model: Optional[str] = None,
    ninfer_args: Optional[List[str]] = None,
    quiet: bool = False,
    startup_timeout: float = 1800.0,
) -> ManagedServer:
    """Connect to a running OpenAI server or auto-spawn `fermion serve`, `ninfer-serve`, `orochi run`, or Strata runtime.

    The first start downloads the model weights, so the wait is long; it ends early if the
    server process exits, and Ctrl-C stops the half-started server.
    """
    st = client.status(timeout=1.5)
    if st is not None:
        return ManagedServer(process=None, status=st, strata_profile=strata_profile, strata_started=False)

    if ninfer_model:
        raw_model = str(ninfer_model).strip()
        model_path = os.path.expanduser(raw_model)
        if not autostart or not _is_loopback(client.host):
            raise RuntimeError(
                f"No ninfer-serve responding at {client.base_url}.\n"
                f"Start it with:\n  ninfer-serve {model_path} --host {client.host} --port {client.port}"
            )
        if _is_port_open(client.host, client.port):
            raise RuntimeError(
                f"Port {client.port} on {client.host} is in use by a program that is not an OpenAI-compatible server."
            )
        ninfer_cmd = find_ninfer_command()
        if not ninfer_cmd:
            raise RuntimeError(
                f"No server is running at {client.base_url} and `ninfer-serve` was not found on PATH, ~/.local/bin, or ~/.local/opt/ninfer-all."
            )
        looks_like_local = raw_model.startswith(("~", "/", "./", "../")) or raw_model.endswith(".ninfer")
        if looks_like_local and not os.path.exists(model_path):
            raise RuntimeError(f"ninfer model file not found: {model_path}")
        ctx_tokens = _parse_ctx_tokens(ctx, default=32768)
        extra_args = [str(a) for a in (ninfer_args or []) if str(a).strip()]
        cmd_n = [
            *ninfer_cmd,
            model_path,
            "--model-id",
            str(client.model or os.path.basename(model_path)),
            "--host",
            str(client.host),
            "--port",
            str(client.port),
        ]
        if "--max-context" not in extra_args:
            cmd_n.extend(["--max-context", str(ctx_tokens)])
        if "--kv-capacity" not in extra_args:
            cmd_n.extend(["--kv-capacity", str(ctx_tokens)])
        cmd_n.extend(extra_args)
        log_path_n = os.path.join(os.path.dirname(_server_log_path()), f"collider-ninfer-{int(client.port)}.log")
        _rotate_server_log(log_path_n)
        if not quiet:
            print(
                f"[collider] Starting ninfer-serve ({os.path.basename(model_path)} · ctx={ctx_tokens}) on http://{client.host}:{client.port}/v1 ...",
                file=sys.stderr,
                flush=True,
            )
        log_f_n = open(log_path_n, "ab")
        ninfer_cwd = os.path.dirname(os.path.realpath(ninfer_cmd[0])) if os.path.exists(ninfer_cmd[0]) else None
        popen_kw_n: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": log_f_n,
            "stderr": subprocess.STDOUT,
            "start_new_session": (os.name == "posix"),
            "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if sys.platform == "win32" else 0,
        }
        if ninfer_cwd and os.path.isdir(ninfer_cwd):
            popen_kw_n["cwd"] = ninfer_cwd
        pdeath_n = _make_linux_pdeathsig_preexec(os.getpid())
        if pdeath_n is not None:
            popen_kw_n["preexec_fn"] = pdeath_n
        try:
            proc_n = subprocess.Popen(cmd_n, **popen_kw_n)
        except OSError as exc:
            log_f_n.close()
            raise RuntimeError(f"Could not start `ninfer-serve`: {exc}") from None
        finally:
            try:
                log_f_n.close()
            except Exception:
                pass
        pid_file_n = _ninfer_pid_file(client.port)
        try:
            os.makedirs(os.path.dirname(pid_file_n), exist_ok=True)
            with open(pid_file_n, "w", encoding="utf-8") as pf:
                pf.write(str(proc_n.pid))
        except OSError:
            pid_file_n = None
        managed_n = ManagedServer(process=proc_n, status={}, log_path=log_path_n, pid_file=pid_file_n)
        t0_n = time.time()
        next_note_n = t0_n + 20.0
        try:
            while time.time() - t0_n < startup_timeout:
                if proc_n.poll() is not None:
                    reason_n = _log_reason(log_path_n)
                    raise RuntimeError(
                        f"`ninfer-serve` exited (code {proc_n.returncode})"
                        + (f":\n{reason_n}" if reason_n else ".")
                        + f"\nFull log: {log_path_n}"
                    )
                st_n = client.status(timeout=1.5)
                if st_n is not None:
                    managed_n.status = st_n
                    return managed_n
                if not quiet and time.time() >= next_note_n:
                    print(
                        f"[collider] ninfer-serve loading weights ({int(time.time() - t0_n)}s)... Log: {log_path_n}",
                        file=sys.stderr,
                        flush=True,
                    )
                    next_note_n = time.time() + 30.0
                time.sleep(0.25)
        except BaseException:
            managed_n.stop()
            raise
        managed_n.stop()
        raise RuntimeError(
            f"Timed out after {startup_timeout:.0f}s waiting for ninfer-serve at {client.base_url}. Log: {log_path_n}"
        )

    if orochi_model:
        model_path = os.path.expanduser(str(orochi_model).strip())
        if not autostart or not _is_loopback(client.host):
            raise RuntimeError(
                f"No Orochi server responding at {client.base_url}.\n"
                f"Start it with:\n  orochi run {model_path} --port {client.port}"
            )
        if _is_port_open(client.host, client.port):
            raise RuntimeError(
                f"Port {client.port} on {client.host} is in use by a program that is not an OpenAI-compatible server."
            )
        orochi_cmd = find_orochi_command()
        if not orochi_cmd:
            raise RuntimeError(
                f"No server is running at {client.base_url} and the `orochi` binary was not found on PATH or ~/.local/bin."
            )
        if not os.path.exists(model_path):
            raise RuntimeError(f"Orochi model file not found: {model_path}")
        ctx_tokens = _parse_ctx_tokens(ctx, default=16384)
        cmd_o = [*orochi_cmd, "run", model_path, "--port", str(client.port), "--ctx", str(ctx_tokens)]
        if orochi_vram_reserve is not None:
            cmd_o.extend(["--vram-reserve", str(float(orochi_vram_reserve))])
        log_path_o = os.path.join(os.path.dirname(_server_log_path()), f"collider-orochi-{int(client.port)}.log")
        _rotate_server_log(log_path_o)
        if not quiet:
            print(
                f"[collider] Starting Orochi ({os.path.basename(model_path)} · ctx={ctx_tokens}) on http://{client.host}:{client.port}/v1 ...",
                file=sys.stderr,
                flush=True,
            )
        child_env_o = dict(os.environ)
        if orochi_vram_cap_mb is not None:
            child_env_o["OROCHI_VRAM_CAP_MB"] = str(int(orochi_vram_cap_mb))
        log_f_o = open(log_path_o, "ab")
        popen_kw_o: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": log_f_o,
            "stderr": subprocess.STDOUT,
            "env": child_env_o,
            "start_new_session": (os.name == "posix"),
            "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if sys.platform == "win32" else 0,
        }
        pdeath_o = _make_linux_pdeathsig_preexec(os.getpid())
        if pdeath_o is not None:
            popen_kw_o["preexec_fn"] = pdeath_o
        try:
            proc_o = subprocess.Popen(cmd_o, **popen_kw_o)
        except OSError as exc:
            log_f_o.close()
            raise RuntimeError(f"Could not start `orochi run`: {exc}") from None
        finally:
            try:
                log_f_o.close()
            except Exception:
                pass
        pid_file_o = _orochi_pid_file(client.port)
        try:
            os.makedirs(os.path.dirname(pid_file_o), exist_ok=True)
            with open(pid_file_o, "w", encoding="utf-8") as pf:
                pf.write(str(proc_o.pid))
        except OSError:
            pid_file_o = None
        managed_o = ManagedServer(process=proc_o, status={}, log_path=log_path_o, pid_file=pid_file_o)
        t0_o = time.time()
        next_note_o = t0_o + 25.0
        try:
            while time.time() - t0_o < startup_timeout:
                if proc_o.poll() is not None:
                    reason_o = _log_reason(log_path_o)
                    raise RuntimeError(
                        f"`orochi run` exited (code {proc_o.returncode})"
                        + (f":\n{reason_o}" if reason_o else ".")
                        + f"\nFull log: {log_path_o}"
                    )
                st_o = client.status(timeout=1.5)
                if st_o is not None:
                    managed_o.status = st_o
                    return managed_o
                if not quiet and time.time() >= next_note_o:
                    print(
                        f"[collider] Orochi loading slabs ({int(time.time() - t0_o)}s)... Log: {log_path_o}",
                        file=sys.stderr,
                        flush=True,
                    )
                    next_note_o = time.time() + 30.0
                time.sleep(0.5)
        except BaseException:
            managed_o.stop()
            raise
        managed_o.stop()
        raise RuntimeError(
            f"Timed out after {startup_timeout:.0f}s waiting for Orochi at {client.base_url}. Log: {log_path_o}"
        )

    if strata_profile:
        if not autostart or not _is_loopback(client.host):
            raise RuntimeError(
                f"No Strata server responding at {client.base_url}.\n"
                f"Start it with:\n  strata runtime start --profile {strata_profile}"
            )
        st = start_strata_profile(strata_profile, client, quiet=quiet, check_first=False)
        return ManagedServer(process=None, status=st, strata_profile=strata_profile, strata_started=True)

    if not autostart or not _is_loopback(client.host):
        raise RuntimeError(
            f"No server responding at {client.base_url}.\n"
            f"Start one locally with:\n"
            f"  pip install -U fermion-research\n"
            f"  fermion serve {client.model} --kv {kv}" + (f" --ctx {ctx}" if ctx else "")
        )

    if _is_port_open(client.host, client.port):
        raise RuntimeError(
            f"Port {client.port} on {client.host} is in use by a program that is not an OpenAI-compatible server. "
            f"Stop it, or point Collider at another port with --base-url."
        )

    fermion_cmd = find_fermion_command()
    if not fermion_cmd:
        raise RuntimeError(
            f"No server is running at {client.base_url} and the `fermion` command was not found.\n"
            "Install the Neutrino-2 runtime and start it:\n"
            "  pip install -U fermion-research\n"
            f"  fermion serve {client.model} --kv {kv}"
        )

    eff_ctx = ctx or ("32k" if low_vram else None)
    eff_kv = resolve_kv_alias("compact" if (low_vram and str(kv or "auto").lower() == "auto") else kv, ctx=eff_ctx)
    cmd = [
        *fermion_cmd,
        "serve",
        client.model,
        "--host",
        client.host,
        "--port",
        str(client.port),
        "--kv",
        eff_kv,
        "--effort",
        effort,
    ]
    if eff_ctx:
        cmd.extend(["--ctx", str(eff_ctx)])
    if no_spec or low_vram:
        cmd.append("--no-spec")
    if low_vram:
        cmd.extend(["--parallel", "1"])

    log_path = _server_log_path()
    ctx_str = f" · {str(eff_ctx).upper()} ctx" if eff_ctx else ""
    lv_str = " · low-VRAM" if low_vram else ""
    if not quiet:
        print(
            f"[collider] Starting `fermion serve {client.model}` "
            f"({local_cache_label(eff_kv, ctx=eff_ctx)}{ctx_str}{lv_str}) on http://{client.host}:{client.port}/v1 ...",
            file=sys.stderr,
            flush=True,
        )

    _rotate_server_log(log_path)
    log_f = open(log_path, "ab")
    popen_kw: Dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_f,
        "stderr": subprocess.STDOUT,
        "start_new_session": (os.name == "posix"),
        # Windows: its own process group, so a Ctrl-C in Collider does not also stop the server it started
        "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if sys.platform == "win32" else 0,
    }
    if low_vram:
        child_env = dict(os.environ)
        child_env.setdefault("N2_ATTN_ELEMS_FIXED", "1")
        child_env.setdefault("N2_ATTN_ELEMS", "1000000")
        popen_kw["env"] = child_env
    pdeath_fn = _make_linux_pdeathsig_preexec(os.getpid())
    if pdeath_fn is not None:
        popen_kw["preexec_fn"] = pdeath_fn
    try:
        proc = subprocess.Popen(cmd, **popen_kw)
    except OSError as exc:
        log_f.close()
        raise RuntimeError(f"Could not start `fermion serve`: {exc}") from None
    finally:
        try:
            log_f.close()
        except Exception:
            pass
    managed = ManagedServer(process=proc, status={}, log_path=log_path)

    t0 = time.time()
    next_note = t0 + 20.0
    try:
        while time.time() - t0 < startup_timeout:
            if proc.poll() is not None:
                reason = _log_reason(log_path)
                raise RuntimeError(
                    f"`fermion serve {client.model}` exited (code {proc.returncode})"
                    + (f":\n{reason}" if reason else ".")
                    + f"\nFull log: {log_path}"
                )
            st = client.status(timeout=0.5)
            if st is not None:
                managed.status = st
                return managed
            if not quiet and time.time() >= next_note:
                print(
                    f"[collider] Still starting ({int(time.time() - t0)}s). The first start downloads the model weights. "
                    f"Log: {log_path}",
                    file=sys.stderr,
                    flush=True,
                )
                next_note = time.time() + 30.0
            time.sleep(0.25)
    except BaseException:
        managed.stop()
        raise

    managed.stop()
    raise RuntimeError(
        f"Timed out after {startup_timeout:.0f}s waiting for the server at {client.base_url}. Log: {log_path}"
    )


_GPU_RAM_CACHE: Dict[str, Any] = {"ts": 0.0, "val": None}


def read_gpu_ram_snapshot(*, cache_ttl: float = 2.0) -> Optional[Dict[str, Any]]:
    """Return a lightweight local GPU VRAM + system RAM snapshot (cached for `cache_ttl` seconds).

    Pure stdlib: probes `nvidia-smi` (if available) and `/proc/meminfo` (on Linux). Returns `None`
    when neither GPU nor RAM telemetry is available.
    """
    now = time.monotonic()
    if cache_ttl > 0 and (now - float(_GPU_RAM_CACHE.get("ts") or 0.0)) < cache_ttl and _GPU_RAM_CACHE.get("val") is not None:
        return dict(_GPU_RAM_CACHE["val"])

    snap: Dict[str, Any] = {}
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=0.8,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first.split(",")]
                if len(parts) >= 3:
                    snap["gpu_name"] = parts[0]
                    snap["vram_used_mib"] = int(float(parts[1]))
                    snap["vram_total_mib"] = int(float(parts[2]))
                    if len(parts) >= 4:
                        try:
                            snap["gpu_util"] = int(float(parts[3]))
                        except ValueError:
                            pass
        except Exception:
            pass

    if sys.platform.startswith("linux"):
        try:
            info: Dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    cols = ln.split()
                    if len(cols) >= 2 and cols[1].isdigit():
                        info[cols[0].rstrip(":")] = int(cols[1])
            total_kib = info.get("MemTotal", 0)
            avail_kib = info.get("MemAvailable", info.get("MemFree", 0))
            if total_kib > 0:
                snap["ram_total_gib"] = round(total_kib / (1024 * 1024), 2)
                snap["ram_avail_gib"] = round(avail_kib / (1024 * 1024), 2)
                snap["ram_used_gib"] = round(max(0, total_kib - avail_kib) / (1024 * 1024), 2)
        except OSError:
            pass

    if not snap:
        return None
    _GPU_RAM_CACHE["ts"] = now
    _GPU_RAM_CACHE["val"] = dict(snap)
    return snap


def probe_local_profiles(
    profiles: Dict[str, Dict[str, Any]],
    *,
    active_base_url: Optional[str] = None,
    timeout: float = 0.4,
) -> List[Dict[str, Any]]:
    """Inspect configured loopback profile endpoints and report whether each is running/loaded."""
    by_url: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for pname, pcfg in (profiles or {}).items():
        if not isinstance(pcfg, dict):
            continue
        raw_base = str(pcfg.get("base_url") or "").strip()
        if not raw_base:
            continue
        norm = normalize_base_url(raw_base)
        by_url.setdefault(norm, []).append((pname, pcfg))
    if active_base_url:
        norm_act = normalize_base_url(active_base_url)
        by_url.setdefault(norm_act, [])

    rows: List[Dict[str, Any]] = []
    for norm_url, members in sorted(by_url.items()):
        c = ColliderClient(base_url=norm_url)
        try:
            if not _is_loopback(c.host):
                continue
            names = [m[0] for m in members]
            if not _is_port_open(c.host, c.port):
                rows.append({"base_url": norm_url, "profiles": names, "state": "stopped", "loaded_models": []})
                continue
            loaded: List[str] = []
            kind = "server"
            # Check llama-server router /models first
            m_info = c.get_json("/models", timeout=timeout)
            if isinstance(m_info, dict) and isinstance(m_info.get("data"), list):
                saw_status = False
                for item in m_info["data"]:
                    if isinstance(item, dict) and isinstance(item.get("status"), dict):
                        saw_status = True
                        if str(item["status"].get("value") or "").lower() in ("loaded", "loading"):
                            mid = str(item.get("id") or "").strip()
                            if mid:
                                loaded.append(mid)
                if saw_status:
                    kind = "llama-server"
            if kind == "server":
                ps_info = c.get_json("/api/ps", timeout=timeout)
                if isinstance(ps_info, dict) and isinstance(ps_info.get("models"), list):
                    kind = "ollama"
                    for item in ps_info["models"]:
                        if isinstance(item, dict):
                            mn = str(item.get("name") or item.get("model") or "").strip()
                            if mn:
                                loaded.append(mn)
            if kind == "server":
                st = c.status(timeout=timeout)
                if isinstance(st, dict):
                    svc = str(st.get("service") or "").lower()
                    kind = svc or ("fermion" if st.get("kv_label") else "openai")
                    mn = str(st.get("model") or "").strip()
                    if mn and st.get("loaded", True):
                        loaded.append(mn)
            state = "loaded" if loaded else "idle"
            rows.append(
                {
                    "base_url": norm_url,
                    "profiles": names,
                    "kind": kind,
                    "state": state,
                    "loaded_models": loaded,
                }
            )
        finally:
            c.close()
    return rows
