"""Zero-dependency Model Context Protocol (MCP) stdio & Streamable HTTP/SSE bridge for Fermion Collider.

Connects local stdio MCP servers (`command`) and Streamable HTTP / SSE MCP servers (`url`)
over JSON-RPC 2.0, exposing their tools (and optional resources) directly inside Collider's
OpenAI tool registry.

Servers that fail to start, hang, or speak malformed JSON-RPC are skipped with one
clear line on stderr; the other servers keep working. Every request has a timeout,
and every server process (with its children) is stopped when Collider exits.
"""
from __future__ import annotations

import atexit
import http.client
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

from .tools import ToolRegistry, ToolSpec

DEFAULT_STARTUP_TIMEOUT = 30.0
DEFAULT_CALL_TIMEOUT = 120.0

_LIVE: "weakref.WeakSet[_MCPBridgeBase]" = weakref.WeakSet()
_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _one_line(text: str, limit: int = 300) -> str:
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _env_float(name: str, default: float) -> float:
    try:
        v = float(os.environ.get(name, ""))
        return v if v > 0 else default
    except ValueError:
        return default


def _expand_header_env(value: str) -> str:
    return _ENV_PLACEHOLDER_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)


def _approx_b64_bytes(b64: str) -> int:
    s = (b64 or "").strip()
    if not s:
        return 0
    pad = 2 if s.endswith("==") else (1 if s.endswith("=") else 0)
    return max(0, (len(s) * 3) // 4 - pad)


def format_mcp_content(res: Dict[str, Any], tool_name: str = "") -> str:
    """Format an MCP `tools/call` or `resources/read` result cleanly without dumping raw base64 blobs."""
    content = res.get("content")
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            kind = str(item.get("type") or "")
            if kind == "text":
                parts.append(str(item.get("text", "")))
            elif kind in ("image", "audio"):
                mime = item.get("mimeType") or f"{kind}/unknown"
                nbytes = _approx_b64_bytes(str(item.get("data") or ""))
                parts.append(f"[{kind}: {mime}, ~{nbytes} bytes]")
            elif kind == "resource":
                rc = item.get("resource") if isinstance(item.get("resource"), dict) else {}
                uri = rc.get("uri") or "unknown"
                mime = rc.get("mimeType") or ""
                mime_s = f" ({mime})" if mime else ""
                if "text" in rc:
                    parts.append(f"[resource {uri}{mime_s}]\n{rc['text']}")
                elif "blob" in rc:
                    nbytes = _approx_b64_bytes(str(rc.get("blob") or ""))
                    parts.append(f"[resource {uri}{mime_s}: binary blob, ~{nbytes} bytes]")
                else:
                    parts.append(f"[resource {uri}{mime_s}]")
            elif kind == "resource_link":
                uri = item.get("uri") or ""
                nm = item.get("name") or uri
                parts.append(f"[resource link: {nm} ({uri})]")
            else:
                compact = dict(item)
                for blob_key in ("data", "blob"):
                    if isinstance(compact.get(blob_key), str) and len(compact[blob_key]) > 256:
                        compact[blob_key] = f"<{len(compact[blob_key])} chars omitted>"
                parts.append(json.dumps(compact, ensure_ascii=False))
        text = "\n".join(parts)
    elif isinstance(res.get("contents"), list):
        # MCP `resources/read` payload
        parts = []
        for rc in res["contents"]:
            if not isinstance(rc, dict):
                parts.append(str(rc))
                continue
            uri = rc.get("uri") or "unknown"
            mime = rc.get("mimeType") or ""
            mime_s = f" ({mime})" if mime else ""
            if "text" in rc:
                parts.append(f"[resource {uri}{mime_s}]\n{rc['text']}")
            elif "blob" in rc:
                nbytes = _approx_b64_bytes(str(rc.get("blob") or ""))
                parts.append(f"[resource {uri}{mime_s}: binary blob, ~{nbytes} bytes]")
            else:
                parts.append(json.dumps(rc, ensure_ascii=False))
        text = "\n".join(parts)
    else:
        text = json.dumps(res, ensure_ascii=False)
    if res.get("isError"):
        return json.dumps({"error": text or f"{tool_name or 'tool'} failed"}, ensure_ascii=False)
    return text


class MCPError(RuntimeError):
    """An MCP server could not be started, stopped, timed out, or answered with an error."""

    def __init__(self, server: str, reason: str):
        self.server = server
        self.reason = _one_line(reason)
        super().__init__(f"MCP server {server!r}: {self.reason}")


class _MCPBridgeBase:
    """Shared MCP tool/resource discovery, registration, and live refresh logic."""

    def __init__(self, name: str, timeout: Optional[float], startup_timeout: Optional[float]):
        self.name = name
        self.timeout = float(timeout) if timeout else _env_float("COLLIDER_MCP_TIMEOUT", DEFAULT_CALL_TIMEOUT)
        self.startup_timeout = (
            float(startup_timeout)
            if startup_timeout
            else _env_float("COLLIDER_MCP_STARTUP_TIMEOUT", DEFAULT_STARTUP_TIMEOUT)
        )
        self._capabilities: Dict[str, Any] = {}
        self._tools_dirty = threading.Event()
        self._registry: Optional[ToolRegistry] = None
        self._prefix = False
        self._include_resources = True
        self._registered_tools: List[str] = []

    def start(self) -> Dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        if self._registry is not None:
            self._registry.remove_refresh_hook(self.refresh_if_needed)
            self._registry = None

    @property
    def running(self) -> bool:
        raise NotImplementedError

    def _rpc(self, method: str, params: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        raise NotImplementedError

    def __enter__(self) -> "_MCPBridgeBase":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # -- MCP methods ----------------------------------------------------------

    def list_tools(self, timeout: Optional[float] = None) -> List[Dict[str, Any]]:
        res = self._rpc("tools/list", {}, timeout=timeout)
        tools = res.get("tools") or []
        if not isinstance(tools, list):
            raise MCPError(self.name, "malformed tools/list answer (tools is not a list)")
        return [t for t in tools if isinstance(t, dict)]

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        res = self._rpc("tools/call", {"name": tool_name, "arguments": arguments})
        return format_mcp_content(res, tool_name=tool_name)

    def list_resources(self, timeout: Optional[float] = None) -> List[Dict[str, Any]]:
        res = self._rpc("resources/list", {}, timeout=timeout)
        resources = res.get("resources") or []
        if not isinstance(resources, list):
            raise MCPError(self.name, "malformed resources/list answer (resources is not a list)")
        return [r for r in resources if isinstance(r, dict)]

    def read_resource(self, uri: str, timeout: Optional[float] = None) -> str:
        res = self._rpc("resources/read", {"uri": uri}, timeout=timeout)
        return format_mcp_content(res, tool_name=f"resources/read({uri})")

    def _register_tool_list(self, registry: ToolRegistry, tools: List[Dict[str, Any]], *, prefix: bool) -> List[str]:
        added: List[str] = []
        for t in tools:
            orig_name = str(t.get("name") or "")
            if not orig_name:
                continue
            reg_name = f"{self.name}__{orig_name}" if prefix else orig_name
            schema = t.get("inputSchema")
            if not isinstance(schema, dict):
                schema = {"type": "object", "properties": {}, "required": []}
            desc = str(t.get("description") or f"MCP tool {orig_name} from {self.name}")

            def _make_handler(remote_name: str):
                def _handler(args: Dict[str, Any], _base_dir: str) -> str:
                    try:
                        return self.call_tool(remote_name, args)
                    except MCPError as exc:
                        return json.dumps({"error": str(exc)}, ensure_ascii=False)

                return _handler

            registry.register(
                ToolSpec(
                    name=reg_name,
                    description=desc,
                    parameters=schema,
                    handler=_make_handler(orig_name),
                    source=f"mcp:{self.name}",
                )
            )
            added.append(reg_name)
        return added

    def _register_resource_tools(self, registry: ToolRegistry) -> List[str]:
        res_cap = self._capabilities.get("resources")
        if res_cap is None or res_cap is False:
            return []
        added: List[str] = []
        list_name = f"{self.name}__list_resources"
        read_name = f"{self.name}__read_resource"

        def _handle_list(_args: Dict[str, Any], _base_dir: str) -> str:
            try:
                return json.dumps(self.list_resources(), ensure_ascii=False)
            except MCPError as exc:
                return json.dumps({"error": str(exc)}, ensure_ascii=False)

        def _handle_read(args: Dict[str, Any], _base_dir: str) -> str:
            uri = str(args.get("uri") or "").strip()
            if not uri:
                return json.dumps({"error": "uri is required"})
            try:
                return self.read_resource(uri)
            except MCPError as exc:
                return json.dumps({"error": str(exc)}, ensure_ascii=False)

        registry.register(
            ToolSpec(
                name=list_name,
                description=f"List available MCP resources exposed by server {self.name!r}.",
                parameters={"type": "object", "properties": {}, "required": []},
                handler=_handle_list,
                source=f"mcp:{self.name}",
                read_only=True,
            )
        )
        registry.register(
            ToolSpec(
                name=read_name,
                description=f"Read an MCP resource by URI from server {self.name!r}.",
                parameters={
                    "type": "object",
                    "properties": {"uri": {"type": "string", "description": "Resource URI to read."}},
                    "required": ["uri"],
                },
                handler=_handle_read,
                source=f"mcp:{self.name}",
                read_only=True,
            )
        )
        added.extend([list_name, read_name])
        return added

    def register_into(
        self,
        registry: ToolRegistry,
        *,
        prefix: bool = False,
        include_resources: bool = True,
    ) -> List[str]:
        """Discover all tools (and resources if advertised) from this MCP server and register them."""
        tools = self.list_tools(timeout=self.startup_timeout)
        added = self._register_tool_list(registry, tools, prefix=prefix)
        if include_resources:
            added.extend(self._register_resource_tools(registry))
        self._registry = registry
        self._prefix = prefix
        self._include_resources = include_resources
        self._registered_tools = list(added)
        self._tools_dirty.clear()
        registry.add_refresh_hook(self.refresh_if_needed)
        return added

    def refresh_tools(self) -> List[str]:
        """Re-fetch `tools/list` and update registered tools in the attached `ToolRegistry`."""
        reg = self._registry
        if reg is None:
            return []
        self._tools_dirty.clear()
        tools = self.list_tools(timeout=self.startup_timeout)
        for old_name in self._registered_tools:
            spec = reg.get(old_name)
            if spec is not None and spec.source == f"mcp:{self.name}":
                reg.unregister(old_name)
        added = self._register_tool_list(reg, tools, prefix=self._prefix)
        if self._include_resources:
            added.extend(self._register_resource_tools(reg))
        self._registered_tools = list(added)
        return added

    def refresh_if_needed(self) -> List[str]:
        """Refresh registered tools if the server sent `notifications/tools/list_changed`."""
        if not self._tools_dirty.is_set():
            return []
        try:
            return self.refresh_tools()
        except MCPError:
            return []


class MCPServerBridge(_MCPBridgeBase):
    """Minimal JSON-RPC 2.0 stdio client for a single MCP server process."""

    def __init__(
        self,
        name: str,
        command: str,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        cwd: Optional[str] = None,
        startup_timeout: Optional[float] = None,
    ):
        super().__init__(name, timeout=timeout, startup_timeout=startup_timeout)
        self.command = command
        self.args = list(args or [])
        self.env = dict(env or {})
        self.cwd = cwd
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stderr_file = None
        self._bad_lines = 0
        self._last_bad_line = ""

    # -- process management -------------------------------------------------

    def start(self) -> Dict[str, Any]:
        """Start the server process and run the MCP `initialize` handshake."""
        merged_env = dict(os.environ)
        merged_env.update(self.env)
        # stderr goes to a temp file: a chatty server can never fill a pipe and block.
        self._stderr_file = tempfile.TemporaryFile()
        popen_kw: Dict[str, Any] = {}
        if os.name == "posix":
            # Own process group, so Ctrl-C in the terminal does not kill the server mid-session.
            popen_kw["start_new_session"] = True
        try:
            self._proc = subprocess.Popen(
                [self.command, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_file,
                env=merged_env,
                cwd=self.cwd,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **popen_kw,
            )
        except FileNotFoundError:
            self.close()
            if self.cwd and not Path(self.cwd).is_dir():
                raise MCPError(self.name, f"working directory not found: {self.cwd}") from None
            raise MCPError(self.name, f"command not found: {self.command}") from None
        except OSError as exc:
            self.close()
            raise MCPError(self.name, f"could not start {self.command}: {exc.strerror or exc}") from None
        _LIVE.add(self)
        threading.Thread(target=self._reader, args=(self._proc.stdout,), daemon=True).start()
        try:
            init_res = self._rpc(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "fermion-collider", "version": _collider_version()},
                },
                timeout=self.startup_timeout,
            )
            caps = init_res.get("capabilities")
            self._capabilities = caps if isinstance(caps, dict) else {}
            self._notify("notifications/initialized", {})
        except BaseException:
            self.close()
            raise
        return init_res

    def close(self) -> None:
        """Stop the server and any processes it started. Safe to call more than once."""
        super().close()
        proc = self._proc
        self._proc = None
        _LIVE.discard(self)
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                _signal_tree(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    _signal_tree(proc, getattr(signal, "SIGKILL", signal.SIGTERM))
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
            except Exception:
                pass
            # The server exited; stop anything it left running in its process group.
            _signal_tree(proc, signal.SIGTERM, leader_gone=True)
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
        f = self._stderr_file
        self._stderr_file = None
        if f is not None:
            try:
                f.close()
            except Exception:
                pass

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # -- JSON-RPC -------------------------------------------------------------

    def _reader(self, stream) -> None:
        try:
            for line in stream:
                if "notifications/tools/list_changed" in line:
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict) and obj.get("method") == "notifications/tools/list_changed":
                            self._tools_dirty.set()
                            continue
                    except json.JSONDecodeError:
                        pass
                self._lines.put(line)
        except Exception:
            pass
        finally:
            self._lines.put(None)

    def _stderr_tail(self) -> str:
        f = self._stderr_file
        if f is None:
            return ""
        try:
            f.flush()
            f.seek(0)
            lines = [ln.strip() for ln in f.read().decode("utf-8", errors="replace").splitlines() if ln.strip()]
            return lines[-1] if lines else ""
        except Exception:
            return ""

    def _died_reason(self, method: str) -> str:
        code = None
        if self._proc is not None:
            try:
                code = self._proc.wait(timeout=0.5)
            except Exception:
                code = self._proc.poll()
        reason = f"exited during {method}" + (f" (exit code {code})" if code is not None else "")
        tail = self._stderr_tail()
        if tail:
            reason += f": {tail}"
        elif self._bad_lines:
            reason += f"; it printed non-JSON-RPC output: {self._last_bad_line!r}"
        return reason

    def _write(self, msg: Dict[str, Any], method: str) -> None:
        if not self._proc or not self._proc.stdin:
            raise MCPError(self.name, "is not running")
        try:
            self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            raise MCPError(self.name, self._died_reason(method)) from None

    def _notify(self, method: str, params: Dict[str, Any]) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params}, method)

    def _rpc(self, method: str, params: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        limit = float(timeout if timeout is not None else self.timeout)
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._write({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}, method)
            deadline = time.monotonic() + limit
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    reason = f"no answer to {method} within {limit:g}s"
                    if self._bad_lines:
                        reason += f"; it printed non-JSON-RPC output: {self._last_bad_line!r}"
                    raise MCPError(self.name, reason)
                try:
                    line = self._lines.get(timeout=min(left, 0.25))
                except queue.Empty:
                    continue
                if line is None:
                    self._lines.put(None)
                    raise MCPError(self.name, self._died_reason(method))
                line = line.strip()
                if not line:
                    continue
                try:
                    resp = json.loads(line)
                except json.JSONDecodeError:
                    self._bad_lines += 1
                    self._last_bad_line = _one_line(line, 80)
                    continue
                if not isinstance(resp, dict):
                    self._bad_lines += 1
                    self._last_bad_line = _one_line(line, 80)
                    continue
                if "method" in resp:
                    if resp.get("method") == "notifications/tools/list_changed":
                        self._tools_dirty.set()
                    continue  # server notification or request; Collider does not answer these
                if resp.get("id") != req_id:
                    continue  # late answer to an earlier, timed-out or interrupted request
                if resp.get("error") is not None:
                    err = resp["error"]
                    msg = err.get("message") if isinstance(err, dict) else err
                    raise MCPError(self.name, f"{method} failed: {msg}")
                if "result" not in resp:
                    raise MCPError(self.name, f"malformed JSON-RPC answer to {method} (no result or error)")
                res = resp["result"]
                if res is None:
                    return {}
                if not isinstance(res, dict):
                    raise MCPError(self.name, f"malformed JSON-RPC answer to {method} (result is not an object)")
                return res


class HTTPMCPServerBridge(_MCPBridgeBase):
    """Zero-dependency MCP Streamable HTTP & SSE client (JSON-RPC 2.0 over stdlib http.client)."""

    def __init__(
        self,
        name: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        startup_timeout: Optional[float] = None,
        expand_env: bool = True,
    ):
        super().__init__(name, timeout=timeout, startup_timeout=startup_timeout)
        self.url = url.strip()
        parsed = urlparse(self.url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise MCPError(self.name, f"invalid MCP server URL: {url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        # `${ENV_VAR}` in headers is filled in only for configs the user wrote, never for repository-supplied ones.
        self.headers = {str(k): (_expand_header_env(str(v)) if expand_env else str(v)) for k, v in (headers or {}).items()}
        self._lock = threading.Lock()
        self._next_id = 1
        self._session_id: Optional[str] = None
        self._started = False

    def _make_conn(self, timeout: float) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(self._host, self._port, timeout=timeout)
        return http.client.HTTPConnection(self._host, self._port, timeout=timeout)

    def _req_headers(self) -> Dict[str, str]:
        h = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": f"fermion-collider/{_collider_version()}",
        }
        h.update(self.headers)
        if self._session_id:
            h["Mcp-Session-Id"] = self._session_id
        return h

    def _send_http(self, payload: Dict[str, Any], *, method_name: str, req_id: Optional[int], timeout: float) -> Optional[Dict[str, Any]]:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn = self._make_conn(timeout)
        try:
            try:
                conn.request("POST", self._path, body=raw, headers=self._req_headers())
                resp = conn.getresponse()
            except TimeoutError:
                raise MCPError(self.name, f"no answer to {method_name} within {timeout:g}s") from None
            except (ConnectionError, OSError, http.client.HTTPException) as exc:
                raise MCPError(self.name, f"HTTP request failed during {method_name}: {exc}") from None

            sid = resp.getheader("Mcp-Session-Id") or resp.getheader("mcp-session-id")
            if sid:
                self._session_id = sid.strip()

            if resp.status in (202, 204):
                resp.read()
                return None if req_id is None else {}
            if resp.status != 200:
                body_txt = resp.read().decode("utf-8", errors="replace").strip()
                raise MCPError(self.name, f"{method_name} returned HTTP {resp.status}: {_one_line(body_txt, 200)}")

            ctype = (resp.getheader("Content-Type") or "").lower()
            if "text/event-stream" in ctype:
                return self._parse_sse_response(resp, method_name=method_name, req_id=req_id)

            body_bytes = resp.read()
            if req_id is None and not body_bytes.strip():
                return None
            try:
                obj = json.loads(body_bytes.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                raise MCPError(self.name, f"malformed JSON answer to {method_name}: {exc}") from None

            if isinstance(obj, list):
                match = next((x for x in obj if isinstance(x, dict) and x.get("id") == req_id), None)
                if match is None:
                    raise MCPError(self.name, f"no matching JSON-RPC id in batch answer to {method_name}")
                obj = match
            if not isinstance(obj, dict):
                raise MCPError(self.name, f"malformed JSON-RPC answer to {method_name}")
            return self._unwrap_rpc_obj(obj, method_name)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _parse_sse_response(
        self,
        resp: http.client.HTTPResponse,
        *,
        method_name: str,
        req_id: Optional[int],
    ) -> Dict[str, Any]:
        data_lines: List[str] = []
        matched: Optional[Dict[str, Any]] = None

        def flush_event() -> Optional[Dict[str, Any]]:
            if not data_lines:
                return None
            payload_str = "\n".join(data_lines).strip()
            data_lines.clear()
            if not payload_str or payload_str == "[DONE]":
                return None
            try:
                obj = json.loads(payload_str)
            except json.JSONDecodeError:
                return None
            if not isinstance(obj, dict):
                return None
            if obj.get("method") == "notifications/tools/list_changed":
                self._tools_dirty.set()
                return None
            if req_id is not None and obj.get("id") == req_id:
                return obj
            return None

        while True:
            try:
                raw_line = resp.readline()
            except TimeoutError:
                raise MCPError(self.name, f"no answer to {method_name} within timeout") from None
            except (ConnectionError, OSError, http.client.HTTPException) as exc:
                raise MCPError(self.name, f"SSE stream interrupted during {method_name}: {exc}") from None
            if not raw_line:
                hit = flush_event()
                if hit is not None:
                    matched = hit
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                hit = flush_event()
                if hit is not None:
                    matched = hit
                    break
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())

        if req_id is None:
            return {}
        if matched is None:
            raise MCPError(self.name, f"SSE stream ended without a JSON-RPC answer to {method_name}")
        return self._unwrap_rpc_obj(matched, method_name)

    def _unwrap_rpc_obj(self, obj: Dict[str, Any], method_name: str) -> Dict[str, Any]:
        if obj.get("error") is not None:
            err = obj["error"]
            msg = err.get("message") if isinstance(err, dict) else err
            raise MCPError(self.name, f"{method_name} failed: {msg}")
        if "result" not in obj:
            raise MCPError(self.name, f"malformed JSON-RPC answer to {method_name} (no result or error)")
        res = obj["result"]
        if res is None:
            return {}
        if not isinstance(res, dict):
            raise MCPError(self.name, f"malformed JSON-RPC answer to {method_name} (result is not an object)")
        return res

    def start(self) -> Dict[str, Any]:
        """Run the MCP `initialize` handshake over HTTP."""
        init_res = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "fermion-collider", "version": _collider_version()},
            },
            timeout=self.startup_timeout,
        )
        caps = init_res.get("capabilities")
        self._capabilities = caps if isinstance(caps, dict) else {}
        try:
            self._send_http(
                {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                method_name="notifications/initialized",
                req_id=None,
                timeout=min(self.startup_timeout, 10.0),
            )
        except MCPError:
            pass  # Some simple HTTP servers only handle request methods
        self._started = True
        _LIVE.add(self)
        return init_res

    def close(self) -> None:
        super().close()
        self._started = False
        _LIVE.discard(self)
        sid = self._session_id
        self._session_id = None
        if sid:
            conn = self._make_conn(2.0)
            try:
                h = dict(self.headers)
                h["Mcp-Session-Id"] = sid
                conn.request("DELETE", self._path, headers=h)
                conn.getresponse().read()
            except Exception:
                pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

    @property
    def running(self) -> bool:
        return self._started

    def _rpc(self, method: str, params: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        limit = float(timeout if timeout is not None else self.timeout)
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
        res = self._send_http(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
            method_name=method,
            req_id=req_id,
            timeout=limit,
        )
        return res if isinstance(res, dict) else {}


def _signal_tree(proc: subprocess.Popen, sig: int, *, leader_gone: bool = False) -> None:
    """Signal the server's process group (POSIX) or the process itself."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        return
    if leader_gone:
        return
    try:
        if sig == signal.SIGTERM:
            proc.terminate()
        else:
            proc.kill()
    except Exception:
        pass


def close_all_servers() -> None:
    """Stop every MCP server Collider started (also runs at interpreter exit)."""
    for br in list(_LIVE):
        try:
            br.close()
        except Exception:
            pass


atexit.register(close_all_servers)


def _collider_version() -> str:
    try:
        from . import __version__

        return str(__version__)
    except Exception:
        return "1.0"


def _looks_like_path(value: str) -> bool:
    return "/" in value or "\\" in value or value.startswith(".") or os.path.splitext(value)[1] != ""


def _resolve_relative(value: str, config_dir: Path) -> str:
    """Resolve a relative path against the config file's directory.

    Values that are not relative paths (flags, module names, absolute paths) are kept. A path that
    exists next to the config file wins; a path that only exists in the current directory is kept
    as is, so older configs written relative to the working directory still run.
    """
    if not value or value.startswith("-"):
        return value
    expanded = os.path.expanduser(value)
    if os.path.isabs(expanded):
        return expanded
    if not _looks_like_path(value):
        return value
    cand = config_dir / expanded
    if cand.exists():
        return str(cand.resolve())
    return value


def _resolve_command(cmd: str, config_dir: Path) -> str:
    cmd = os.path.expanduser(cmd)
    if cmd in ("python", "python3") and shutil.which(cmd) is None:
        return sys.executable
    return _resolve_relative(cmd, config_dir)


def _positive_float(value: Any) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def _default_warn(message: str) -> None:
    print(f"✗ {message}", file=sys.stderr, flush=True)


def load_mcp_servers_from_config(
    config_path: str | Path,
    registry: ToolRegistry,
    *,
    warn: Optional[Callable[[str], None]] = None,
    expand_env: bool = True,
) -> List[_MCPBridgeBase]:
    """Load and attach all MCP servers declared in a standard `mcpServers` JSON file.

    `expand_env=False` (repository-supplied configs) leaves `${ENV_VAR}` placeholders in headers as written.

    Supports both stdio servers (`"command"`, `"args"`, `"env"`, `"cwd"`) and Streamable HTTP / SSE
    servers (`"url"`, optional `"headers"`). Relative paths in `command`, `args` and `cwd` are resolved
    against the config file's directory, so a config works from any directory. Optional per-server
    `timeout` and `startupTimeout` are in seconds. A server that fails to start, hangs or answers
    malformed JSON-RPC is skipped with one line through `warn` (stderr by default); the servers that
    started are returned and stay attached.
    """
    warn = warn or _default_warn
    p = Path(config_path).expanduser()
    try:
        p = p.resolve()
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        warn(f"MCP config not found: {p}; no MCP servers attached")
        return []
    except json.JSONDecodeError as exc:
        warn(f"MCP config {p} is not valid JSON ({exc}); no MCP servers attached")
        return []
    except (OSError, UnicodeDecodeError) as exc:
        warn(f"Could not read MCP config {p} ({_one_line(str(exc))}); no MCP servers attached")
        return []
    servers_cfg = data.get("mcpServers", data.get("servers")) if isinstance(data, dict) else None
    if not isinstance(servers_cfg, dict):
        warn(f'MCP config {p} needs an "mcpServers" object of name -> server; no MCP servers attached')
        return []
    cfg_dir = p.parent
    bridges: List[_MCPBridgeBase] = []
    try:
        for name, cfg in servers_cfg.items():
            name = str(name)
            if not isinstance(cfg, dict):
                warn(f'MCP server {name!r} skipped: no "command" in {p.name}')
                continue
            if cfg.get("disabled") is True:
                continue

            has_url = isinstance(cfg.get("url"), str) and bool(cfg.get("url").strip())
            has_cmd = isinstance(cfg.get("command"), str) and bool(cfg.get("command"))
            if not has_url and not has_cmd:
                warn(f'MCP server {name!r} skipped: no "command" or "url" in {p.name}')
                continue

            br: _MCPBridgeBase
            if has_url:
                headers = cfg.get("headers") or {}
                if not isinstance(headers, dict):
                    warn(f'MCP server {name!r} skipped: "headers" must be an object')
                    continue
                try:
                    br = HTTPMCPServerBridge(
                        name=name,
                        url=str(cfg["url"]),
                        headers={str(k): str(v) for k, v in headers.items()},
                        timeout=_positive_float(cfg.get("timeout")),
                        startup_timeout=_positive_float(cfg.get("startupTimeout")),
                        expand_env=expand_env,
                    )
                except MCPError as exc:
                    warn(f"MCP server {name!r} skipped: {exc.reason}")
                    continue
            else:
                args = cfg.get("args") or []
                env = cfg.get("env") or {}
                if not isinstance(args, list) or not isinstance(env, dict):
                    warn(f'MCP server {name!r} skipped: "args" must be a list and "env" an object')
                    continue
                cwd = cfg.get("cwd")
                if cwd:
                    cwd_p = Path(os.path.expanduser(str(cwd)))
                    cwd = str(cwd_p if cwd_p.is_absolute() else (cfg_dir / cwd_p).resolve())
                br = MCPServerBridge(
                    name=name,
                    command=_resolve_command(str(cfg["command"]), cfg_dir),
                    args=[_resolve_relative(str(a), cfg_dir) for a in args],
                    env={str(k): str(v) for k, v in env.items()},
                    cwd=cwd,
                    timeout=_positive_float(cfg.get("timeout")),
                    startup_timeout=_positive_float(cfg.get("startupTimeout")),
                )

            include_resources = bool(cfg.get("resources", True))
            try:
                br.start()
                br.register_into(registry, prefix=bool(cfg.get("prefix", False)), include_resources=include_resources)
            except MCPError as exc:
                br.close()
                warn(f"MCP server {name!r} skipped: {exc.reason}")
                continue
            except Exception as exc:
                br.close()
                warn(f"MCP server {name!r} skipped: {type(exc).__name__}: {_one_line(str(exc))}")
                continue
            bridges.append(br)
    except BaseException:
        # Ctrl-C (or exit) during startup: stop what already started, then let it through.
        for b in bridges:
            b.close()
        raise
    return bridges
