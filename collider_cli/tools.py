"""Extensible Tool Registry and built-in local tools for Fermion Collider."""
from __future__ import annotations

import atexit
import fnmatch
import html.parser
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

MAX_TOOL_OUTPUT_CHARS = 16000
MAX_READ_BYTES = 8 * 1024 * 1024
MAX_FULL_READ_BYTES = 2 * 1024 * 1024  # larger files are read line by line, never whole
MAX_COUNT_SCAN_CHARS = 256 * 1024 * 1024  # past this, read_file stops counting lines
MAX_VIEW_IMAGE_BYTES = 10 * 1024 * 1024
VIEW_IMAGE_SENTINEL = "__collider_image__"

_MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "PNG image"), (b"\xff\xd8\xff", "JPEG image"), (b"GIF8", "GIF image"),
    (b"%PDF", "PDF document"), (b"PK\x03\x04", "ZIP archive (or docx/xlsx/jar/wheel)"), (b"\x1f\x8b", "gzip data"),
    (b"\x7fELF", "ELF executable"), (b"\xcf\xfa\xed\xfe", "Mach-O executable"), (b"SQLite format 3", "SQLite database"),
    (b"BZh", "bzip2 data"), (b"\xfd7zXZ", "xz data"), (b"7z\xbc\xaf", "7-Zip archive"), (b"RIFF", "RIFF (WAV/AVI/WebP)"),
    (b"OggS", "Ogg audio"), (b"fLaC", "FLAC audio"), (b"ID3", "MP3 audio"), (b"\x00asm", "WebAssembly"),
    (b"\x93NUMPY", "NumPy array"), (b"MZ", "Windows executable"),
]


def _binary_kind(head: bytes) -> str:
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WebP image"
    for sig, name in _MAGIC:
        if head.startswith(sig):
            return name
    if len(head) > 12 and head[4:8] == b"ftyp":
        return "MP4/MOV video"
    return ""


def _probe_image(path: Path) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
    """Detect image MIME type and best-effort (width, height) using stdlib only."""
    try:
        with path.open("rb") as fh:
            head = fh.read(65536)
    except OSError:
        return None, None
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        dims = None
        if len(head) >= 24 and head[12:16] == b"IHDR":
            w, h = struct.unpack(">II", head[16:24])
            if w > 0 and h > 0:
                dims = (w, h)
        return "image/png", dims
    if head.startswith((b"GIF87a", b"GIF89a")):
        dims = None
        if len(head) >= 10:
            w, h = struct.unpack("<HH", head[6:10])
            if w > 0 and h > 0:
                dims = (w, h)
        return "image/gif", dims
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        dims = None
        if len(head) >= 30 and head[12:16] == b"VP8X":
            w = 1 + int.from_bytes(head[24:27], "little")
            h = 1 + int.from_bytes(head[27:30], "little")
            if w > 0 and h > 0:
                dims = (w, h)
        elif len(head) >= 30 and head[12:16] == b"VP8 " and head[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", head[26:30])
            w &= 0x3FFF
            h &= 0x3FFF
            if w > 0 and h > 0:
                dims = (w, h)
        elif len(head) >= 25 and head[12:16] == b"VP8L" and head[20] == 0x2F:
            bits = int.from_bytes(head[21:25], "little")
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            if w > 0 and h > 0:
                dims = (w, h)
        return "image/webp", dims
    if head.startswith(b"\xff\xd8\xff"):
        dims = None
        i = 2
        n = len(head)
        while i + 4 <= n:
            if head[i] != 0xFF:
                break
            while i < n and head[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = head[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", head[i : i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF) and seg_len >= 7:
                h, w = struct.unpack(">HH", head[i + 3 : i + 7])
                if w > 0 and h > 0:
                    dims = (w, h)
                break
            i += seg_len
        return "image/jpeg", dims
    return None, None


def _looks_binary(head: bytes) -> bool:
    if not head:
        return False
    if head.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf")):
        return False  # text with a byte-order mark
    if b"\x00" in head or _binary_kind(head):
        return True
    ctrl = sum(1 for c in head if c < 9 or 13 < c < 32)
    return ctrl > len(head) * 0.1


@dataclass
class ToolSpec:
    """Single OpenAI-compatible function tool registered with Collider."""

    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[[Dict[str, Any], str], str]
    source: str = "builtin"
    read_only: bool = False

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _py_type_to_json_schema(ann: Any) -> str:
    if ann in (int, "int"):
        return "integer"
    if ann in (float, "float"):
        return "number"
    if ann in (bool, "bool"):
        return "boolean"
    if ann in (list, "list"):
        return "array"
    if ann in (dict, "dict"):
        return "object"
    return "string"


def _infer_parameters(fn: Callable[..., Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    props: Dict[str, Any] = {}
    required: List[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("base_dir", "workdir", "_ctx"):
            continue
        props[pname] = {"type": _py_type_to_json_schema(param.annotation)}
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": props, "required": required}


class ToolRegistry:
    """Hackable registry for built-in, custom Python, and MCP server tools."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}
        self._refresh_hooks: List[Callable[[], None]] = []
        self._shell_output_cb: Optional[Callable[[str], None]] = None
        self._tasks_cb: Optional[Callable[[List[Dict[str, str]]], str]] = None
        self._delegate_cb: Optional[Callable[[str, int], str]] = None

    def set_shell_output_callback(self, fn: Optional[Callable[[str], None]]) -> None:
        self._shell_output_cb = fn

    def set_session_callbacks(
        self,
        *,
        tasks_cb: Optional[Callable[[List[Dict[str, str]]], str]] = None,
        delegate_cb: Optional[Callable[[str, int], str]] = None,
    ) -> None:
        self._tasks_cb = tasks_cb
        self._delegate_cb = delegate_cb

    def add_refresh_hook(self, fn: Callable[[], None]) -> None:
        if fn not in self._refresh_hooks:
            self._refresh_hooks.append(fn)

    def remove_refresh_hook(self, fn: Callable[[], None]) -> None:
        try:
            self._refresh_hooks.remove(fn)
        except ValueError:
            pass

    def refresh(self) -> None:
        for fn in list(self._refresh_hooks):
            try:
                fn()
            except Exception:
                pass

    def register(self, spec: ToolSpec) -> ToolSpec:
        self._tools[spec.name] = spec
        return spec

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def list_tools(self) -> List[ToolSpec]:
        return list(self._tools.values())

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def openai_schemas(self) -> List[Dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self._tools.values()]

    def tool(
        self,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
        source: str = "custom",
        read_only: bool = False,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator that registers a regular Python function as an agent tool."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            t_name = name or fn.__name__
            t_desc = description or (inspect.getdoc(fn) or f"Run custom tool {t_name}").splitlines()[0]
            t_params = parameters or _infer_parameters(fn)
            sig = inspect.signature(fn)
            accepts_base_dir = "base_dir" in sig.parameters

            takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            accepted = {n for n, p in sig.parameters.items()
                        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}
            required = [n for n, p in sig.parameters.items()
                        if p.default is inspect.Parameter.empty and n not in ("base_dir", "workdir", "_ctx")
                        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)]

            def _wrapper(args: Dict[str, Any], base_dir: str) -> str:
                call_kwargs = dict(args) if takes_any else {k: v for k, v in args.items() if k in accepted}
                missing = [n for n in required if n not in call_kwargs]
                if missing:
                    return json.dumps({"error": f"{t_name} needs the argument(s): {', '.join(missing)}"})
                if accepts_base_dir and "base_dir" not in call_kwargs:
                    call_kwargs["base_dir"] = base_dir
                res = fn(**call_kwargs)
                if isinstance(res, str):
                    return res
                if res is None:
                    return json.dumps({"ok": True})
                return json.dumps(res, ensure_ascii=False, default=str)

            self.register(
                ToolSpec(
                    name=t_name,
                    description=t_desc,
                    parameters=t_params,
                    handler=_wrapper,
                    source=source,
                    read_only=read_only,
                )
            )
            return fn

        return decorator

    def execute(self, name: str, raw_args: Any, base_dir: str) -> str:
        spec = self._tools.get(name)
        if spec is None:
            avail = ", ".join(sorted(self._tools)) or "none"
            return json.dumps({"error": f"Unknown tool: {name!r}. Available tools: {avail}"})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return json.dumps({"error": f"Invalid JSON arguments for {name}: {exc}. Send the arguments as a JSON object."})
        elif isinstance(raw_args, dict):
            args = raw_args
        elif raw_args is None:
            args = {}
        else:
            args = raw_args
        if not isinstance(args, dict):
            return json.dumps({"error": f"Arguments for {name} must be a JSON object, got {type(args).__name__}"})
        try:
            if spec.source == "custom":
                out = _call_with_timeout(spec.handler, args, base_dir, name)
            else:
                out = spec.handler(args, base_dir)
            if out is None:
                return json.dumps({"ok": True})
            out = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
            if len(out) > 4 * MAX_TOOL_OUTPUT_CHARS and spec.source != "builtin":
                out = truncate_lines(out, 4 * MAX_TOOL_OUTPUT_CHARS, f"{name} output")
            return out
        except subprocess.TimeoutExpired:
            return json.dumps({"error": f"Tool {name} timed out"})
        except Exception as exc:
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    def load_plugin_module(self, target: str) -> List[str]:
        """Load a custom Python tool plugin from a file path or importable module name.

        Plugins define `register_tools(registry: ToolRegistry)` or a `TOOLS` list of ToolSpec.
        """
        _alias_collider_cli()
        before = set(self._tools.keys())
        p = Path(target).expanduser()
        try:
            if p.is_file():
                mod_name = f"collider_plugin_{p.stem}"
                spec = importlib.util.spec_from_file_location(mod_name, str(p.resolve()))
                if spec is None or spec.loader is None:
                    raise RuntimeError(f"Cannot load Python plugin from {p}")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            elif target.endswith(".py") or os.sep in target or "/" in target:
                raise RuntimeError(f"Tool module file not found: {p}")
            else:
                mod = importlib.import_module(target)

            if hasattr(mod, "register_tools") and callable(mod.register_tools):
                mod.register_tools(self)
            elif hasattr(mod, "TOOLS"):
                for item in mod.TOOLS:
                    if isinstance(item, ToolSpec) or all(hasattr(item, a) for a in ("name", "parameters", "handler")):
                        self.register(item)
            else:
                raise RuntimeError(
                    f"Plugin {target!r} must define `register_tools(registry)` or `TOOLS = [ToolSpec(...)]`"
                )
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Could not load tool module {target!r}: {type(exc).__name__}: {exc}") from None
        return sorted(set(self._tools.keys()) - before)


def _custom_tool_timeout() -> float:
    try:
        v = float(os.environ.get("COLLIDER_TOOL_TIMEOUT", ""))
        return v if v > 0 else 600.0
    except ValueError:
        return 600.0


def _call_with_timeout(handler, args: Dict[str, Any], base_dir: str, name: str) -> Any:
    """Run a plugin tool, but stop waiting for it after COLLIDER_TOOL_TIMEOUT seconds (default 600).

    Python cannot stop a running function, so a tool that hangs keeps running in the background; the model gets an
    error and the session goes on instead of freezing. Ctrl-C still returns to the prompt at once.
    """
    import threading

    box: Dict[str, Any] = {}

    def run():
        try:
            box["out"] = handler(args, base_dir)
        except BaseException as exc:  # handed to the caller below
            box["exc"] = exc

    t = threading.Thread(target=run, name=f"collider-tool-{name}", daemon=True)
    t.start()
    limit = _custom_tool_timeout()
    t.join(limit)
    if t.is_alive():
        return json.dumps({"error": f"Tool {name} did not finish within {limit:.0f}s; Collider stopped waiting for it"})
    if "exc" in box:
        raise box["exc"]
    return box.get("out")


def _alias_collider_cli() -> None:
    """Let plugins written as `from collider_cli.tools import ...` load in every install of Collider.

    Collider ships inside fermion-research as `fermion._collider`; a plugin that imports `collider_cli`
    then gets this package when no separate checkout is installed.
    """
    pkg = __name__.rsplit(".", 1)[0]
    if pkg == "collider_cli" or "collider_cli" in sys.modules:
        return
    if importlib.util.find_spec("collider_cli") is not None:
        return
    parent = sys.modules.get(pkg)
    if parent is None:
        return
    sys.modules["collider_cli"] = parent
    for sub in ("tools", "client", "agent", "mcp", "cli"):
        full = f"{pkg}.{sub}"
        try:
            sys.modules[f"collider_cli.{sub}"] = importlib.import_module(full)
        except Exception:
            pass


class _HTMLToMarkdown(html.parser.HTMLParser):
    """Minimal stdlib HTML-to-Markdown stripper for token-efficient `web_fetch` results."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template", "head"})
    _BLOCK_TAGS = frozenset({"p", "div", "section", "article", "main", "header", "footer", "blockquote", "tr", "hr"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_pre = False
        self._in_code = False
        self._link_href: Optional[str] = None
        self._link_text: List[str] = []
        self._parts: List[str] = []

    def _emit(self, text: str) -> None:
        if self._link_href is not None:
            self._link_text.append(text)
        else:
            self._parts.append(text)

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._emit(f"\n\n{'#' * int(t[1])} ")
        elif t == "br":
            self._emit("\n")
        elif t == "li":
            self._emit("\n- ")
        elif t == "pre":
            self._in_pre = True
            self._emit("\n```\n")
        elif t == "code" and not self._in_pre:
            self._in_code = True
            self._emit("`")
        elif t == "a":
            href = dict(attrs).get("href")
            if href and not href.startswith(("javascript:", "#")):
                self._link_href = href.strip()
                self._link_text = []
        elif t in self._BLOCK_TAGS:
            self._emit("\n\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._emit("\n\n")
        elif t == "pre":
            self._in_pre = False
            self._emit("\n```\n")
        elif t == "code" and self._in_code:
            self._in_code = False
            self._emit("`")
        elif t == "a" and self._link_href is not None:
            label = " ".join("".join(self._link_text).split())
            href = self._link_href
            self._link_href = None
            self._link_text = []
            if label and label != href:
                self._parts.append(f"[{label}]({href})")
            elif label:
                self._parts.append(label)
        elif t in self._BLOCK_TAGS:
            self._emit("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or not data:
            return
        if self._in_pre:
            self._emit(data)
        else:
            collapsed = re.sub(r"[ \t\r\n]+", " ", data)
            self._emit(collapsed)

    def get_markdown(self) -> str:
        raw = "".join(self._parts)
        lines = [ln.rstrip() for ln in raw.splitlines()]
        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
        return cleaned.strip()


class _DDGLiteParser(html.parser.HTMLParser):
    """Parse DuckDuckGo Lite HTML search results into `(title, url, snippet)` tuples."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: List[Dict[str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._cur_href = ""
        self._cur_title: List[str] = []
        self._cur_snippet: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_d = dict(attrs)
        cls = (attr_d.get("class") or "").lower()
        if t == "a" and "result-link" in cls:
            self._in_link = True
            self._cur_href = str(attr_d.get("href") or "").strip()
            self._cur_title = []
        elif t == "td" and "result-snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "a" and self._in_link:
            self._in_link = False
            title = " ".join("".join(self._cur_title).split())
            url = self._cur_href
            # Unwrap DDG redirect URLs (`//duckduckgo.com/l/?uddg=...`)
            if "uddg=" in url:
                parsed = urllib.parse.urlparse(url)
                qs = urllib.parse.parse_qs(parsed.query)
                if qs.get("uddg"):
                    url = qs["uddg"][0]
            if url.startswith("//"):
                url = "https:" + url
            if title and url:
                self.results.append({"title": title, "url": url, "snippet": ""})
        elif t == "td" and self._in_snippet:
            self._in_snippet = False
            snip = " ".join("".join(self._cur_snippet).split())
            if self.results and snip and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snip

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


def parse_ddg_lite_html(html_text: str, max_results: int = 5) -> List[Dict[str, str]]:
    parser = _DDGLiteParser()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:
        return []
    return parser.results[: max(1, int(max_results))]


def html_to_markdown(html_text: str) -> str:
    """Convert raw HTML to compact Markdown/plain text using stdlib `html.parser`."""
    parser = _HTMLToMarkdown()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:
        return html_text
    return parser.get_markdown()


def _resolve_path(raw: str, base_dir: str) -> Path:
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = Path(base_dir) / p
    return p.resolve()


def _truncate(s: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(s) <= limit:
        return s
    half = limit // 2 - 40
    return f"{s[:half]}\n... [truncated {len(s) - limit} chars] ...\n{s[-half:]}"


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Stop a command started by run_shell_command and everything it spawned."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=2.0)
        return
    except Exception:
        pass
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


MAX_CAPTURE_BYTES = 64 * 1024 * 1024  # per stream; a command that prints more than this is stopped
KEEP_HEAD_BYTES = 256 * 1024  # what is kept of a long output: its start and its end
KEEP_TAIL_BYTES = 256 * 1024

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")


def clean_terminal_text(text: str) -> str:
    """What a terminal would show: no colour codes, and a line redrawn with \\r (a progress bar) keeps its last state."""
    if not text:
        return text
    text = _ANSI_RE.sub("", text)
    if "\r" in text:
        lines = []
        for ln in text.split("\n"):
            if ln.endswith("\r"):
                ln = ln.rstrip("\r")
            if "\r" in ln:
                parts = [x for x in ln.split("\r")]
                ln = next((x for x in reversed(parts) if x.strip()), "")
            lines.append(ln)
        text = "\n".join(lines)
    return text.replace("\x08", "").replace("\x07", "")


def truncate_lines(text: str, limit: int, what: str = "output") -> str:
    """Shorten text to about `limit` chars by keeping whole lines from its start and its end, and say what was cut."""
    if len(text) <= limit:
        return text
    lines = text.split("\n")
    head_budget, tail_budget = int(limit * 0.4), int(limit * 0.6)
    head: List[str] = []
    used = 0
    for ln in lines:
        if used + len(ln) + 1 > head_budget:
            break
        head.append(ln)
        used += len(ln) + 1
    tail: List[str] = []
    used = 0
    for ln in reversed(lines[len(head):]):
        if used + len(ln) + 1 > tail_budget:
            break
        tail.append(ln)
        used += len(ln) + 1
    tail.reverse()
    if not head and not tail:  # one enormous line
        return f"{text[:head_budget]}\n[... {len(text) - head_budget - tail_budget} chars cut ...]\n{text[-tail_budget:]}"
    cut = len(lines) - len(head) - len(tail)
    cut_chars = len(text) - sum(len(x) + 1 for x in head) - sum(len(x) + 1 for x in tail)
    note = f"[... {cut} lines ({cut_chars} chars) of {what} cut here ...]"
    return "\n".join(head + [note] + tail)


def run_shell_command(
    command: str,
    workdir: str,
    timeout_s: float,
    max_bytes: int = MAX_CAPTURE_BYTES,
    on_output: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run a shell command with no stdin, in its own process group.

    Output is read as it arrives. Only its start and its end are kept, so a command that prints a lot still finishes
    normally; a command that prints more than max_bytes on one stream (an endless flood) is stopped. When `on_output`
    is provided, each cleaned non-empty line is forwarded live as it arrives. On timeout or Ctrl-C (KeyboardInterrupt)
    the whole process group is stopped; Ctrl-C is then re-raised.
    """
    import threading

    bash = ("/bin/bash" if os.path.exists("/bin/bash") else shutil.which("bash")) if os.name == "posix" else None
    popen_kw: Dict[str, Any] = dict(cwd=workdir, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if os.name == "posix":
        popen_kw["start_new_session"] = True
    env = dict(os.environ)
    # No pager, no colour, no prompts: there is no terminal on the other end.
    env.update({"PAGER": "cat", "GIT_PAGER": "cat", "TERM": "dumb", "NO_COLOR": "1", "GIT_TERMINAL_PROMPT": "0",
                "DEBIAN_FRONTEND": "noninteractive", "PIP_NO_INPUT": "1", "PYTHONUNBUFFERED": "1"})
    popen_kw["env"] = env
    if bash:
        proc = subprocess.Popen([bash, "-c", command], **popen_kw)
    else:
        proc = subprocess.Popen(command, shell=True, **popen_kw)
    keep_head = min(KEEP_HEAD_BYTES, max_bytes // 2)
    keep_tail = min(KEEP_TAIL_BYTES, max_bytes - keep_head)
    state = {k: {"head": bytearray(), "tail": bytearray(), "total": 0} for k in ("out", "err")}
    flooded = threading.Event()
    cb_lock = threading.Lock()

    def _emit_line(raw_line: str) -> None:
        if on_output is None:
            return
        cleaned = clean_terminal_text(raw_line).strip()
        if not cleaned:
            return
        with cb_lock:
            try:
                on_output(cleaned)
            except Exception:
                pass

    def _pump(stream, key):
        st = state[key]
        line_buf = ""
        try:
            while True:
                chunk = stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536)
                if not chunk:
                    break
                st["total"] += len(chunk)
                if on_output is not None:
                    line_buf += chunk.decode("utf-8", errors="replace")
                    if "\n" in line_buf or "\r" in line_buf:
                        parts = re.split(r"[\r\n]+", line_buf)
                        line_buf = parts[-1]
                        for part in parts[:-1]:
                            _emit_line(part)
                    elif len(line_buf) > 512:
                        _emit_line(line_buf[:512])
                        line_buf = ""
                room = keep_head - len(st["head"])
                if room > 0:
                    st["head"].extend(chunk[:room])
                    chunk = chunk[room:]
                if chunk:
                    st["tail"].extend(chunk)
                    if len(st["tail"]) > keep_tail:
                        del st["tail"][: len(st["tail"]) - keep_tail]
                if st["total"] > max_bytes:
                    flooded.set()
                    break
        except (OSError, ValueError):
            pass
        finally:
            if line_buf:
                _emit_line(line_buf)

    th = [threading.Thread(target=_pump, args=(proc.stdout, "out"), daemon=True),
          threading.Thread(target=_pump, args=(proc.stderr, "err"), daemon=True)]
    for t in th:
        t.start()
    timed_out = False
    deadline = time.monotonic() + float(timeout_s)
    try:
        while proc.poll() is None:
            if flooded.is_set():
                _kill_process_tree(proc)
                break
            if time.monotonic() >= deadline:
                timed_out = True
                _kill_process_tree(proc)
                break
            time.sleep(0.02)
    except BaseException:
        _kill_process_tree(proc)
        raise
    for t in th:
        # A background job (`server &`) can keep the pipes open after the shell exits: do not wait for it.
        t.join(timeout=1.0)
    for t, s in zip(th, (proc.stdout, proc.stderr)):
        if t.is_alive():
            continue  # closing would wait for the background job; the reader ends when it does
        try:
            s.close()
        except Exception:
            pass

    def _text(key: str) -> str:
        st = state[key]
        dec = lambda b: bytes(b).decode("utf-8", errors="replace")
        if not st["tail"]:
            return dec(st["head"])
        dropped = st["total"] - len(st["head"]) - len(st["tail"])
        if dropped <= 0:
            return dec(st["head"] + st["tail"])
        return f"{dec(st['head'])}\n[... {dropped} bytes cut here ...]\n{dec(st['tail'])}"

    out, err = _text("out"), _text("err")
    if flooded.is_set():
        err += f"\n[output passed {max_bytes} bytes; the command was stopped]"
    return {
        "exit_code": None if (timed_out or flooded.is_set()) else proc.returncode,
        "stdout": out,
        "stderr": err,
        "timed_out": timed_out,
        "flooded": flooded.is_set(),
        "stdout_bytes": state["out"]["total"],
        "stderr_bytes": state["err"]["total"],
    }


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a POSIX glob pattern (supporting `**`, `*`, `?`, `[...]`) to a compiled regex."""
    pat = pattern.replace("\\", "/")
    out: List[str] = ["^"]
    i, n = 0, len(pat)
    while i < n:
        c = pat[i]
        if c == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                out.append("\\[")
                i += 1
            else:
                stuff = pat[i + 1 : j].replace("\\", "\\\\")
                if stuff.startswith("!"):
                    stuff = "^" + stuff[1:]
                out.append("[" + stuff + "]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def _find_all_spans(haystack: str, needle: str) -> List[tuple[int, int]]:
    spans: List[tuple[int, int]] = []
    start = 0
    step = len(needle)
    while True:
        pos = haystack.find(needle, start)
        if pos == -1:
            break
        spans.append((pos, pos + step))
        start = pos + step
    return spans


class BackgroundProcessManager:
    """Managed background shell processes (dev servers, watchers) cleaned up automatically on exit."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_id = 1
        self._procs: Dict[str, Dict[str, Any]] = {}

    def start(self, command: str, workdir: str) -> Dict[str, Any]:
        bash = ("/bin/bash" if os.path.exists("/bin/bash") else shutil.which("bash")) if os.name == "posix" else None
        popen_kw: Dict[str, Any] = dict(
            cwd=workdir,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if os.name == "posix":
            popen_kw["start_new_session"] = True
        env = dict(os.environ)
        env.update({"PAGER": "cat", "GIT_PAGER": "cat", "TERM": "dumb", "NO_COLOR": "1", "PYTHONUNBUFFERED": "1"})
        popen_kw["env"] = env
        proc = subprocess.Popen([bash, "-c", command], **popen_kw) if bash else subprocess.Popen(command, shell=True, **popen_kw)

        ring: "deque[str]" = deque(maxlen=500)
        ring_lock = threading.Lock()

        def _reader() -> None:
            buf = ""
            try:
                assert proc.stdout is not None
                while True:
                    chunk = proc.stdout.read1(8192) if hasattr(proc.stdout, "read1") else proc.stdout.read(8192)
                    if not chunk:
                        break
                    buf += chunk.decode("utf-8", errors="replace")
                    if "\n" in buf or "\r" in buf:
                        parts = re.split(r"[\r\n]+", buf)
                        buf = parts[-1]
                        with ring_lock:
                            for p in parts[:-1]:
                                cleaned = clean_terminal_text(p)
                                if cleaned.strip():
                                    ring.append(cleaned)
            except (OSError, ValueError):
                pass
            finally:
                if buf.strip():
                    with ring_lock:
                        ring.append(clean_terminal_text(buf))

        t = threading.Thread(target=_reader, name=f"collider-bg-{proc.pid}", daemon=True)
        t.start()
        with self._lock:
            pid_key = f"bg{self._next_id}"
            self._next_id += 1
            self._procs[pid_key] = {
                "id": pid_key,
                "proc": proc,
                "command": command,
                "workdir": workdir,
                "started_at": time.monotonic(),
                "ring": ring,
                "ring_lock": ring_lock,
                "thread": t,
            }
        return {"ok": True, "id": pid_key, "pid": proc.pid, "command": command, "running": proc.poll() is None}

    def read(self, proc_id: str, tail_lines: int = 80) -> Dict[str, Any]:
        with self._lock:
            entry = self._procs.get(proc_id)
        if entry is None:
            return {"error": f"Unknown background process: {proc_id!r}"}
        proc: subprocess.Popen = entry["proc"]
        n = max(1, min(500, int(tail_lines or 80)))
        with entry["ring_lock"]:
            lines = list(entry["ring"])[-n:]
        rc = proc.poll()
        return {
            "id": proc_id,
            "pid": proc.pid,
            "command": entry["command"],
            "running": rc is None,
            "exit_code": rc,
            "output": truncate_lines("\n".join(lines), 10000, "process output") if lines else "(no output yet)",
        }

    def stop(self, proc_id: str) -> Dict[str, Any]:
        with self._lock:
            entry = self._procs.get(proc_id)
        if entry is None:
            return {"error": f"Unknown background process: {proc_id!r}"}
        proc: subprocess.Popen = entry["proc"]
        _kill_process_tree(proc)
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        return {"ok": True, "id": proc_id, "pid": proc.pid, "stopped": True, "exit_code": proc.poll()}

    def list(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._procs.values())
        now = time.monotonic()
        out: List[Dict[str, Any]] = []
        for entry in items:
            proc: subprocess.Popen = entry["proc"]
            rc = proc.poll()
            out.append(
                {
                    "id": entry["id"],
                    "pid": proc.pid,
                    "running": rc is None,
                    "exit_code": rc,
                    "elapsed_s": round(now - entry["started_at"], 1),
                    "command": entry["command"],
                }
            )
        return out

    def stop_all(self) -> int:
        with self._lock:
            ids = list(self._procs.keys())
        stopped = 0
        for pid_key in ids:
            with self._lock:
                entry = self._procs.get(pid_key)
            if entry and entry["proc"].poll() is None:
                self.stop(pid_key)
                stopped += 1
        return stopped


_BG_MANAGER = BackgroundProcessManager()
atexit.register(_BG_MANAGER.stop_all)


def get_background_manager() -> BackgroundProcessManager:
    return _BG_MANAGER


def preview_edit_file(args: Dict[str, Any], base_dir: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Compute `(path_label, before_text, after_text)` for a proposed `edit_file` or `write_file` without writing."""
    raw_path = args.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        return None, None, None
    p = _resolve_path(raw_path, base_dir)
    try:
        disp = os.path.relpath(p, os.path.realpath(base_dir))
        if disp.startswith(".."):
            disp = str(p)
    except ValueError:
        disp = str(p)

    # write_file mode
    if "content" in args and "old_text" not in args and "edits" not in args:
        before = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else None
        return disp, before, str(args.get("content", ""))

    # edit_file mode
    if not p.is_file():
        return None, None, None
    raw_edits = args.get("edits")
    top_replace_all = bool(args.get("replace_all"))
    hunks: List[Tuple[str, str, bool]] = []
    if raw_edits is not None:
        if not isinstance(raw_edits, list) or not raw_edits:
            return None, None, None
        for item in raw_edits:
            if not isinstance(item, dict) or not str(item.get("old_text", "")):
                return None, None, None
            hunks.append((str(item.get("old_text", "")), str(item.get("new_text", "")), bool(item.get("replace_all", top_replace_all))))
    else:
        old_t = str(args.get("old_text", ""))
        if not old_t:
            return None, None, None
        hunks.append((old_t, str(args.get("new_text", "")), top_replace_all))

    raw_bytes = p.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    cur_raw = raw_bytes[3:].decode("utf-8", errors="replace") if has_bom else raw_bytes.decode("utf-8", errors="replace")
    has_crlf = "\r\n" in cur_raw
    caller_uses_crlf = any("\r\n" in o or "\r\n" in n for o, n, _ in hunks)
    cur = cur_raw.replace("\r\n", "\n") if (has_crlf and not caller_uses_crlf) else cur_raw

    planned: List[Tuple[int, int, str]] = []
    for old_t, new_t, rep_all in hunks:
        spans = _find_all_spans(cur, old_t)
        if not spans or (len(spans) > 1 and not rep_all):
            return None, None, None
        for s, e in spans:
            planned.append((s, e, new_t))
    ordered = sorted(planned, key=lambda x: (x[0], x[1]))
    for prev, nxt in zip(ordered, ordered[1:]):
        if prev[1] > nxt[0]:
            return None, None, None
    updated = cur
    for s, e, new_t in sorted(planned, key=lambda x: x[0], reverse=True):
        updated = updated[:s] + new_t + updated[e:]
    return disp, cur, updated


def register_builtin_tools(registry: ToolRegistry, *, include_extra: bool = False) -> ToolRegistry:
    """Register the 6 core local tools (plus optional extra tools when include_extra=True)."""

    def _read_file(args: Dict[str, Any], base_dir: str) -> str:
        p = _resolve_path(str(args.get("path", "")), base_dir)
        if not p.exists():
            return json.dumps({"error": f"File not found: {p}"})
        if p.is_dir():
            return json.dumps({"error": f"Path is a directory, use list_dir: {p}"})
        if not p.is_file():
            return json.dumps({"error": f"Not a regular file (device, pipe or socket): {p}"})
        try:
            start = int(args["start_line"]) if args.get("start_line") is not None else None
            end = int(args["end_line"]) if args.get("end_line") is not None else None
        except (TypeError, ValueError):
            return json.dumps({"error": "start_line and end_line must be integers"})
        size = p.stat().st_size
        with p.open("rb") as fh:
            head = fh.read(8192)
        if _looks_binary(head):
            kind = _binary_kind(head)
            if kind in ("PNG image", "JPEG image", "GIF image", "WebP image"):
                return json.dumps({"error": f"Binary file, not text: {p} ({size} bytes, {kind}). "
                                            "Use the view_image tool to visually inspect image files."})
            return json.dumps({"error": f"Binary file, not text: {p} ({size} bytes{', ' + kind if kind else ''}). "
                                        "Use the terminal (for example `file`, `xxd | head`, or a Python script) to inspect it."})
        if start is None and end is None:
            if size <= MAX_FULL_READ_BYTES:
                enc0 = "utf-16" if head.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
                text = p.read_text(encoding=enc0, errors="replace")
                if len(text) <= MAX_TOOL_OUTPUT_CHARS:
                    return text
            # Too long to return whole: show the first lines and say how to read the rest.
            start, end, partial = 1, None, True
        else:
            partial = False
        s_idx = max(0, (start or 1) - 1)
        e_idx = end if end is not None else None
        out_lines: List[str] = []
        used = 0
        n_lines = 0
        last_shown = s_idx
        enc = "utf-16" if head.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        scanned = 0
        with p.open("r", encoding=enc, errors="replace", newline=None) as fh:
            for i, ln in enumerate(fh):
                n_lines = i + 1
                scanned += len(ln)
                if i < s_idx or (e_idx is not None and i >= e_idx) or used > MAX_TOOL_OUTPUT_CHARS:
                    if (e_idx is not None and i >= e_idx and not partial) or (i >= s_idx and scanned > MAX_COUNT_SCAN_CHARS):
                        n_lines = None  # stopped early; total unknown
                        break
                    continue
                ln = ln.rstrip("\n")
                if len(ln) > 2000:
                    ln = ln[:2000] + f" [... line is {len(ln)} chars long, cut ...]"
                entry = f"{i + 1}: {ln}"
                if used + len(entry) + 1 > MAX_TOOL_OUTPUT_CHARS and out_lines:
                    used = MAX_TOOL_OUTPUT_CHARS + 1
                    continue
                out_lines.append(entry)
                used += len(entry) + 1
                last_shown = i + 1
        body = "\n".join(out_lines) if out_lines else "(no lines in that range)"
        want_end = e_idx if e_idx is not None else n_lines
        if want_end is not None and last_shown < want_end:
            total = f" of {n_lines}" if n_lines else ""
            body += (f"\n[showing lines {s_idx + 1}-{last_shown}{total} ({size} bytes in the file). "
                     f"Read more with start_line={last_shown + 1}, or use search_files to find what you need.]")
        return body

    def _write_file(args: Dict[str, Any], base_dir: str) -> str:
        p = _resolve_path(str(args.get("path", "")), base_dir)
        content = str(args.get("content", ""))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return json.dumps({"ok": True, "path": str(p), "bytes": len(content.encode("utf-8"))})

    def _edit_file(args: Dict[str, Any], base_dir: str) -> str:
        p = _resolve_path(str(args.get("path", "")), base_dir)
        if not p.exists():
            return json.dumps({"error": f"File not found: {p}"})
        if p.is_dir():
            return json.dumps({"error": f"Path is a directory, not a file: {p}"})

        raw_edits = args.get("edits")
        top_replace_all = bool(args.get("replace_all"))
        hunks: List[tuple[str, str, bool]] = []
        if raw_edits is not None:
            if not isinstance(raw_edits, list) or not raw_edits:
                return json.dumps({"error": "edits must be a non-empty list of {old_text, new_text} objects"})
            for idx, item in enumerate(raw_edits, 1):
                if not isinstance(item, dict):
                    return json.dumps({"error": f"edit #{idx} must be an object with old_text and new_text"})
                old_t = str(item.get("old_text", ""))
                new_t = str(item.get("new_text", ""))
                if not old_t:
                    return json.dumps({"error": f"edit #{idx}: old_text must not be empty"})
                hunks.append((old_t, new_t, bool(item.get("replace_all", top_replace_all))))
        else:
            old_t = str(args.get("old_text", ""))
            new_t = str(args.get("new_text", ""))
            if not old_t:
                return json.dumps({"error": "old_text must not be empty; use write_file to create or overwrite a file"})
            hunks.append((old_t, new_t, top_replace_all))

        raw_bytes = p.read_bytes()
        has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
        cur_raw = raw_bytes[3:].decode("utf-8", errors="replace") if has_bom else raw_bytes.decode("utf-8", errors="replace")
        has_crlf = "\r\n" in cur_raw
        caller_uses_crlf = any("\r\n" in o or "\r\n" in n for o, n, _ in hunks)
        normalize_crlf = has_crlf and not caller_uses_crlf
        cur = cur_raw.replace("\r\n", "\n") if normalize_crlf else cur_raw

        errors: List[str] = []
        planned: List[tuple[int, int, str, int]] = []  # (start, end, replacement, edit_idx)
        for idx, (old_t, new_t, rep_all) in enumerate(hunks, 1):
            spans = _find_all_spans(cur, old_t)
            prefix = f"edit #{idx}: " if raw_edits is not None else ""
            if not spans:
                errors.append(f"{prefix}old_text not found in {p}")
                continue
            if len(spans) > 1 and not rep_all:
                errors.append(
                    f"{prefix}old_text appears {len(spans)} times in {p}; include more surrounding text so it "
                    "matches once, or set replace_all to change every occurrence"
                )
                continue
            for s, e in spans:
                planned.append((s, e, new_t, idx))

        if not errors and len(planned) > 1:
            ordered = sorted(planned, key=lambda x: (x[0], x[1]))
            for prev, nxt in zip(ordered, ordered[1:]):
                if prev[1] > nxt[0]:
                    errors.append(
                        f"edit #{prev[3]} overlaps with edit #{nxt[3]}; combine neighboring changes into one edit"
                    )

        if errors:
            return json.dumps({"error": "; ".join(errors)})

        updated = cur
        for s, e, new_t, _ in sorted(planned, key=lambda x: x[0], reverse=True):
            updated = updated[:s] + new_t + updated[e:]

        if normalize_crlf:
            updated = updated.replace("\r\n", "\n").replace("\n", "\r\n")
        out_bytes = (b"\xef\xbb\xbf" if has_bom else b"") + updated.encode("utf-8")
        p.write_bytes(out_bytes)
        res_payload: Dict[str, Any] = {"ok": True, "path": str(p), "replacements": len(planned)}
        if raw_edits is not None:
            res_payload["edits_applied"] = len(hunks)
        return json.dumps(res_payload)

    def _list_dir(args: Dict[str, Any], base_dir: str) -> str:
        p = _resolve_path(str(args.get("path") or "."), base_dir)
        if not p.exists():
            return json.dumps({"error": f"Directory not found: {p}"})
        if not p.is_dir():
            return json.dumps({"error": f"Not a directory: {p}"})
        try:
            max_depth = max(1, min(3, int(args.get("max_depth") or 1)))
        except (TypeError, ValueError):
            max_depth = 1
        limit = 250
        entries: List[str] = []
        more = 0

        def walk(cur: Path, depth: int):
            nonlocal more
            try:
                items = sorted(cur.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
            except OSError as exc:
                entries.append(f"{cur.relative_to(p)}/ [cannot list: {exc.strerror or exc}]")
                return
            for it in items:
                if it.name.startswith(".") and depth > 1:
                    continue
                if len(entries) >= limit:
                    more += 1
                    continue
                rel = str(it.relative_to(p))
                if it.is_symlink():
                    try:
                        target = os.readlink(it)
                    except OSError:
                        target = "?"
                    kind = "/" if it.is_dir() else ("" if it.exists() else " (broken link)")
                    entries.append(f"{rel}{kind} -> {target}")
                    continue  # never walk into links: they can loop or leave the folder
                entries.append(rel + ("/" if it.is_dir() else ""))
                if it.is_dir() and depth < max_depth and it.name not in (".git", ".venv", "node_modules", "__pycache__"):
                    walk(it, depth + 1)

        walk(p, 1)
        if not entries:
            return "(empty directory)"
        if more:
            entries.append(f"[... {more} more entries not shown; list a subdirectory, or use search_files or the terminal (find) to narrow down]")
        return "\n".join(entries)

    def _search_files(args: Dict[str, Any], base_dir: str) -> str:
        pattern = str(args.get("pattern", ""))
        if not pattern:
            return json.dumps({"error": "pattern is required"})
        root = _resolve_path(str(args.get("path") or "."), base_dir)
        glob_pat = args.get("glob")
        if not root.exists():
            return json.dumps({"error": f"Path not found: {root}"})
        # Paths inside the workspace are shown relative to it: shorter, and ready to pass to read_file.
        real_base = os.path.realpath(base_dir)
        try:
            shown_root = os.path.relpath(root, real_base)
            if shown_root.startswith(".."):
                shown_root = str(root)
        except ValueError:
            shown_root = str(root)
        literal = False
        try:
            rx = re.compile(pattern)
        except re.error:
            literal = True  # not a valid regex: search for the text as written
            rx = re.compile(re.escape(pattern))
        note = "(pattern is not a valid regular expression; searched for it as plain text)\n" if literal else ""
        rg = shutil.which("rg")
        if rg:
            cmd = [rg, "-n", "--max-count", "50", "--color", "never", "--max-columns", "300"]
            if literal:
                cmd.append("-F")
            if glob_pat:
                cmd.extend(["-g", str(glob_pat)])
            cmd.extend(["-e", pattern, "--", shown_root])
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
                                      cwd=real_base, encoding="utf-8", errors="replace")
            except subprocess.TimeoutExpired:
                return json.dumps({"error": "search took longer than 60s; search a smaller folder or use a glob"})
            out = (proc.stdout or "").strip()
            if proc.returncode == 2 and not out:
                return json.dumps({"error": (proc.stderr or "search failed").strip()[:500]})
            return note + (truncate_lines(out, MAX_TOOL_OUTPUT_CHARS, "matches") if out else "(no matches)")
        hits: List[str] = []
        skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".tox", "dist", "build"}
        t_end = time.monotonic() + 60
        scanned = 0
        stopped = ""

        def files():
            if root.is_file():
                yield root
                return
            for dirpath, dirnames, filenames in os.walk(root):  # does not follow symlinked folders
                dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and not d.startswith("."))
                for fn in sorted(filenames):
                    yield Path(dirpath) / fn

        for f in files():
            if len(hits) >= 200:
                stopped = "[stopped at 200 matches; narrow the pattern, path or glob]"
                break
            if time.monotonic() > t_end:
                stopped = f"[stopped after 60s and {scanned} files; search a smaller folder or use a glob]"
                break
            if glob_pat and not (fnmatch.fnmatch(f.name, str(glob_pat)) or fnmatch.fnmatch(str(f), str(glob_pat))):
                continue
            try:
                if not f.is_file() or f.stat().st_size > 20 * 1024 * 1024:
                    continue
                with f.open("rb") as fh:
                    if _looks_binary(fh.read(4096)):
                        continue
                scanned += 1
                with f.open("r", encoding="utf-8", errors="replace") as fh:
                    per_file = 0
                    for ln_no, line in enumerate(fh, 1):
                        if rx.search(line):
                            try:
                                shown = os.path.relpath(f, real_base)
                                if shown.startswith(".."):
                                    shown = str(f)
                            except ValueError:
                                shown = str(f)
                            hits.append(f"{shown}:{ln_no}:{line.rstrip()[:300]}")
                            per_file += 1
                            if per_file >= 50 or len(hits) >= 200:
                                break
            except OSError:
                continue
        body = "\n".join(hits) if hits else "(no matches)"
        if stopped:
            body += "\n" + stopped
        return note + truncate_lines(body, MAX_TOOL_OUTPUT_CHARS, "matches")

    def _terminal(args: Dict[str, Any], base_dir: str) -> str:
        command = str(args.get("command", "")).strip()
        if not command:
            return json.dumps({"error": "command is required"})
        workdir = str(_resolve_path(str(args["workdir"]), base_dir)) if args.get("workdir") else base_dir
        if not Path(workdir).is_dir():
            return json.dumps({"error": f"workdir is not a directory: {workdir}"})
        try:
            timeout_s = max(1, min(600, int(args.get("timeout") or 120)))
        except (TypeError, ValueError):
            timeout_s = 120
        res = run_shell_command(command, workdir, timeout_s, on_output=registry._shell_output_cb)
        out_txt = truncate_lines(clean_terminal_text(res["stdout"]), 10000, "stdout")
        err_txt = truncate_lines(clean_terminal_text(res["stderr"]), 4000, "stderr")
        payload: Dict[str, Any] = {"exit_code": res["exit_code"], "stdout": out_txt, "stderr": err_txt}
        if res["timed_out"]:
            payload["error"] = (
                f"command did not finish within {timeout_s}s and was stopped (output so far is above). It may be "
                "waiting for input (there is none: stdin is closed) or running forever, like a server. Run long jobs "
                "in the background with output to a file (`cmd > out.log 2>&1 &`), or pass a larger timeout."
            )
        elif res["flooded"]:
            payload["error"] = "command printed far too much output and was stopped; redirect its output to a file and search it"
        elif len(res["stdout"]) > len(out_txt) or res["stdout_bytes"] > len(res["stdout"].encode("utf-8", "replace")):
            payload["note"] = (f"stdout was {res['stdout_bytes']} bytes; only its start and end are shown. Redirect it "
                               "to a file and use search_files or read_file with start_line/end_line to see the rest.")
        return json.dumps(payload, ensure_ascii=False)

    core = [
        ToolSpec(
            name="read_file",
            description="Read a UTF-8 text file from disk. Supports optional 1-based line range.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative file path."},
                    "start_line": {"type": "integer", "description": "Optional 1-based start line."},
                    "end_line": {"type": "integer", "description": "Optional 1-based end line (inclusive)."},
                },
                "required": ["path"],
            },
            handler=_read_file,
            read_only=True,
        ),
        ToolSpec(
            name="write_file",
            description="Create or overwrite a UTF-8 text file (creates parent directories automatically).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Destination file path."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
            handler=_write_file,
        ),
        ToolSpec(
            name="edit_file",
            description=(
                "Replace exact text in an existing file. Pass old_text/new_text for a single edit, "
                "or edits=[{old_text, new_text}] for an atomic multi-hunk edit (each old_text must match "
                "once unless replace_all is set)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "old_text": {"type": "string", "description": "Exact substring to find (single-edit mode)."},
                    "new_text": {"type": "string", "description": "Replacement text (single-edit mode)."},
                    "replace_all": {"type": "boolean", "description": "Replace every occurrence (default: the text must match once)."},
                    "edits": {
                        "type": "array",
                        "description": "Atomic list of non-overlapping {old_text, new_text} replacements.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_text": {"type": "string"},
                                "new_text": {"type": "string"},
                                "replace_all": {"type": "boolean"},
                            },
                            "required": ["old_text", "new_text"],
                        },
                    },
                },
                "required": ["path"],
            },
            handler=_edit_file,
        ),
        ToolSpec(
            name="list_dir",
            description="List files and directories under a path.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default: current directory)."},
                    "max_depth": {"type": "integer", "description": "Max recursion depth (1-3, default 1)."},
                },
                "required": [],
            },
            handler=_list_dir,
            read_only=True,
        ),
        ToolSpec(
            name="search_files",
            description="Search file contents with a regex pattern inside a directory.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression or literal string to match."},
                    "path": {"type": "string", "description": "Root directory or file to search (default '.')."},
                    "glob": {"type": "string", "description": "Optional filename glob filter (e.g. '*.py')."},
                },
                "required": ["pattern"],
            },
            handler=_search_files,
            read_only=True,
        ),
        ToolSpec(
            name="terminal",
            description=(
                f"Execute a local shell command ({'bash' if os.name == 'posix' else 'Windows cmd.exe'}) "
                "and return stdout, stderr, and exit_code. There is no stdin and no terminal: commands that ask "
                "for input get end-of-file. Long outputs are shortened to their start and end."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "workdir": {"type": "string", "description": "Optional working directory."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 120, max 600)."},
                },
                "required": ["command"],
            },
            handler=_terminal,
        ),
    ]
    for spec in core:
        registry.register(spec)

    if include_extra:
        def _web_search(args: Dict[str, Any], _base_dir: str) -> str:
            query = str(args.get("query") or "").strip()
            if not query:
                return json.dumps({"error": "query is required"})
            try:
                max_results = max(1, min(10, int(args.get("max_results") or 5)))
            except (TypeError, ValueError):
                max_results = 5
            # The search endpoint comes only from the user (`--search-url`, `search_url` in user config, or
            # COLLIDER_SEARCH_URL), never from the model's tool arguments.
            endpoint = str(os.environ.get("COLLIDER_SEARCH_URL") or "").strip()
            encoded_q = urllib.parse.quote_plus(query)
            if endpoint:
                sep = "&" if "?" in endpoint else "?"
                url = f"{endpoint}{sep}q={encoded_q}&format=json"
                req = urllib.request.Request(url, headers={"User-Agent": "FermionCollider/1.0", "Accept": "application/json, text/html"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    ctype = (r.headers.get("Content-Type") or "").lower()
                    body = r.read(256 * 1024).decode("utf-8", errors="replace")
                if "json" in ctype or body.lstrip().startswith("{"):
                    data = json.loads(body)
                    raw_res = data.get("results") if isinstance(data, dict) else []
                    items = [
                        {
                            "title": str(x.get("title") or "").strip(),
                            "url": str(x.get("url") or "").strip(),
                            "snippet": str(x.get("content") or x.get("snippet") or "").strip(),
                        }
                        for x in (raw_res or [])[:max_results]
                        if isinstance(x, dict) and x.get("url")
                    ]
                else:
                    items = parse_ddg_lite_html(body, max_results=max_results)
            else:
                url = f"https://lite.duckduckgo.com/lite/?q={encoded_q}"
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) FermionCollider/1.0",
                        "Accept": "text/html",
                    },
                )
                with urllib.request.urlopen(req, timeout=15) as r:
                    body = r.read(512 * 1024).decode("utf-8", errors="replace")
                items = parse_ddg_lite_html(body, max_results=max_results)

            if not items:
                return "(no search results)"
            lines: List[str] = []
            for idx, it in enumerate(items, 1):
                lines.append(f"{idx}. {it['title']}\n   {it['url']}")
                if it.get("snippet"):
                    lines.append(f"   {it['snippet'][:300]}")
            return "\n".join(lines)

        def _web_fetch(args: Dict[str, Any], _base_dir: str) -> str:
            url = str(args.get("url", "")).strip()
            if not (url.startswith("http://") or url.startswith("https://")):
                return json.dumps({"error": "url must start with http:// or https://"})
            max_chars = max(500, min(20000, int(args.get("max_chars") or 8000)))
            raw_mode = bool(args.get("raw", False))
            req = urllib.request.Request(url, headers={"User-Agent": "FermionCollider/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                ctype = (r.headers.get("Content-Type") or "").lower()
                # Read a generous cap for HTML since scripts/markup shrink sharply after stripping
                read_cap = max_chars * 8 if (not raw_mode and ("html" in ctype or not ctype)) else max_chars * 2
                txt = r.read(read_cap).decode("utf-8", errors="replace")
            head_l = txt.lstrip()[:256].lower()
            is_html = ("html" in ctype) or head_l.startswith(("<!doctype html", "<html"))
            if is_html and not raw_mode:
                txt = html_to_markdown(txt)
            return _truncate(txt, max_chars)

        def _delete_file(args: Dict[str, Any], base_dir: str) -> str:
            p = _resolve_path(str(args.get("path", "")), base_dir)
            if not p.exists():
                return json.dumps({"error": f"File not found: {p}"})
            if p.is_dir():
                return json.dumps({"error": f"Refusing to delete directory via delete_file: {p}"})
            p.unlink()
            return json.dumps({"ok": True, "deleted": str(p)})

        def _move_file(args: Dict[str, Any], base_dir: str) -> str:
            src = _resolve_path(str(args.get("src", "")), base_dir)
            dst = _resolve_path(str(args.get("dst", "")), base_dir)
            if not src.exists():
                return json.dumps({"error": f"Source not found: {src}"})
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            return json.dumps({"ok": True, "src": str(src), "dst": str(dst)})

        def _glob_files(args: Dict[str, Any], base_dir: str) -> str:
            pattern = str(args.get("pattern", "")).strip()
            if not pattern:
                return json.dumps({"error": "pattern is required"})
            root = _resolve_path(str(args.get("path") or "."), base_dir)
            if not root.exists():
                return json.dumps({"error": f"Path not found: {root}"})
            if not root.is_dir():
                return json.dumps({"error": f"Not a directory: {root}"})
            try:
                max_results = max(1, min(1000, int(args.get("max_results") or 200)))
            except (TypeError, ValueError):
                max_results = 200
            include_hidden = bool(args.get("include_hidden")) or pattern.startswith(".") or "/." in pattern
            skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", ".tox", "dist", "build"}
            has_sep = "/" in pattern or "\\" in pattern
            rx = _glob_to_regex(pattern) if has_sep else None
            real_base = os.path.realpath(base_dir)
            matches: List[str] = []
            extra_count = 0
            for dirpath, dirnames, filenames in os.walk(root):  # does not follow symlinked directories
                dirnames[:] = sorted(
                    d for d in dirnames
                    if d not in skip_dirs and (include_hidden or not d.startswith("."))
                )
                rel_dir = os.path.relpath(dirpath, root)
                for fn in sorted(filenames):
                    if not include_hidden and fn.startswith("."):
                        continue
                    rel_from_root = fn if rel_dir == "." else os.path.join(rel_dir, fn)
                    rel_posix = rel_from_root.replace(os.sep, "/")
                    matched = bool(rx.match(rel_posix)) if rx is not None else fnmatch.fnmatch(fn, pattern)
                    if not matched:
                        continue
                    if len(matches) >= max_results:
                        extra_count += 1
                        continue
                    full = Path(dirpath) / fn
                    try:
                        shown = os.path.relpath(full, real_base)
                        if shown.startswith(".."):
                            shown = str(full)
                    except ValueError:
                        shown = str(full)
                    matches.append(shown)
            if not matches:
                return "(no matching files)"
            if extra_count:
                matches.append(f"[... {extra_count} more matching files not shown; narrow the pattern or path]")
            return "\n".join(matches)

        def _start_process(args: Dict[str, Any], base_dir: str) -> str:
            command = str(args.get("command", "")).strip()
            if not command:
                return json.dumps({"error": "command is required"})
            workdir = str(_resolve_path(str(args["workdir"]), base_dir)) if args.get("workdir") else base_dir
            if not Path(workdir).is_dir():
                return json.dumps({"error": f"workdir is not a directory: {workdir}"})
            return json.dumps(_BG_MANAGER.start(command, workdir), ensure_ascii=False)

        def _read_process(args: Dict[str, Any], _base_dir: str) -> str:
            pid_key = str(args.get("id", "")).strip()
            if not pid_key:
                return json.dumps({"error": "id is required"})
            tail_lines = int(args.get("tail_lines") or 80)
            return json.dumps(_BG_MANAGER.read(pid_key, tail_lines=tail_lines), ensure_ascii=False)

        def _stop_process(args: Dict[str, Any], _base_dir: str) -> str:
            pid_key = str(args.get("id", "")).strip()
            if not pid_key:
                return json.dumps({"error": "id is required"})
            return json.dumps(_BG_MANAGER.stop(pid_key), ensure_ascii=False)

        def _update_tasks(args: Dict[str, Any], _base_dir: str) -> str:
            raw_tasks = args.get("tasks")
            if not isinstance(raw_tasks, list):
                return json.dumps({"error": "tasks must be a list of {title, status} objects"})
            valid_statuses = {"pending", "in_progress", "done", "skipped"}
            cleaned: List[Dict[str, str]] = []
            for item in raw_tasks[:20]:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "").strip()
                status = str(item.get("status") or "pending").strip().lower()
                if not title:
                    continue
                if status not in valid_statuses:
                    status = "pending"
                cleaned.append({"title": title[:120], "status": status})
            if registry._tasks_cb is not None:
                return registry._tasks_cb(cleaned)
            return json.dumps({"ok": True, "tasks": cleaned}, ensure_ascii=False)

        def _delegate(args: Dict[str, Any], _base_dir: str) -> str:
            task = str(args.get("task") or "").strip()
            if not task:
                return json.dumps({"error": "task is required"})
            try:
                max_steps = max(1, min(20, int(args.get("max_steps") or 12)))
            except (TypeError, ValueError):
                max_steps = 12
            if registry._delegate_cb is None:
                return json.dumps({"error": "delegate is only available inside an active AgentSession"})
            return registry._delegate_cb(task, max_steps)

        def _view_image(args: Dict[str, Any], base_dir: str) -> str:
            raw_path = str(args.get("path") or "").strip()
            if not raw_path:
                return json.dumps({"error": "path is required"})
            p = _resolve_path(raw_path, base_dir)
            if not p.exists():
                return json.dumps({"error": f"Image file not found: {p}"})
            if p.is_dir():
                return json.dumps({"error": f"Path is a directory, not an image file: {p}"})
            if not p.is_file():
                return json.dumps({"error": f"Not a regular file: {p}"})
            size = p.stat().st_size
            if size <= 0:
                return json.dumps({"error": f"Image file is empty: {p}"})
            if size > MAX_VIEW_IMAGE_BYTES:
                return json.dumps({
                    "error": f"Image file exceeds {MAX_VIEW_IMAGE_BYTES // (1024 * 1024)} MB limit: {p} ({size} bytes)"
                })
            mime, dims = _probe_image(p)
            if not mime:
                return json.dumps({
                    "error": f"Unsupported image format (expected PNG, JPEG, WebP, or GIF): {p}"
                })
            info: Dict[str, Any] = {
                "path": str(p),
                "mime": mime,
                "bytes": size,
            }
            if dims is not None:
                info["width"], info["height"] = dims
            return json.dumps({"ok": True, VIEW_IMAGE_SENTINEL: info}, ensure_ascii=False)

        for spec in (
            ToolSpec(
                name="view_image",
                description=(
                    "Visually inspect a local PNG, JPEG, WebP, or GIF image file (renders, sprite strips, "
                    "screenshots, diagrams). Loads the image directly into context for vision models."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Absolute or relative path to the image file."},
                    },
                    "required": ["path"],
                },
                handler=_view_image,
                read_only=True,
            ),
            ToolSpec(
                name="glob_files",
                description="Find files matching a glob pattern (e.g. '*.py' or 'src/**/*.ts') under a directory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Filename or path glob pattern (supports **)."},
                        "path": {"type": "string", "description": "Root directory to search (default '.')."},
                        "max_results": {"type": "integer", "description": "Maximum number of matches to return (default 200, max 1000)."},
                        "include_hidden": {"type": "boolean", "description": "Include dotfiles and hidden directories (default false)."},
                    },
                    "required": ["pattern"],
                },
                handler=_glob_files,
                read_only=True,
            ),
            ToolSpec(
                name="web_search",
                description="Search the web for documentation, answers, or URLs (zero API key; uses DuckDuckGo Lite or configured search_url).",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query string."},
                        "max_results": {"type": "integer", "description": "Max results to return (default 5, max 10)."},
                    },
                    "required": ["query"],
                },
                handler=_web_search,
                # network access: not read-only, so Plan Mode and `delegate` exclude it and edits/ask modes ask first
                read_only=False,
            ),
            ToolSpec(
                name="web_fetch",
                description="Fetch text content from an HTTP/HTTPS URL (automatically converts HTML pages to clean Markdown unless raw=true).",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "HTTP or HTTPS URL to fetch."},
                        "max_chars": {"type": "integer", "description": "Max characters to return (default 8000)."},
                        "raw": {"type": "boolean", "description": "Return raw HTML without stripping tags (default false)."},
                    },
                    "required": ["url"],
                },
                handler=_web_fetch,
            ),
            ToolSpec(
                name="delete_file",
                description="Delete a single file on disk.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "File path to delete."}},
                    "required": ["path"],
                },
                handler=_delete_file,
            ),
            ToolSpec(
                name="move_file",
                description="Move or rename a file or directory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "src": {"type": "string", "description": "Source path."},
                        "dst": {"type": "string", "description": "Destination path."},
                    },
                    "required": ["src", "dst"],
                },
                handler=_move_file,
            ),
            ToolSpec(
                name="start_process",
                description="Start a managed background shell process (e.g. dev server or watcher) that is cleaned up on exit.",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to run in the background."},
                        "workdir": {"type": "string", "description": "Optional working directory."},
                    },
                    "required": ["command"],
                },
                handler=_start_process,
            ),
            ToolSpec(
                name="read_process",
                description="Read recent stdout/stderr output and status of a managed background process.",
                parameters={
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "Background process ID returned by start_process (e.g. 'bg1')."},
                        "tail_lines": {"type": "integer", "description": "Recent lines to return (default 80, max 500)."},
                    },
                    "required": ["id"],
                },
                handler=_read_process,
                read_only=True,
            ),
            ToolSpec(
                name="stop_process",
                description="Stop a managed background process and its child process group.",
                parameters={
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "Background process ID to stop (e.g. 'bg1')."},
                    },
                    "required": ["id"],
                },
                handler=_stop_process,
            ),
            ToolSpec(
                name="update_tasks",
                description="Update the session's live task checklist to track multi-step progress.",
                parameters={
                    "type": "object",
                    "properties": {
                        "tasks": {
                            "type": "array",
                            "description": "Ordered list of tasks (replacing previous checklist).",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "title": {"type": "string"},
                                    "status": {"type": "string", "enum": ["pending", "in_progress", "done", "skipped"]},
                                },
                                "required": ["title", "status"],
                            },
                        }
                    },
                    "required": ["tasks"],
                },
                handler=_update_tasks,
                read_only=True,
            ),
            ToolSpec(
                name="delegate",
                description="Run an isolated read-only subagent with a fresh context window to research files or summarize logs and return a concise answer.",
                parameters={
                    "type": "object",
                    "properties": {
                        "task": {"type": "string", "description": "Self-contained read-only research or analysis prompt for the subagent."},
                        "max_steps": {"type": "integer", "description": "Max tool steps for the subagent (default 12, max 20)."},
                    },
                    "required": ["task"],
                },
                handler=_delegate,
                read_only=True,
            ),
        ):
            registry.register(spec)

    return registry
