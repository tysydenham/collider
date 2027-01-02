"""Interactive and one-shot local agent loop for Fermion Collider (Apache-2.0)."""
from __future__ import annotations

import base64
import concurrent.futures
import datetime
import difflib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .client import (
    ColliderClient,
    _is_loopback,
    ensure_local_server,
    probe_local_profiles,
    read_gpu_ram_snapshot,
    start_strata_profile,
    stop_local_server,
)
from .config import (
    CustomCommand,
    load_custom_commands,
    load_project_instructions,
    save_user_config_updates,
    user_config_path,
)
from .hooks import HookRunner
from .markdown import MarkdownStreamer
from .prompt import InteractivePrompt, SlashCommandSpec, install_readline_completer, supports_live_prompt
from .sessions import (
    _content_to_text,
    export_session_markdown,
    history_file,
    list_sessions,
    load_session,
    prune_sessions,
    save_session,
    search_sessions,
)
from .theme import THEME_CHOICES, Theme, get_theme, gradient_rule, gradient_text, shimmer_text
from .tools import ToolRegistry, _looks_binary, get_background_manager, preview_edit_file, run_shell_command
from .voice import VOICE_STYLE_INSTRUCTION, VoiceController

BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[1;36m"
GREEN = "\033[1;32m"
YELLOW = "\033[1;33m"
RED = "\033[1;31m"
RESET = "\033[0m"

EFFORT_CHOICES = ("none", "low", "medium", "high", "xhigh")
_EFFORT_ALIASES = {"off": "none", "n": "none", "l": "low", "m": "medium", "h": "high", "x": "xhigh", "max": "xhigh"}

APPROVAL_CHOICES = ("workspace", "edits", "ask")
MAX_UNDO_SNAPSHOT_BYTES = 16 * 1024 * 1024
MAX_UNDO_TURNS = 30
MAX_UNDO_TOTAL_BYTES = 32 * 1024 * 1024

# Thinking is shown dimmed under a "thinking…" header, each line behind this bar.
THINK_BAR = "┊"
THINK_END = "└"

# Loop breaker: the same tool call returning the same result this many times in one turn gets a note,
# and at LOOP_STOP_AT the turn stops using tools and answers.
LOOP_WARN_AT = 3
LOOP_STOP_AT = 5

# Seconds within which a second Ctrl-C at the prompt exits.
CTRL_C_EXIT_WINDOW_S = 2.0

SYSTEM_PROMPT_BASE = (
    "You are Neutrino-2, a model by Fermion Research. "
    "You run locally via Fermion Collider.\n"
    "You are helpful, accurate, and direct. You help users answer questions, read and edit code, "
    "analyze files, run local shell commands, and complete technical tasks using your tools.\n\n"
    "Response style:\n"
    "- For casual greetings (e.g., 'hi', 'hello'), reply warmly and briefly in one short sentence.\n"
    "- When asked who you are, who made you or what model you are based on, state that you are Neutrino-2 by Fermion Research.\n"
    "- Report exact observed file paths, command outputs, and verified results concisely.\n\n"
    "Tool use guidelines:\n"
    "- Use tools whenever the user asks to inspect files, modify code, search a directory, or run commands.\n"
    "- Do NOT call tools for simple conversational prompts.\n"
    "- Prefer read_file, edit_file, write_file, glob_files, and search_files over shell cat/sed/python file-editing one-liners so edits get clean diffs and /undo checkpoints.\n"
    "- Prefer read_file before edit_file, keep edits minimal and exact, and verify results with real tool output.\n"
    "- When view_image is available, use it to visually inspect rendered stills, sprite strips, screenshots, or other PNG/JPEG/WebP/GIF images directly."
)

# Chat mode (`collider chat`, `--no-tools`): no tools are sent, so the prompt must not promise any.
SYSTEM_PROMPT_CHAT = (
    "You are Neutrino-2, a model by Fermion Research. "
    "You run locally via Fermion Collider in chat mode.\n"
    "You are helpful, accurate, and direct.\n\n"
    "Response style:\n"
    "- For casual greetings (e.g., 'hi', 'hello'), reply warmly and briefly in one short sentence.\n"
    "- When asked who you are, who made you or what model you are based on, state that you are Neutrino-2 by Fermion Research.\n\n"
    "In this mode you have no tools: you cannot read files, list directories, or run commands. "
    "Never write tool calls or function-call JSON. If a request needs files or commands, answer from what "
    "the user has shared, or tell them to run `collider` (agent mode) so you can use tools."
)


def _status_context_window(st: Optional[dict]) -> Optional[int]:
    """Extract context window size from a server status payload (fermion, llama.cpp, Strata, etc.)."""
    if not isinstance(st, dict):
        return None
    try:
        return int(st.get("max_seq") or st.get("context_window") or st.get("max_context") or 0) or None
    except (TypeError, ValueError):
        return None


def _use_color(stream=None) -> bool:
    s = stream or sys.stdout
    return bool(getattr(s, "isatty", lambda: False)()) and not os.environ.get("NO_COLOR")


def _c(code: str, text: str, color: bool) -> str:
    return f"{code}{text}{RESET}" if color else text


def normalize_effort(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    v = str(value).strip().lower()
    v = _EFFORT_ALIASES.get(v, v)
    return v if v in EFFORT_CHOICES else None


def _is_neutrino_model(model: Optional[str]) -> bool:
    if not model or not str(model).strip():
        return True
    return "neutrino" in str(model).strip().lower()


def _system_prompt_for_model(tools_enabled: bool, model: Optional[str] = None) -> str:
    base = SYSTEM_PROMPT_BASE if tools_enabled else SYSTEM_PROMPT_CHAT
    if _is_neutrino_model(model):
        return base
    clean = str(model).strip()
    if tools_enabled:
        base = base.replace(
            "You are Neutrino-2, a model by Fermion Research. You run locally via Fermion Collider.",
            f"You are an AI coding assistant running locally as {clean} via Fermion Collider.",
            1,
        )
    else:
        base = base.replace(
            "You are Neutrino-2, a model by Fermion Research. You run locally via Fermion Collider in chat mode.",
            f"You are an AI assistant running locally as {clean} via Fermion Collider in chat mode.",
            1,
        )
    base = base.replace(
        "- When asked who you are, who made you or what model you are based on, state that you are Neutrino-2 by Fermion Research.",
        f"- When asked who you are or what model you are running as, state plainly that you are {clean} running via Fermion Collider.",
        1,
    )
    return base


def _available_ram_gib() -> Optional[float]:
    """Return available system RAM in GiB on Linux, or None when unavailable."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / (1024.0 * 1024.0), 2)
    except OSError:
        return None
    return None


def _gpu_vram_mib() -> Optional[Dict[str, int]]:
    """Best-effort NVIDIA VRAM telemetry via nvidia-smi (used/total MiB)."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if p.returncode == 0 and p.stdout.strip():
            first = p.stdout.strip().splitlines()[0]
            used_s, total_s = [s.strip() for s in first.split(",", 1)]
            return {"used_mib": int(used_s), "total_mib": int(total_s)}
    except Exception:
        return None
    return None


def _terminal_output_failed(tool_out: str) -> bool:
    if tool_out.startswith('{"error"'):
        return True
    if not tool_out.startswith("{"):
        return False
    try:
        obj = json.loads(tool_out)
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    if obj.get("timed_out"):
        return True
    ec = obj.get("exit_code")
    return isinstance(ec, int) and ec != 0


_HEAVY_RAM_CMD_RE = re.compile(
    r"\b(?:playwright|chromium|chrome|firefox|pytest|cargo\s+test|npm\s+test|jest|vitest)\b|--browser\b",
    re.IGNORECASE,
)


def build_system_prompt(
    cwd: Optional[str] = None,
    custom_prompt: Optional[str] = None,
    *,
    tools_enabled: bool = True,
    project_instructions: Optional[str] = None,
    model: Optional[str] = None,
) -> str:
    if custom_prompt is not None:
        base = custom_prompt
    else:
        base = _system_prompt_for_model(tools_enabled, model)
        if project_instructions and project_instructions.strip():
            base = f"{base}\n\n{project_instructions.strip()}"
    cur_dir = cwd or os.getcwd()
    # Dynamic working directory placed strictly at the end for maximum server prefix cache reuse
    return f"{base}\nCurrent working directory: {cur_dir}"


def _call_key(name: str, raw_args: Any) -> str:
    """A tool call with its arguments in canonical form, so the same call always gives the same key."""
    try:
        a = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        return name + "\x00" + json.dumps(a, sort_keys=True, ensure_ascii=False)
    except Exception:
        return name + "\x00" + str(raw_args)


def _summarize_tool_call(name: str, raw_args: Any) -> str:
    try:
        a = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else {})
    except Exception:
        a = {}
    if not isinstance(a, dict):
        a = {}
    if name == "terminal":
        cmd = str(a.get("command", ""))
        return f"terminal({cmd[:70]}{'...' if len(cmd) > 70 else ''})"
    if name in ("glob_files", "search_files") and "pattern" in a:
        p = a.get("path")
        suffix = f", {p}" if p and p != "." else ""
        return f"{name}({a['pattern']!r}{suffix})"
    if "path" in a:
        return f"{name}({a['path']})"
    if "pattern" in a:
        return f"{name}({a['pattern']!r})"
    return f"{name}({json.dumps(a, ensure_ascii=False)[:60]})"


# ---------------------------------------------------------------------------
# Tool calls written into the answer text
# ---------------------------------------------------------------------------
# A model sometimes writes a tool call as JSON in its answer instead of the tool-call channel (or the
# server cannot parse it). Collider holds back answers that start like a tool call, and if the whole
# answer is one, runs it as a tool call (agent mode) or explains that tools are off (chat mode) instead
# of printing raw JSON.

_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*")
_TOOLISH_KEYS = ("name", "function", "tool_calls", "tool", "tool_name", "type", "arguments", "args")


def _strip_fence(s: str) -> str:
    t = s.lstrip()
    if t.startswith("```"):
        t = _FENCE_RE.sub("", t, count=1)
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def _toolish_prefix_state(text: str) -> str:
    """'hold' while text could still be a tool-call JSON, 'release' once it clearly is not."""
    t = text.lstrip()
    if not t:
        return "hold"
    if t.startswith("`"):
        if len(t) < 3:
            return "hold" if t == "`" * len(t) else "release"
        if not t.startswith("```"):
            return "release"
        first_nl = t.find("\n")
        lang = (t[3:first_nl] if first_nl != -1 else t[3:]).strip().lower()
        if first_nl == -1:
            return "hold" if (lang == "" or "json".startswith(lang) or lang == "json") else "release"
        if lang not in ("", "json"):
            return "release"
        t = t[first_nl + 1:].lstrip()
        if not t:
            return "hold"
    if t[0] == "[":
        t = t[1:].lstrip()
        if not t:
            return "hold"
    if t[0] != "{":
        return "release"
    rest = t[1:].lstrip()
    if not rest:
        return "hold"
    if rest[0] != '"':
        return "release"
    key = rest[1:]
    end = key.find('"')
    if end == -1:
        return "hold" if any(k.startswith(key) for k in _TOOLISH_KEYS) else "release"
    return "hold" if key[:end] in _TOOLISH_KEYS else "release"


def _call_from_obj(obj: Any, known_names: Optional[set] = None) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):
        obj = {**obj["function"], **{k: v for k, v in obj.items() if k != "function"}}
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
    if not isinstance(name, str) or not re.match(r"^[A-Za-z_][\w.\-]{0,63}$", name):
        return None
    args: Any = None
    for k in ("arguments", "args", "parameters", "input"):
        if k in obj:
            args = obj[k]
            break
    if args is None:
        # Flat form {"name": "read_file", "path": "a"}: only for a tool this session really has.
        if not known_names or name not in known_names:
            return None
        args = {k: v for k, v in obj.items() if k not in ("name", "tool", "tool_name", "type", "id")}
    if isinstance(args, str):
        try:
            parsed = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict):
            return None
        args = parsed
    if not isinstance(args, dict):
        return None
    return {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}


def extract_text_tool_calls(content: str, known_names: Optional[set] = None) -> List[Dict[str, Any]]:
    """Parse an answer that is only a tool call (or a list of them) written as JSON. [] when it is not."""
    body = _strip_fence(content or "")
    if not body or body[0] not in "{[":
        return []
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return []
    if isinstance(obj, dict) and isinstance(obj.get("tool_calls"), list):
        items = obj["tool_calls"]
    elif isinstance(obj, list):
        items = obj
    else:
        items = [obj]
    calls = []
    for it in items:
        c = _call_from_obj(it, known_names)
        if c is None:
            return []
        calls.append(c)
    return calls


# ---------------------------------------------------------------------------
# Shell commands that write files
# ---------------------------------------------------------------------------
# The workspace guardrail asks before a tool changes files outside the directory Collider runs in. For the terminal
# tool this is a best-effort reading of the command (redirections and the usual file-changing commands); it is a
# guardrail against mistakes, not a sandbox.

_REDIRECTS = {">", ">>", ">|", "&>", "&>>", "1>", "2>", "1>>", "2>>"}
_ALL_ARGS_WRITE = {"rm", "rmdir", "touch", "mkdir", "chmod", "chown", "chgrp", "truncate", "tee", "shred", "unlink", "mv"}
_LAST_ARG_WRITE = {"cp", "ln", "install", "rsync", "scp"}
_SEPARATORS = {"|", "||", "&&", ";", "&", "(", ")", "\n", "|&"}
# Windows (the terminal tool runs cmd.exe): its file-changing commands, `/x` switches and backslash paths
_WIN_ALL_ARGS_WRITE = {"del", "erase", "rd", "rmdir", "md", "mkdir", "ren", "rename", "move", "attrib", "icacls"}
_WIN_LAST_ARG_WRITE = {"copy", "xcopy", "mklink"}


def _is_switch(tok: str) -> bool:
    return tok.startswith("-") or (os.name == "nt" and bool(re.match(r"^/[A-Za-z0-9?][A-Za-z0-9:+-]*$", tok)))


def _is_abs(p: str) -> bool:
    return p.startswith(("/", "~", "$")) or (os.name == "nt" and (p.startswith(("\\", "%")) or bool(re.match(r"^[A-Za-z]:", p))))


def _looks_like_path(tok: str) -> bool:
    return bool(tok) and not _is_switch(tok) and (
        "/" in tok or tok.startswith(("~", ".")) or tok in (".", "..")
        or (os.name == "nt" and ("\\" in tok or bool(re.match(r"^[A-Za-z]:", tok))))
    )


def shell_write_targets(command: str) -> List[str]:
    """Paths a shell command would write to, as written in the command (best effort)."""
    import shlex

    win = os.name == "nt"
    command = command.replace("\r\n", "\n").replace("\n", " ; ")
    try:
        # cmd.exe keeps backslashes (they are path separators there); quotes are stripped below
        lex = shlex.shlex(command, posix=not win, punctuation_chars=True)
        lex.whitespace_split = True
        toks = list(lex)
    except ValueError:
        return []
    if win:
        toks = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t for t in toks]
    targets: List[str] = []
    seg: List[str] = []
    state = {"cd": ""}  # where a `cd` earlier in the command moved to

    def add(paths) -> None:
        for p in paths:
            if state["cd"] and not _is_abs(p):
                p = os.path.join(state["cd"], p)
            targets.append(p)

    def flush(seg: List[str]) -> None:
        if not seg:
            return
        words = list(seg)
        while words and (words[0] in ("sudo", "env", "nohup", "time", "command", "exec", "xargs")
                         or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0])):
            words = words[1:]
        if not words:
            return
        cmd = os.path.basename(words[0])
        args = words[1:]
        if win:
            cmd = cmd.lower()
            if cmd.endswith(".exe"):
                cmd = cmd[:-4]
        if cmd in ("cd", "pushd", "chdir"):
            dest = next((a for a in args if not _is_switch(a)), "~")
            state["cd"] = dest if _is_abs(dest) else os.path.join(state["cd"], dest)
            return
        all_w = _ALL_ARGS_WRITE | (_WIN_ALL_ARGS_WRITE if win else set())
        last_w = _LAST_ARG_WRITE | (_WIN_LAST_ARG_WRITE if win else set())
        paths = [a for a in args if _looks_like_path(a) or (cmd in all_w | last_w | {"robocopy"} and not _is_switch(a))]
        if win and cmd == "robocopy":
            add(paths[1:2])
        elif win and cmd == "mklink":
            add(paths[:1])
        elif cmd in all_w:
            add(paths)
        elif cmd in last_w and paths:
            add(paths[-1:])
        elif cmd in ("sed", "perl") and any(a == "-i" or a.startswith(("-i", "--in-place")) for a in args):
            add([a for a in paths if _looks_like_path(a)])
        elif cmd == "dd":
            add([a[3:] for a in args if a.startswith("of=")])

    i = 0
    while i < len(toks):
        t = toks[i]
        if t in _REDIRECTS or (t.endswith(">") and t.rstrip(">").isdigit()):
            if i + 1 < len(toks):
                nxt = toks[i + 1]
                if not nxt.startswith("&"):
                    add([nxt])
                i += 2
                continue
        if t in _SEPARATORS or set(t) <= set("|&;()<>"):
            flush(seg)
            seg = []
        else:
            seg.append(t)
        i += 1
    flush(seg)
    return [t for t in targets if t and t != "-"]


_MUTATING_GIT_SUBCMDS = {
    "reset", "clean", "push", "rebase", "merge", "cherry-pick", "revert",
    "commit", "am", "apply", "rm", "mv", "bisect",
}
_RISKY_BINARIES = {
    "sudo": "elevated command",
    "su": "elevated command",
    "doas": "elevated command",
    "eval": "dynamic shell evaluation",
    "kill": "process termination",
    "killall": "process termination",
    "pkill": "process termination",
    "systemctl": "system service modification",
    "curl": "network command",
    "wget": "network command",
}
_INLINE_SCRIPT_FLAGS = {
    "bash": ("-c",),
    "sh": ("-c",),
    "zsh": ("-c",),
    "dash": ("-c",),
    "python": ("-c",),
    "python3": ("-c",),
    "perl": ("-e", "-E"),
    "ruby": ("-e",),
    "node": ("-e", "--eval"),
}
_PKG_MUTATE_SUBCMDS = {
    "pip": {"install", "uninstall"},
    "pip3": {"install", "uninstall"},
    "uv": {"pip", "add", "remove", "sync", "tool"},
    "npm": {"install", "i", "uninstall", "ci", "publish", "update"},
    "yarn": {"add", "remove", "install", "upgrade"},
    "pnpm": {"add", "remove", "install", "update"},
    "cargo": {"install", "uninstall", "add", "remove"},
    "apt": {"install", "remove", "purge", "upgrade", "dist-upgrade"},
    "apt-get": {"install", "remove", "purge", "upgrade", "dist-upgrade"},
}


def shell_command_risk(command: str) -> Optional[str]:
    """Return a short risk reason if a shell command looks mutating, destructive, or opaque, else None."""
    import shlex

    if shell_write_targets(command):
        return "modifies or deletes files"
    if "$(" in command or "`" in command:
        return "uses command substitution"
    win = os.name == "nt"
    norm = command.replace("\r\n", "\n").replace("\n", " ; ")
    try:
        lex = shlex.shlex(norm, posix=not win, punctuation_chars=True)
        lex.whitespace_split = True
        toks = list(lex)
    except ValueError:
        return "unparseable shell syntax"

    seg: List[str] = []

    def check_seg(words: List[str]) -> Optional[str]:
        if not words:
            return None
        w = list(words)
        while w and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", w[0]):
            w = w[1:]
        if not w:
            return None
        cmd = os.path.basename(w[0]).lower()
        if cmd.endswith(".exe"):
            cmd = cmd[:-4]
        args = w[1:]
        if cmd in _RISKY_BINARIES:
            return _RISKY_BINARIES[cmd]
        if cmd in _INLINE_SCRIPT_FLAGS:
            flags = _INLINE_SCRIPT_FLAGS[cmd]
            for a in args:
                for f in flags:
                    if a == f or (not f.startswith("--") and a.startswith("-") and not a.startswith("--") and f[1:] in a[1:]):
                        return f"inline {cmd} execution"
        if cmd == "git" and args:
            sub = next((a for a in args if not a.startswith("-")), "")
            if sub in _MUTATING_GIT_SUBCMDS:
                return f"mutating git command (`git {sub}`)"
            if sub == "checkout" and ("--" in args or "-f" in args or "--force" in args):
                return "mutating git checkout"
            if sub == "branch" and any(a in ("-D", "-d", "-m", "-M", "--delete") for a in args):
                return "mutating git branch"
            if sub == "stash" and any(a in ("drop", "clear", "pop", "apply") for a in args):
                return "mutating git stash"
        if cmd in _PKG_MUTATE_SUBCMDS and args:
            sub = next((a for a in args if not a.startswith("-")), "")
            if sub in _PKG_MUTATE_SUBCMDS[cmd]:
                return f"package manager command (`{cmd} {sub}`)"
        return None

    for t in toks:
        if t in _SEPARATORS or set(t) <= set("|&;()<>"):
            reason = check_seg(seg)
            if reason:
                return reason
            seg = []
        else:
            seg.append(t)
    return check_seg(seg)


def format_unified_diff(
    path_label: str,
    before: Optional[str],
    after: Optional[str],
    *,
    color: bool = False,
    max_lines: int = 80,
    theme: Optional[Theme] = None,
) -> str:
    """Format a concise (optionally ANSI-colored) unified diff between before and after text."""
    if before == after:
        return ""
    before_lines = [] if before is None else before.splitlines(keepends=True)
    after_lines = [] if after is None else after.splitlines(keepends=True)
    from_name = "/dev/null" if before is None else f"a/{path_label}"
    to_name = "/dev/null" if after is None else f"b/{path_label}"
    raw_lines = [ln.rstrip("\r\n") for ln in difflib.unified_diff(before_lines, after_lines, fromfile=from_name, tofile=to_name, n=2)]
    if not raw_lines:
        return ""
    added = sum(1 for ln in raw_lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in raw_lines if ln.startswith("-") and not ln.startswith("---"))
    omitted = 0
    if len(raw_lines) > max_lines:
        omitted = len(raw_lines) - max_lines
        raw_lines = raw_lines[:max_lines]

    th = theme
    hunk_c = th.diff_hunk if th else CYAN
    add_c = th.diff_add if th else GREEN
    del_c = th.diff_del if th else RED
    dim_c = th.muted if th else DIM

    out: List[str] = []
    for ln in raw_lines:
        if ln.startswith(("---", "+++")):
            out.append("    " + _c(BOLD, ln, color))
        elif ln.startswith("@@"):
            out.append("    " + _c(hunk_c, ln, color))
        elif ln.startswith("+"):
            out.append("    " + _c(add_c, ln, color))
        elif ln.startswith("-"):
            out.append("    " + _c(del_c, ln, color))
        else:
            out.append("    " + _c(dim_c, ln, color))
    if omitted:
        out.append("    " + _c(dim_c, f"[... {omitted} more diff lines omitted (+{added} / -{removed} total)]", color))
    return "\n".join(out) + "\n"


def _is_scratch_path(path: str, workspace: Optional[str] = None) -> bool:
    """Writes here never need asking: /dev/null and friends, and the system temp directory (unless the workspace
    itself is in the temp directory, where other folders there may be other projects)."""
    import tempfile

    if path.startswith("/dev/"):
        return True

    def under(p: str, root: str) -> bool:
        return p == root or p.startswith(root.rstrip(os.sep) + os.sep)

    ws = os.path.realpath(workspace) if workspace else None
    for tmp in {"/tmp", "/var/tmp", "/private/tmp", os.path.realpath(tempfile.gettempdir())}:
        t = os.path.realpath(tmp)
        if under(path, t) and not (ws and under(ws, t)):
            return True
    return False


_MENTION_RE = re.compile(
    r"(?:^|(?<=\s))@(?P<path>[^\s@,;\"'()<>#]+?)"
    r"(?:(?::(?P<start>\d+)(?:-(?P<end>\d+)|\+(?P<count>\d+))?)|(?:#L(?P<hstart>\d+)(?:-L?(?P<hend>\d+))?))?"
    r"(?=$|[\s,;)\]])"
)
_MENTION_SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", ".tox"})
MAX_MENTION_FILE_CHARS = 16000
MAX_MENTION_TOTAL_CHARS = 48000
MAX_MENTION_DIR_ENTRIES = 120
MAX_IMAGE_BYTES = 10 * 1024 * 1024
IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _image_block_from_bytes(data: bytes, mime: str) -> Dict[str, Any]:
    b64 = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _tool_image_message_content(tool_out: str) -> Optional[Tuple[List[Dict[str, Any]], str]]:
    """Convert a `view_image` sentinel JSON result into multi-part tool content + terminal note."""
    if '"__collider_image__"' not in tool_out:
        return None
    try:
        parsed = json.loads(tool_out)
    except Exception:
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("__collider_image__"), dict):
        return None
    info = parsed["__collider_image__"]
    img_path = Path(str(info.get("path") or ""))
    mime = str(info.get("mime") or "")
    if not mime or not img_path.is_file():
        return None
    try:
        data = img_path.read_bytes()
    except OSError:
        return None
    if not data or len(data) > MAX_IMAGE_BYTES:
        return None
    w = info.get("width")
    h = info.get("height")
    dims_str = f"{w}x{h}, " if (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0) else ""
    kb = len(data) / 1024.0
    text_desc = f"Image loaded: {img_path} ({dims_str}{kb:.1f} KB, {mime})"
    parts = [
        {"type": "text", "text": text_desc},
        _image_block_from_bytes(data, mime),
    ]
    return parts, f"image {dims_str}{kb:.1f} KB"


def expand_mentions(text: str, cwd: str) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    """Expand valid `@path` / `@path:start-end` text mentions and `@image.png` vision attachments.

    Emails (`user@example.com`), Python decorators (`@property`), and non-existent paths are left untouched.
    Returns `(expanded_text, attached_labels, image_blocks)`.
    """
    if "@" not in text:
        return text, [], []
    root = Path(cwd).expanduser().resolve()
    blocks: List[str] = []
    attached: List[str] = []
    images: List[Dict[str, Any]] = []
    seen: set[Tuple[str, Optional[int], Optional[int]]] = set()
    total_chars = 0

    for m in _MENTION_RE.finditer(text):
        raw_path = m.group("path")
        start_s = m.group("start") or m.group("hstart")
        end_s = m.group("end") or m.group("hend")
        count_s = m.group("count")
        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            p = root / p
        try:
            resolved = p.resolve()
        except OSError:
            continue

        try:
            disp = os.path.relpath(resolved, root)
            if disp.startswith(".."):
                disp = str(resolved)
        except ValueError:
            disp = str(resolved)

        if resolved.is_dir():
            key_d = (str(resolved), -1, -1)
            if key_d in seen:
                continue
            seen.add(key_d)
            entries: List[str] = []
            try:
                for child in sorted(resolved.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                    if child.name in _MENTION_SKIP_DIRS:
                        continue
                    entries.append(child.name + ("/" if child.is_dir() else ""))
                    if len(entries) >= MAX_MENTION_DIR_ENTRIES:
                        break
            except OSError:
                continue
            body_d = "\n".join(entries) if entries else "(empty directory)"
            budget_d = min(MAX_MENTION_FILE_CHARS, MAX_MENTION_TOTAL_CHARS - total_chars)
            if budget_d <= 0:
                break
            if len(body_d) > budget_d:
                body_d = body_d[:budget_d] + f"\n[... truncated to {budget_d} chars ...]"
            total_chars += len(body_d)
            blocks.append(f'<dir path="{disp}/">\n{body_d}\n</dir>')
            attached.append(f"{disp}/ ({len(entries)} entries)")
            continue

        if not resolved.is_file():
            continue
        start_ln = int(start_s) if start_s else None
        if start_ln is not None and count_s:
            end_ln: Optional[int] = start_ln + max(1, int(count_s)) - 1
        elif end_s:
            end_ln = int(end_s)
        elif start_ln is not None:
            end_ln = start_ln
        else:
            end_ln = None
        if start_ln is not None and end_ln is not None and end_ln < start_ln:
            start_ln, end_ln = end_ln, start_ln
        key = (str(resolved), start_ln, end_ln)
        if key in seen:
            continue
        seen.add(key)

        ext = resolved.suffix.lower()
        if ext in IMAGE_MIME_TYPES and start_ln is None:
            try:
                sz = resolved.stat().st_size
                if 0 < sz <= MAX_IMAGE_BYTES:
                    data = resolved.read_bytes()
                    images.append(_image_block_from_bytes(data, IMAGE_MIME_TYPES[ext]))
                    attached.append(f"{disp} (image, {sz / 1024.0:.1f} KB)")
            except OSError:
                pass
            continue

        try:
            with resolved.open("rb") as fh:
                head = fh.read(4096)
        except OSError:
            continue
        if _looks_binary(head):
            continue

        try:
            raw_txt = resolved.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        lines = raw_txt.splitlines()
        if start_ln is not None:
            s_idx = max(0, start_ln - 1)
            e_idx = min(len(lines), end_ln if end_ln is not None else start_ln)
            selected = [f"{i + 1}: {lines[i]}" for i in range(s_idx, e_idx)]
            body = "\n".join(selected)
            range_attr = f' lines="{start_ln}-{end_ln}"'
            label_range = f":{start_ln}-{end_ln}" if end_ln != start_ln else f":{start_ln}"
            n_lines = len(selected)
        else:
            body = raw_txt
            range_attr = ""
            label_range = ""
            n_lines = len(lines)

        budget = min(MAX_MENTION_FILE_CHARS, MAX_MENTION_TOTAL_CHARS - total_chars)
        if budget <= 0:
            break
        if len(body) > budget:
            body = body[:budget] + f"\n[... truncated to {budget} chars ...]"
        total_chars += len(body)
        blocks.append(f'<file path="{disp}"{range_attr}>\n{body}\n</file>')
        attached.append(f"{disp}{label_range} ({n_lines} lines)")

    expanded = text + "\n\n" + "\n\n".join(blocks) if blocks else text
    return expanded, attached, images


def expand_file_mentions(text: str, cwd: str) -> Tuple[str, List[str]]:
    """Backward-compatible wrapper returning `(expanded_text, attached_labels)` for text mentions."""
    expanded, attached, _images = expand_mentions(text, cwd)
    return expanded, attached


def extract_last_code_block(text: str) -> Optional[str]:
    """Extract the inner contents of the last fenced Markdown code block, or None if absent."""
    matches = list(re.finditer(r"```[A-Za-z0-9_.+-]*\n(.*?)```", text or "", re.DOTALL))
    if not matches:
        return None
    return matches[-1].group(1).rstrip("\n")


def copy_to_clipboard(text: str) -> Tuple[bool, str]:
    """Copy `text` to the system clipboard using available native CLI tools."""
    candidates: List[List[str]] = []
    if shutil.which("wl-copy"):
        candidates.append(["wl-copy"])
    if shutil.which("xclip"):
        candidates.append(["xclip", "-selection", "clipboard"])
    if shutil.which("xsel"):
        candidates.append(["xsel", "--clipboard", "--input"])
    if shutil.which("pbcopy"):
        candidates.append(["pbcopy"])
    if os.name == "nt" and shutil.which("clip"):
        candidates.append(["clip"])
    if not candidates:
        return False, "No clipboard utility found (install wl-copy, xclip, xsel, or pbcopy)."
    last_err = ""
    for cmd in candidates:
        try:
            proc = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=5.0,
            )
            if proc.returncode == 0:
                return True, cmd[0]
            last_err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            last_err = str(exc)
    return False, last_err or "Clipboard command failed."


def read_clipboard_image() -> Tuple[Optional[Tuple[bytes, str]], str]:
    """Read an image from the system clipboard (Wayland `wl-paste`, X11 `xclip`, or macOS `pngpaste`)."""
    attempts: List[Tuple[List[str], str]] = []
    if shutil.which("wl-paste"):
        attempts.append((["wl-paste", "--no-newline", "--type", "image/png"], "image/png"))
        attempts.append((["wl-paste", "--no-newline", "--type", "image/jpeg"], "image/jpeg"))
    if shutil.which("xclip"):
        attempts.append((["xclip", "-selection", "clipboard", "-t", "image/png", "-o"], "image/png"))
        attempts.append((["xclip", "-selection", "clipboard", "-t", "image/jpeg", "-o"], "image/jpeg"))
    if shutil.which("pngpaste"):
        attempts.append((["pngpaste", "-"], "image/png"))
    if not attempts:
        return None, "No image clipboard utility found (install wl-paste, xclip, or pngpaste)."
    for cmd, mime in attempts:
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5.0,
            )
            if proc.returncode == 0 and proc.stdout:
                if len(proc.stdout) > MAX_IMAGE_BYTES:
                    return None, f"Clipboard image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit."
                return (proc.stdout, mime), cmd[0]
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None, "No image found in the clipboard."


class _Spinner:
    """Lightweight TTY spinner with live elapsed seconds and rainbow shimmer sweep during waits."""

    _FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

    def __init__(self, stream, *, enabled: bool = True, label: str = "waiting…", theme: Optional[Theme] = None):
        self._stream = stream
        self._enabled = bool(enabled)
        self._label = label
        self._theme = theme or get_theme("default")
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._drawn = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not self._enabled:
            return
        self._stop.clear()
        self._drawn = False
        t0 = time.perf_counter()

        def _loop() -> None:
            idx = 0
            if self._stop.wait(0.15):
                return
            th = self._theme
            while not self._stop.is_set():
                elapsed = time.perf_counter() - t0
                frame = self._FRAMES[idx % len(self._FRAMES)]
                txt = f"{self._label} {elapsed:.1f}s"
                if th.shimmer_stops and not th.mono:
                    styled = (
                        th.style(th.accent, frame, True)
                        + " "
                        + shimmer_text(txt, idx, th.shimmer_stops, base_rgb=th.shimmer_base, color=True)
                    )
                else:
                    styled = f"{DIM}{frame} {txt}{RESET}"
                idx += 1
                with self._lock:
                    if self._stop.is_set():
                        break
                    try:
                        self._stream.write(f"\r\033[2K  {styled}")
                        self._stream.flush()
                        self._drawn = True
                    except Exception:
                        break
                self._stop.wait(0.08)

        self._thread = threading.Thread(target=_loop, name="collider-spinner", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._enabled:
            return
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=0.25)
        with self._lock:
            if self._drawn:
                try:
                    self._stream.write("\r\033[2K")
                    self._stream.flush()
                except Exception:
                    pass
                self._drawn = False


class _ToolShimmer:
    """Animates a smooth rainbow/theme shimmer across `  ⚙ <summary>` while a tool runs."""

    def __init__(self, stream, summary: str, *, enabled: bool = True, theme: Optional[Theme] = None):
        self._stream = stream
        self._summary = summary
        self._theme = theme or get_theme("default")
        self._enabled = bool(enabled and self._theme.shimmer_stops and not self._theme.mono)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._drawn = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not self._enabled:
            return
        self._stop.clear()
        self._drawn = False
        th = self._theme

        def _loop() -> None:
            idx = 0
            if self._stop.wait(0.18):
                return
            while not self._stop.is_set():
                shimmed = shimmer_text(self._summary, idx, th.shimmer_stops, base_rgb=th.shimmer_base, color=True)
                gear = th.style(th.accent, "⚙", True)
                idx += 1
                with self._lock:
                    if self._stop.is_set():
                        break
                    try:
                        self._stream.write(f"\r\033[2K  {gear} {shimmed}")
                        self._stream.flush()
                        self._drawn = True
                    except Exception:
                        break
                self._stop.wait(0.08)

        self._thread = threading.Thread(target=_loop, name="collider-tool-shimmer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._enabled:
            return
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=0.25)
        with self._lock:
            if self._drawn:
                try:
                    self._stream.write(f"\r\033[2K{_c(DIM, f'  ⚙ {self._summary}', True)}")
                    self._stream.flush()
                except Exception:
                    pass
                self._drawn = False


class _ShellTailPreview:
    """Compact live rolling tail shown dimmed beneath `⚙ terminal(...)` and collapsed on exit."""

    def __init__(self, stream, header_line: str, *, enabled: bool = True, max_lines: int = 4):
        self._stream = stream
        self._header_line = header_line
        self._enabled = bool(enabled)
        self._lines: "deque[str]" = deque(maxlen=max(1, int(max_lines)))
        self._lock = threading.Lock()
        self._drawn = 0
        self._last_draw = 0.0

    def _width(self) -> int:
        try:
            return max(40, os.get_terminal_size(self._stream.fileno()).columns)
        except Exception:
            try:
                return max(40, shutil.get_terminal_size((80, 24)).columns)
            except Exception:
                return 80

    def push(self, line: str) -> None:
        if not self._enabled or not line:
            return
        with self._lock:
            self._lines.append(line)
            now = time.monotonic()
            if self._drawn and (now - self._last_draw) < 0.05:
                return
            self._last_draw = now
            self._render_locked()

    def _render_locked(self) -> None:
        w = self._width()
        if self._drawn == 0:
            self._stream.write("\n")
        else:
            if self._drawn > 1:
                self._stream.write(f"\033[{self._drawn - 1}A")
            self._stream.write("\r\033[J")
        rendered: List[str] = []
        cap = max(20, w - 8)
        for ln in self._lines:
            clipped = ln if len(ln) <= cap else ln[: cap - 3] + "..."
            rendered.append(f"{DIM}    │ {clipped}{RESET}")
        self._stream.write("\n".join(rendered))
        self._stream.flush()
        self._drawn = len(rendered)

    def clear(self) -> None:
        if not self._enabled:
            return
        with self._lock:
            if self._drawn == 0:
                return
            if self._drawn > 1:
                self._stream.write(f"\033[{self._drawn - 1}A")
            self._stream.write("\r\033[J")
            # Return cursor to the `  ⚙ terminal(...)` line so timing stats append cleanly
            self._stream.write("\033[1A\r\033[2K" + self._header_line)
            self._stream.flush()
            self._drawn = 0


def git_workspace_summary(cwd: str) -> Optional[Dict[str, Any]]:
    """Fast read-only git branch & dirty-count summary for `cwd`, or None outside a git repo."""
    if not shutil.which("git"):
        return None
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain=v1", "-b"],
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=1.5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    lines = proc.stdout.splitlines()
    if not lines:
        return None
    head = lines[0]
    branch = "HEAD"
    if head.startswith("## "):
        raw_b = head[3:].strip()
        if raw_b.startswith("No commits yet on "):
            branch = raw_b[len("No commits yet on ") :].strip()
        else:
            branch = raw_b.split("...", 1)[0].split(" ", 1)[0].strip() or "HEAD"
    staged = 0
    unstaged = 0
    untracked = 0
    for ln in lines[1:]:
        if len(ln) < 2:
            continue
        if ln.startswith("??"):
            untracked += 1
        else:
            if ln[0] != " ":
                staged += 1
            if ln[1] != " ":
                unstaged += 1
    return {
        "branch": branch,
        "staged": staged,
        "unstaged": unstaged,
        "untracked": untracked,
        "dirty": staged + unstaged + untracked,
    }


_SUBCOMMAND_CLIS = frozenset({
    "git", "npm", "npx", "yarn", "pnpm", "pip", "pip3", "uv", "cargo", "go",
    "docker", "kubectl", "gh", "make", "pytest", "python", "python3", "node",
})
_UNSAFE_CHAIN_RE = re.compile(r"(?:&&|\|\||;|\||\$\(|`|\n)")


def approval_prefix_key(fn_name: str, raw_args: Any) -> Optional[Tuple[str, str]]:
    """Return `(allowlist_key, human_label)` for per-prefix session approvals, or None if not safely prefixable.

    Chained shell commands (`&&`, `||`, `;`, `|`) and command substitutions (`$(...)`, backticks)
    return None so pressing `p` can never accidentally auto-approve a compound command.
    """
    try:
        a = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else {})
    except Exception:
        a = {}
    if not isinstance(a, dict):
        a = {}
    if fn_name in ("terminal", "start_process"):
        cmd = str(a.get("command") or "").strip()
        if not cmd or _UNSAFE_CHAIN_RE.search(cmd):
            return None
        try:
            toks = shlex.split(cmd)
        except ValueError:
            toks = cmd.split()
        if not toks:
            return None
        prog = os.path.basename(toks[0])
        if prog in _SUBCOMMAND_CLIS and len(toks) >= 2 and not toks[1].startswith("-"):
            label = f"{prog} {toks[1]}"
        else:
            label = prog
        return f"{fn_name}:{label}", label
    if fn_name in ("write_file", "edit_file", "delete_file", "move_file"):
        return f"tool:{fn_name}", fn_name
    return None


def detect_test_command(cwd: str, configured: Optional[str] = None) -> Optional[str]:
    """Resolve the project's test command from config or workspace conventions."""
    if configured and configured.strip():
        return configured.strip()
    root = Path(cwd)
    pkg = root / "package.json"
    if pkg.is_file():
        try:
            data = json.loads(pkg.read_text(encoding="utf-8", errors="replace"))
            tcmd = str(((data or {}).get("scripts") or {}).get("test") or "").strip()
            if tcmd and "no test specified" not in tcmd.lower():
                return "npm test"
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    if (root / "pytest.ini").is_file() or (root / "conftest.py").is_file():
        return "pytest"
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            txt = pyproject.read_text(encoding="utf-8", errors="replace")
            if "[tool.pytest" in txt:
                return "pytest"
        except OSError:
            pass
    tests_dir = root / "tests"
    if tests_dir.is_dir() and any(tests_dir.glob("test_*.py")):
        return "python3 -m unittest discover -s tests"
    if (root / "Cargo.toml").is_file():
        return "cargo test"
    if (root / "go.mod").is_file():
        return "go test ./..."
    makefile = root / "Makefile"
    if makefile.is_file():
        try:
            if re.search(r"^test\s*:", makefile.read_text(encoding="utf-8", errors="replace"), re.M):
                return "make test"
        except OSError:
            pass
    return None


def gather_git_diff(cwd: str, ref: Optional[str] = None, max_chars: int = 32000) -> Tuple[Optional[str], str]:
    """Collect a bounded git diff for `/review [--staged|ref]`. Returns `(diff_text, label)` or `(None, reason)`."""
    if not shutil.which("git"):
        return None, "git is not installed."
    target = (ref or "").strip()
    if target in ("--staged", "--cached", "staged"):
        cmd = ["git", "diff", "--cached"]
        label = "git diff --cached (staged)"
    elif target:
        cmd = ["git", "diff", target]
        label = f"git diff {target}"
    else:
        cmd = ["git", "diff", "HEAD"]
        label = "git diff HEAD"
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"could not run git diff ({exc})."
    if proc.returncode != 0:
        if not target:
            # Repo with no commits yet: fall back to staged + unstaged diff
            try:
                p1 = subprocess.run(["git", "diff", "--cached"], cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15.0)
                p2 = subprocess.run(["git", "diff"], cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15.0)
                combined = ((p1.stdout or "") + "\n" + (p2.stdout or "")).strip()
                if combined:
                    if len(combined) > max_chars:
                        combined = combined[:max_chars] + f"\n[... diff truncated at {max_chars} chars ...]"
                    return combined, "git diff (unborn HEAD)"
            except (OSError, subprocess.TimeoutExpired):
                pass
        return None, (proc.stderr or "not a git repository or invalid ref").strip()
    diff = (proc.stdout or "").strip()
    if not diff:
        return None, f"No changes to review ({label} is empty)." + ("" if target else " Try `/review HEAD~1`.")
    if len(diff) > max_chars:
        diff = diff[:max_chars] + f"\n[... diff truncated at {max_chars} chars ...]"
    return diff, label


def read_multiline_input(first: str, next_line_fn) -> str:
    """Handle explicit multiline input via triple quotes (`\"\"\"`) or trailing backslash (`\\`)."""
    stripped = first.strip()
    if stripped.startswith('"""'):
        rest = first.lstrip()[3:]
        if rest.rstrip().endswith('"""') and len(rest.rstrip()) >= 3:
            return rest.rstrip()[:-3].strip()
        lines = [rest] if rest else []
        while True:
            try:
                nxt = next_line_fn("... ")
            except EOFError:
                break
            if nxt.rstrip().endswith('"""'):
                before = nxt.rstrip()[:-3]
                if before:
                    lines.append(before)
                break
            lines.append(nxt)
        return "\n".join(lines)

    if first.endswith("\\") and not first.endswith("\\\\"):
        lines = [first[:-1]]
        while True:
            try:
                nxt = next_line_fn("... ")
            except EOFError:
                break
            if nxt.endswith("\\") and not nxt.endswith("\\\\"):
                lines.append(nxt[:-1])
                continue
            lines.append(nxt)
            break
        return "\n".join(lines)

    return first


def _format_stats_line(res: Dict[str, Any], color: bool) -> str:
    st = res.get("stats") or {}
    usage = res.get("usage") or {}
    in_tok = int(st.get("prompt_tokens") or usage.get("prompt_tokens") or 0)
    ptd = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
    cached = int(st.get("cached_tokens") or (ptd.get("cached_tokens") if isinstance(ptd, dict) else 0) or 0)
    gen_tok = int(st.get("completion_tokens") or usage.get("completion_tokens") or 0)
    tps = float(st.get("decode_tok_s") or 0.0)
    ttft = float(res.get("ttft_s") or st.get("prefill_s") or 0.0)
    if tps <= 0.0 and gen_tok >= 2:
        total_s = float(res.get("total_s") or 0.0)
        decode_s = max(0.0, total_s - ttft) if total_s > ttft else total_s
        if decode_s >= 0.05:
            tps = gen_tok / decode_s
    cache_pct = int(round(100.0 * cached / in_tok)) if in_tok > 0 else 0
    cache_note = f"{cache_pct}% cached" if cached > 0 else "cold"
    tau = st.get("spec_tau")
    tau_s = f" · τ={tau:.2f}" if tau else ""
    tps_s = f" @ {tps:.1f} tok/s" if tps > 0 else ""
    return _c(DIM, f"  [{in_tok} in ({cache_note}) · TTFT {ttft:.2f}s · {gen_tok} out{tps_s}{tau_s}]", color)


class AgentSession:
    """Stateful multi-turn OpenAI tool-calling session."""

    def __init__(
        self,
        client: ColliderClient,
        registry: Optional[ToolRegistry] = None,
        *,
        cwd: Optional[str] = None,
        system_prompt: Optional[str] = None,
        project_instructions: Optional[str] = None,
        effort: str = "medium",
        temperature: float = 0.4,
        max_tokens: int = 48128,
        max_steps: int = 50,
        show_thinking: bool = True,
        allow_outside_workspace: bool = False,
        approval: str = "workspace",
        show_diff: bool = True,
        raw_output: bool = False,
        theme: str = "default",
        hook_runner: Optional[HookRunner] = None,
        confirm=None,
        context_window: Optional[int] = None,
        session_id: Optional[str] = None,
        session_name: Optional[str] = None,
        session_created_at: Optional[str] = None,
        initial_messages: Optional[List[Dict[str, Any]]] = None,
        voice: Optional[VoiceController] = None,
    ):
        self.client = client
        self.registry = registry
        self.cwd = cwd or os.getcwd()
        self.tools_enabled = bool(registry is not None and registry.names())
        self._custom_system_prompt = system_prompt
        self._project_instructions = project_instructions
        self._last_resume_cwd_change: Tuple[Optional[str], Optional[str]] = (None, None)
        self._last_resume_other_cwd: Optional[str] = None
        self.system_prompt = build_system_prompt(
            self.cwd,
            system_prompt,
            tools_enabled=self.tools_enabled,
            project_instructions=project_instructions,
            model=getattr(client, "model", None),
        )
        self.effort = normalize_effort(effort) or "medium"
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_steps = int(max_steps)
        self.show_thinking = bool(show_thinking)
        self.allow_outside = bool(allow_outside_workspace)
        self.approval = approval if approval in APPROVAL_CHOICES else "workspace"
        self.show_diff = bool(show_diff)
        self.raw_output = bool(raw_output)
        self.theme: Theme = get_theme(theme)
        self.hook_runner: Optional[HookRunner] = hook_runner
        self.confirm = confirm  # callable(question) -> "y" | "a" | "n"; None means not interactive
        self.voice: Optional[VoiceController] = voice
        self.messages: List[Dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        if initial_messages:
            for m in initial_messages:
                if isinstance(m, dict) and m.get("role") != "system":
                    self.messages.append(dict(m))
        self.context_window = int(context_window) if context_window else None
        self._last_prompt_tokens = 0
        self._last_prompt_chars = 0
        self._last_cached_tokens = 0
        self._session_started_at = time.monotonic()
        self._model_calls = 0
        self._total_prompt_tokens = 0
        self._total_cached_tokens = 0
        self._total_completion_tokens = 0
        self._tps_samples: List[float] = []
        self._last_decode_tps: float = 0.0
        self._last_ask: Optional[Dict[str, Any]] = None
        self._last_bench: Optional[List[Dict[str, Any]]] = None
        self.top_p: Optional[float] = None
        self.auto_compact_pct: Optional[float] = None
        self._tool_counts: Dict[str, int] = {}
        self._hit_step_limit: bool = False
        self._undo_stack: List[List[Dict[str, Any]]] = []
        self._turn_history: List[Dict[str, Any]] = []
        self._pending_images: List[Tuple[Dict[str, Any], str]] = []
        self._allowed_approval_prefixes: set[str] = set()
        self.plan_mode: bool = False
        self.tasks: List[Dict[str, str]] = []
        self.session_id: Optional[str] = session_id
        self.session_name: Optional[str] = session_name
        self.session_created_at: Optional[str] = session_created_at
        schemas = registry.openai_schemas() if self.tools_enabled else []
        self._schema_tokens = int(len(json.dumps(schemas)) / 3.0) if schemas else 0
        if self.registry is not None:
            self.registry.set_session_callbacks(
                tasks_cb=self._handle_update_tasks,
                delegate_cb=self._handle_delegate,
            )

    _WRITE_TOOLS = {"write_file": ("path",), "edit_file": ("path",), "delete_file": ("path",), "move_file": ("src", "dst")}
    # Built-in tools that reach the network: asked for in `edits`/`ask` modes, like `curl`/`wget` in the terminal.
    _NETWORK_TOOLS = ("web_search", "web_fetch")

    def _is_outside(self, raw_path: str, base: Optional[str] = None) -> Optional[str]:
        """The resolved path when it is outside the workspace (symlinks followed), else None."""
        root = os.path.realpath(self.cwd)
        p = os.path.expanduser(os.path.expandvars(raw_path))
        p = os.path.realpath(p if os.path.isabs(p) else os.path.join(base or self.cwd, p))
        if p == root or p.startswith(root.rstrip(os.sep) + os.sep):
            return None
        return p

    def _outside_paths(self, fn_name: str, raw_args: Any) -> List[str]:
        """Paths a file-changing tool (or a shell command that writes) would touch outside the workspace."""
        try:
            a = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        except Exception:
            return []
        if not isinstance(a, dict):
            return []
        if fn_name in ("terminal", "start_process") and self.registry is not None and getattr(self.registry.get(fn_name), "source", "") == "builtin":
            cmd = a.get("command")
            if not isinstance(cmd, str):
                return []
            wd = a.get("workdir")
            base = self.cwd
            if isinstance(wd, str) and wd:
                base = os.path.realpath(os.path.join(self.cwd, os.path.expanduser(wd)))
            out = []
            for raw in shell_write_targets(cmd):
                hit = self._is_outside(raw, base)
                if hit and not _is_scratch_path(hit, self.cwd) and hit not in out:
                    out.append(hit)
            return out
        keys = self._WRITE_TOOLS.get(fn_name)
        if not keys:
            return []
        out = []
        for k in keys:
            v = a.get(k)
            if not isinstance(v, str) or not v:
                continue
            hit = self._is_outside(v)
            if hit and not _is_scratch_path(hit, self.cwd):
                out.append(hit)
        return out

    def _allowed_outside(self, fn_name: str, paths: List[str]) -> bool:
        if self.allow_outside or not paths:
            return True
        if self.confirm is None:
            return False
        ans = self.confirm(f"{fn_name} wants to change {', '.join(paths)}, outside the workspace {self.cwd}. Allow? [y/N/a=always] ")
        if ans is None:
            raise KeyboardInterrupt
        ans = (ans or "").strip().lower()
        if ans in ("a", "always"):
            self.allow_outside = True
            return True
        return ans in ("y", "yes")

    def _approval_reason(self, fn_name: str, raw_args: Any) -> Optional[str]:
        """Return a prompt reason if the active `--approval` mode requires confirmation for this in-workspace call."""
        if self.approval == "workspace":
            return None
        pref = approval_prefix_key(fn_name, raw_args)
        if pref is not None and pref[0] in self._allowed_approval_prefixes:
            return None
        try:
            a = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else {})
        except Exception:
            a = {}
        if not isinstance(a, dict):
            a = {}
        if fn_name in ("terminal", "start_process"):
            cmd = str(a.get("command") or "")
            if self.approval == "ask":
                return f"run shell command: {cmd[:120]}"
            risk = shell_command_risk(cmd)
            if risk or fn_name == "start_process":
                return f"run shell command ({risk or 'background process'}): {cmd[:120]}"
            return None
        if fn_name in self._NETWORK_TOOLS:
            target = a.get("url") or a.get("query") or ""
            return f"network request ({fn_name}): {str(target)[:120]}"
        if fn_name == "delete_file" and self.approval in ("edits", "ask"):
            target = a.get("path") or "file"
            return f"delete_file on {target}"
        if self.approval == "ask" and fn_name in self._WRITE_TOOLS:
            keys = self._WRITE_TOOLS[fn_name]
            targets = [str(a[k]) for k in keys if isinstance(a.get(k), str) and a.get(k)]
            return f"{fn_name} on {', '.join(targets) or 'file'}"
        return None

    def _confirm_approval(self, reason: str, prefix_info: Optional[Tuple[str, str]] = None) -> bool:
        if self.confirm is None:
            return False
        if prefix_info is not None:
            pkey, plabel = prefix_info
            prompt = f"Approval ({self.approval}): {reason}. Allow? [y/N/p=always '{plabel}'/a=all] "
        else:
            pkey = None
            prompt = f"Approval ({self.approval}): {reason}. Allow? [y/N/a=always] "
        ans = self.confirm(prompt)
        if ans is None:
            raise KeyboardInterrupt
        ans = (ans or "").strip().lower()
        if ans in ("a", "always"):
            self.approval = "workspace"
            return True
        if pkey is not None and ans in ("p", "prefix"):
            self._allowed_approval_prefixes.add(pkey)
            return True
        return ans in ("y", "yes")

    def _resolve_tool_path(self, raw: str) -> Path:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = Path(self.cwd) / p
        return p.resolve()

    def _display_path(self, p: Path) -> str:
        try:
            rel = os.path.relpath(p, os.path.realpath(self.cwd))
            return str(p) if rel.startswith("..") else rel
        except ValueError:
            return str(p)

    def _snapshot_before_write(self, fn_name: str, raw_args: Any) -> Optional[Dict[str, Any]]:
        if fn_name not in self._WRITE_TOOLS:
            return None
        try:
            a = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else {})
        except Exception:
            return None
        if not isinstance(a, dict):
            return None
        if fn_name in ("write_file", "edit_file", "delete_file"):
            raw = a.get("path")
            if not isinstance(raw, str) or not raw:
                return None
            p = self._resolve_tool_path(raw)
            existed = p.is_file()
            before_bytes: Optional[bytes] = None
            if existed:
                try:
                    if p.stat().st_size <= MAX_UNDO_SNAPSHOT_BYTES:
                        before_bytes = p.read_bytes()
                    else:
                        return None
                except OSError:
                    return None
            return {"tool": fn_name, "path": p, "existed": existed, "before_bytes": before_bytes}
        if fn_name == "move_file":
            src_raw, dst_raw = a.get("src"), a.get("dst")
            if not isinstance(src_raw, str) or not isinstance(dst_raw, str) or not src_raw or not dst_raw:
                return None
            src_p, dst_p = self._resolve_tool_path(src_raw), self._resolve_tool_path(dst_raw)
            dst_existed = dst_p.is_file()
            dst_bytes: Optional[bytes] = None
            if dst_existed:
                try:
                    if dst_p.stat().st_size <= MAX_UNDO_SNAPSHOT_BYTES:
                        dst_bytes = dst_p.read_bytes()
                except OSError:
                    pass
            return {"tool": "move_file", "src": src_p, "dst": dst_p, "dst_existed": dst_existed, "dst_bytes": dst_bytes}
        return None

    def _record_and_format_diff(
        self,
        snap: Optional[Dict[str, Any]],
        turn_changes: List[Dict[str, Any]],
        *,
        color: bool,
    ) -> str:
        if not snap:
            return ""
        tool = snap["tool"]
        if tool == "move_file":
            turn_changes.append(snap)
            return ""
        p: Path = snap["path"]
        existed = bool(snap["existed"])
        before_bytes: Optional[bytes] = snap["before_bytes"]
        after_bytes: Optional[bytes] = None
        if p.is_file():
            try:
                if p.stat().st_size <= MAX_UNDO_SNAPSHOT_BYTES:
                    after_bytes = p.read_bytes()
            except OSError:
                after_bytes = None
        if existed == p.is_file() and before_bytes == after_bytes:
            return ""
        turn_changes.append(snap)
        if not self.show_diff or tool not in ("write_file", "edit_file"):
            return ""
        before_txt = None if before_bytes is None else before_bytes.decode("utf-8", errors="replace")
        after_txt = None if after_bytes is None else after_bytes.decode("utf-8", errors="replace")
        return format_unified_diff(self._display_path(p), before_txt, after_txt, color=color, theme=self.theme)

    def _revert_change_list(self, changes: List[Dict[str, Any]]) -> List[str]:
        restored: List[str] = []
        for ch in reversed(changes):
            tool = ch["tool"]
            if tool == "move_file":
                src_p: Path = ch["src"]
                dst_p: Path = ch["dst"]
                if dst_p.exists():
                    src_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dst_p), str(src_p))
                if ch.get("dst_existed") and ch.get("dst_bytes") is not None:
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    dst_p.write_bytes(ch["dst_bytes"])
                restored.append(f"moved back {self._display_path(dst_p)} -> {self._display_path(src_p)}")
                continue
            p: Path = ch["path"]
            if ch["existed"]:
                if ch["before_bytes"] is not None:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(ch["before_bytes"])
                    restored.append(f"restored {self._display_path(p)}")
            else:
                if p.is_file():
                    p.unlink()
                    restored.append(f"removed created file {self._display_path(p)}")
        return restored

    def list_undo_checkpoints(self) -> List[Dict[str, Any]]:
        """Describe every revertible file checkpoint currently on the undo stack (newest first)."""
        out: List[Dict[str, Any]] = []
        total = len(self._undo_stack)
        for idx, changes in enumerate(reversed(self._undo_stack), start=1):
            files: List[str] = []
            for ch in changes:
                tool = ch.get("tool")
                if tool == "move_file":
                    files.append(f"moved {self._display_path(ch['src'])} -> {self._display_path(ch['dst'])}")
                else:
                    disp = self._display_path(ch["path"])
                    action = "modified" if ch.get("existed") else "created"
                    if tool == "delete_file":
                        action = "deleted"
                    files.append(f"{action} {disp}")
            out.append({"step": total - idx + 1, "files": files})
        return out

    def undo_last(self) -> List[str]:
        """Revert the file modifications recorded in the most recent turn. Returns human-readable descriptions."""
        if not self._undo_stack:
            return []
        changes = self._undo_stack.pop()
        restored = self._revert_change_list(changes)
        if restored and len(self.messages) > 1:
            self.messages.append({
                "role": "user",
                "content": f"[Collider: the user ran /undo and reverted the previous turn's file changes: {'; '.join(restored)}.]",
            })
            self.messages.append({
                "role": "assistant",
                "content": "Understood — those file changes were reverted.",
            })
        return restored

    def rewind(self, turns: int = 1) -> Dict[str, Any]:
        """Roll back both conversation messages and file modifications by up to `turns` turns."""
        n = max(1, int(turns or 1))
        if not self._turn_history:
            return {"rewound_turns": 0, "restored_files": [], "remaining_turns": 0}
        actual = min(n, len(self._turn_history))
        popped = [self._turn_history.pop() for _ in range(actual)]
        restored: List[str] = []
        for entry in popped:
            ch = entry.get("changes") or []
            if ch:
                restored.extend(self._revert_change_list(ch))
                if self._undo_stack and self._undo_stack[-1] is ch:
                    self._undo_stack.pop()
        target_msg_len = popped[-1]["msg_start"]
        del self.messages[target_msg_len:]
        self._last_prompt_tokens = 0
        self._last_prompt_chars = 0
        self._last_cached_tokens = 0
        self.client.reset_cache()
        return {
            "rewound_turns": actual,
            "restored_files": restored,
            "remaining_turns": sum(1 for m in self.messages if m.get("role") == "user"),
        }

    def build_ask_handoff(
        self,
        question: Optional[str] = None,
        *,
        max_chars: int = 24000,
    ) -> Optional[str]:
        """Build a bounded, ground-truth handoff packet for `/ask <profile> [question]`.

        Includes recent conversation context, the last turn's tool trace (with parsed shell exit codes
        and stdout tails), scoped `git diff` prioritizing files touched in the latest turn,
        live `git status --short`, newly created untracked code files, and the primary model's summary.
        """
        non_sys = [m for m in self.messages if m.get("role") != "system"]
        last_assistant = next(
            (str(m.get("content") or "").strip() for m in reversed(non_sys) if m.get("role") == "assistant" and m.get("content")),
            "",
        )
        q_clean = (question or "").strip()
        if not non_sys and not q_clean:
            diff_txt, _lbl = gather_git_diff(self.cwd, ref="--staged", max_chars=8000)
            if diff_txt is None:
                return None
            return f"Review this staged diff concisely:\n\n```diff\n{diff_txt}\n```"

        def _format_tool_outcome(fname: str, raw_out: str) -> str:
            if not raw_out:
                return ""
            if fname in ("terminal", "start_process"):
                try:
                    obj = json.loads(raw_out)
                except Exception:
                    obj = None
                if isinstance(obj, dict) and ("exit_code" in obj or "stdout" in obj or "stderr" in obj):
                    parts_o: List[str] = []
                    if "exit_code" in obj:
                        parts_o.append(f"exit={obj.get('exit_code')}")
                    if obj.get("timed_out"):
                        parts_o.append("TIMED_OUT")
                    if obj.get("error"):
                        parts_o.append(f"error={str(obj['error'])[:200]}")
                    stdout_s = str(obj.get("stdout") or "").strip()
                    stderr_s = str(obj.get("stderr") or "").strip()
                    if stdout_s:
                        lines = [ln.rstrip() for ln in stdout_s.splitlines() if ln.strip()]
                        tail_txt = "\n    ".join(lines[-10:])
                        if len(tail_txt) > 650:
                            tail_txt = "... " + tail_txt[-640:]
                        parts_o.append(f"stdout tail:\n    {tail_txt}")
                    if stderr_s:
                        err_lines = [ln.rstrip() for ln in stderr_s.splitlines() if ln.strip()]
                        err_tail = " | ".join(err_lines[-4:])
                        if len(err_tail) > 240:
                            err_tail = "... " + err_tail[-230:]
                        parts_o.append(f"stderr: {err_tail}")
                    return " ; ".join(parts_o)
            compact_out = " ".join(raw_out.split())
            if len(compact_out) > 320:
                compact_out = compact_out[:150] + " ... " + compact_out[-150:]
            return compact_out

        # 1. Locate the last user turn index to separate prior history from current turn's tool trace
        user_indices = [i for i, m in enumerate(non_sys) if m.get("role") == "user"]
        last_u_idx = user_indices[-1] if user_indices else -1

        sections: List[str] = []
        if q_clean:
            sections.append(f"Review request:\n{q_clean}")
        else:
            sections.append(
                "Review request:\nVerify the primary assistant's claims against the actual tool trace, "
                "scoped git diff, new file contents, and git status below. Flag concrete bugs, unintended "
                "side effects, missed edge cases, or discrepancies. Stay concise and grounded in the evidence shown."
            )

        # 2. Compact prior turn digest (up to 3 prior user/assistant exchanges before the last turn)
        if len(user_indices) >= 2:
            prior_lines: List[str] = []
            for pos in range(max(0, len(user_indices) - 4), len(user_indices) - 1):
                u_i = user_indices[pos]
                nxt_i = user_indices[pos + 1]
                u_txt = " ".join(self._extract_text(non_sys[u_i].get("content")).split())
                a_txt = ""
                for j in range(nxt_i - 1, u_i, -1):
                    if non_sys[j].get("role") == "assistant" and non_sys[j].get("content"):
                        a_txt = " ".join(str(non_sys[j]["content"]).split())
                        break
                if u_txt:
                    prior_lines.append(f"- User: {u_txt[:220]}")
                if a_txt:
                    prior_lines.append(f"  Assistant: {a_txt[:280]}")
            if prior_lines:
                sections.append("Prior conversation summary:\n" + "\n".join(prior_lines)[:1800])

        # 3. Last user prompt + last turn's tool execution trace
        written_in_turn: List[str] = []
        if last_u_idx >= 0:
            last_u_txt = self._extract_text(non_sys[last_u_idx].get("content")).strip()
            if last_u_txt:
                sections.append(f"Latest user task:\n{last_u_txt[:1800]}")

            tool_results: Dict[str, str] = {}
            for m in non_sys[last_u_idx + 1:]:
                if m.get("role") == "tool" and m.get("tool_call_id"):
                    tool_results[str(m["tool_call_id"])] = self._extract_text(m.get("content"))

            trace_lines: List[str] = []
            for m in non_sys[last_u_idx + 1:]:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    for tc in m.get("tool_calls") or []:
                        fn = tc.get("function") or {}
                        fname = str(fn.get("name") or "")
                        summary = _summarize_tool_call(fname, fn.get("arguments"))
                        raw_out = tool_results.get(str(tc.get("id") or ""), "")
                        outcome = _format_tool_outcome(fname, raw_out)
                        trace_lines.append(f"- {summary} -> {outcome}" if outcome else f"- {summary}")
                        if fname in ("write_file", "edit_file", "delete_file", "move_file"):
                            try:
                                a_obj = json.loads(fn.get("arguments") or "{}") if isinstance(fn.get("arguments"), str) else (fn.get("arguments") or {})
                                if isinstance(a_obj, dict):
                                    for k in ("path", "src", "dst"):
                                        p_str = str(a_obj.get(k) or "").strip()
                                        if p_str:
                                            rel_norm = os.path.normpath(p_str).replace("\\", "/")
                                            if rel_norm not in written_in_turn:
                                                written_in_turn.append(rel_norm)
                            except Exception:
                                pass
            if trace_lines:
                sections.append("Tools executed in latest turn:\n" + "\n".join(trace_lines)[:5000])

        # 4. Primary assistant's final response
        if last_assistant:
            sections.append(f"Primary assistant ({self.client.model}) final summary:\n{last_assistant[:3200]}")

        # 5. Live git ground truth (status + turn-scoped diff + newly created untracked code files)
        untracked_paths: List[str] = []
        modified_paths: List[str] = []
        if shutil.which("git"):
            try:
                st_p = subprocess.run(
                    ["git", "status", "--short"],
                    cwd=self.cwd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                )
                if st_p.returncode == 0 and (st_p.stdout or "").strip():
                    st_lines = (st_p.stdout or "").strip().splitlines()
                    st_body = "\n".join(st_lines[:40])
                    if len(st_lines) > 40:
                        st_body += f"\n... ({len(st_lines) - 40} more)"
                    sections.append(f"Workspace `git status --short`:\n```\n{st_body}\n```")
                    for ln in st_lines:
                        if ln.startswith("?? "):
                            rel_u = ln[3:].strip().strip('"')
                            if rel_u and not rel_u.endswith("/"):
                                untracked_paths.append(rel_u)
                        elif len(ln) >= 4:
                            rel_m = ln[3:].strip().strip('"')
                            if rel_m:
                                modified_paths.append(rel_m)
            except (OSError, subprocess.TimeoutExpired):
                pass

            # Prioritize diffs for files actually touched by write/edit tools in this turn so
            # pre-existing dirty files (e.g. unrelated data/evidence) do not crowd out this turn's diff.
            scoped_diff = ""
            written_set = set(written_in_turn)
            if written_in_turn:
                try:
                    dp = subprocess.run(
                        ["git", "diff", "HEAD", "--", *written_in_turn],
                        cwd=self.cwd,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=8.0,
                    )
                    if dp.returncode == 0 and (dp.stdout or "").strip():
                        scoped_diff = (dp.stdout or "").strip()
                        if len(scoped_diff) > 16000:
                            scoped_diff = scoped_diff[:15960] + "\n[... truncated ...]"
                except (OSError, subprocess.TimeoutExpired):
                    scoped_diff = ""
            if scoped_diff:
                sections.append(f"Turn-scoped `git diff HEAD` ({', '.join(written_in_turn)}):\n```diff\n{scoped_diff}\n```")
                other_mods = [p for p in modified_paths if os.path.normpath(p).replace("\\", "/") not in written_set]
                if other_mods:
                    sections.append(
                        "Other modified tracked files NOT edited via write/edit tools in this turn "
                        f"(likely pre-existing or generated): {', '.join(other_mods[:12])}"
                    )
            else:
                diff_txt, diff_lbl = gather_git_diff(self.cwd, max_chars=16000)
                if diff_txt:
                    sections.append(f"Workspace `{diff_lbl}`:\n```diff\n{diff_txt}\n```")

        # Include full contents (up to budget) of newly created untracked code files (since `git diff` omits untracked files).
        _code_exts = {
            ".py", ".js", ".cjs", ".mjs", ".ts", ".tsx", ".jsx", ".sh", ".bash",
            ".json", ".jsonc", ".yml", ".yaml", ".toml", ".css", ".html", ".go", ".rs", ".c", ".h", ".cpp",
        }
        new_candidates: List[str] = []
        untracked_set = set(untracked_paths)
        for rel_norm in written_in_turn:
            if rel_norm in untracked_set or (not untracked_set and (Path(self.cwd) / rel_norm).is_file()):
                if rel_norm not in new_candidates:
                    new_candidates.append(rel_norm)
        for rel_u in untracked_paths:
            if rel_u not in new_candidates and Path(rel_u).suffix.lower() in _code_exts:
                new_candidates.append(rel_u)

        new_file_blocks: List[str] = []
        new_budget = 8000
        for rel_p in new_candidates[:4]:
            if new_budget <= 200:
                break
            fp = Path(self.cwd) / rel_p
            if not fp.is_file():
                continue
            try:
                raw_b = fp.read_bytes()
            except OSError:
                continue
            if not raw_b or _looks_binary(raw_b[:2048]):
                continue
            txt_f = raw_b.decode("utf-8", errors="replace")
            if len(txt_f) > new_budget:
                txt_f = txt_f[: new_budget - 40] + "\n[... truncated ...]"
            new_file_blocks.append(f"File `{rel_p}` (untracked / new, {len(raw_b)} bytes):\n```\n{txt_f}\n```")
            new_budget -= len(txt_f)
        if new_file_blocks:
            sections.append("Newly created untracked files:\n" + "\n\n".join(new_file_blocks))

        combined = "\n\n".join(sections)
        if len(combined) > max_chars:
            combined = combined[: max_chars - 32] + "\n[... handoff truncated ...]"
        return combined

    @staticmethod
    def _extract_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
            return "\n".join(p for p in parts if p)
        return str(content or "")

    def fork(self, name: Optional[str] = None) -> Dict[str, Any]:
        """Branch the current conversation into a new saved session ID without mutating the original."""
        rec = save_session(
            self.messages,
            cwd=self.cwd,
            model=self.client.model,
            effort=self.effort,
            name=(name.strip() if isinstance(name, str) and name.strip() else None),
            session_id=None,
            created_at=None,
        )
        self.session_id = str(rec["id"])
        self.session_name = rec.get("name")
        self.session_created_at = rec.get("created_at")
        return rec

    def _handle_update_tasks(self, cleaned_tasks: List[Dict[str, str]]) -> str:
        self.tasks = list(cleaned_tasks)
        return json.dumps({"ok": True, "count": len(self.tasks), "tasks": self.tasks}, ensure_ascii=False)

    def format_tasks(self, *, color: bool = False) -> str:
        if not self.tasks:
            return "  (no tasks tracked yet)"
        th = self.theme
        icons = {
            "done": th.style(th.success, "✓", color),
            "in_progress": th.style(th.accent, "▸", color),
            "pending": th.style(th.muted, "○", color),
            "skipped": th.style(th.warning, "–", color),
        }
        lines: List[str] = []
        for item in self.tasks:
            st = item.get("status", "pending")
            title = item.get("title", "")
            mark = icons.get(st, "○")
            styled_title = th.style(th.muted, title, color) if st in ("done", "skipped") else title
            lines.append(f"    {mark} {styled_title}")
        return "\n".join(lines)

    def _handle_delegate(self, task: str, max_steps: int) -> str:
        """Run an isolated read-only child `AgentSession` to research a sub-task cleanly."""
        ro_reg = ToolRegistry()
        if self.registry is not None:
            for spec in self.registry.list_tools():
                if spec.read_only and spec.name not in ("delegate", "update_tasks"):
                    ro_reg.register(spec)
        child = AgentSession(
            self.client,
            ro_reg if ro_reg.names() else None,
            cwd=self.cwd,
            effort="low",
            temperature=min(self.temperature, 0.3),
            max_tokens=min(self.max_tokens, 4096),
            max_steps=max(1, min(20, int(max_steps))),
            show_thinking=False,
            allow_outside_workspace=False,
            approval="workspace",
            show_diff=False,
            raw_output=True,
            context_window=self.context_window,
        )
        out_buf, err_buf = io.StringIO(), io.StringIO()
        try:
            res = child.run_turn(task, interactive=False, out_stream=out_buf, err_stream=err_buf)
            return json.dumps(
                {
                    "ok": True,
                    "summary": (res.get("content") or "").strip(),
                    "steps": res.get("steps", 1),
                    "tools_used": res.get("tools") or [],
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps({"error": f"subagent failed: {exc}"}, ensure_ascii=False)

    def _active_tool_schemas(self) -> Optional[List[Dict[str, Any]]]:
        if not self.tools_enabled or self.registry is None:
            return None
        if not self.plan_mode:
            return self.registry.openai_schemas()
        ro = [spec.to_openai_schema() for spec in self.registry.list_tools() if spec.read_only]
        return ro or None

    def _is_parallel_safe(self, fn_name: str, raw_args: Any) -> bool:
        if self.registry is None:
            return False
        if self.hook_runner is not None and self.hook_runner.active:
            return False
        spec = self.registry.get(fn_name)
        if spec is None or not spec.read_only:
            return False
        if self._outside_paths(fn_name, raw_args):
            return False
        if self._approval_reason(fn_name, raw_args) is not None:
            return False
        return True

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self._undo_stack.clear()
        self._turn_history.clear()
        self.tasks.clear()
        self._last_prompt_tokens = 0
        self._last_prompt_chars = 0
        self._last_cached_tokens = 0
        self._session_started_at = time.monotonic()
        self._model_calls = 0
        self._total_prompt_tokens = 0
        self._total_cached_tokens = 0
        self._total_completion_tokens = 0
        self._tps_samples.clear()
        self._last_decode_tps = 0.0
        self._tool_counts.clear()
        self.session_id = None
        self.session_name = None
        self.session_created_at = None
        self.client.reset_cache()

    def _refresh_system_prompt(self) -> None:
        """Rebuild system prompt (e.g. after switching model/profile) and update messages[0]."""
        self.system_prompt = build_system_prompt(
            self.cwd,
            self._custom_system_prompt,
            tools_enabled=self.tools_enabled,
            project_instructions=self._project_instructions,
            model=getattr(self.client, "model", None),
        )
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0]["content"] = self.system_prompt

    def switch_model(self, model_id: str) -> str:
        """Switch the requested model ID on the active server."""
        clean = (model_id or "").strip()
        if not clean:
            raise ValueError("Model ID must not be empty.")
        self.client.model = clean
        self._refresh_system_prompt()
        self._last_prompt_tokens = 0
        self._last_prompt_chars = 0
        self._last_cached_tokens = 0
        return clean

    def switch_profile(self, name: str, profile: Dict[str, Any]) -> Dict[str, Any]:
        """Switch the active backend client and optional session parameters to a named profile."""
        new_base = str(profile.get("base_url") or self.client.base_url)
        new_key = str(profile.get("api_key") or self.client.api_key)
        new_model = str(profile.get("model") or self.client.model)
        old_client = self.client
        new_client = ColliderClient(
            base_url=new_base,
            api_key=new_key,
            model=new_model,
            timeout=old_client.timeout,
            max_retries=old_client.max_retries,
            retry_backoff_s=old_client.retry_backoff_s,
        )
        self.client = new_client
        if old_client is not new_client:
            old_client.close()
        self._refresh_system_prompt()
        if "effort" in profile:
            eff = normalize_effort(str(profile["effort"]))
            if eff:
                self.effort = eff
        if "temp" in profile and isinstance(profile["temp"], (int, float)):
            self.temperature = float(profile["temp"])
        if "top_p" in profile and isinstance(profile["top_p"], (int, float)):
            self.top_p = float(profile["top_p"])
        else:
            self.top_p = None
        if "auto_compact_pct" in profile and isinstance(profile["auto_compact_pct"], (int, float)):
            v_acp = float(profile["auto_compact_pct"])
            self.auto_compact_pct = v_acp if 50.0 <= v_acp <= 98.0 else None
        if "max_tokens" in profile and isinstance(profile["max_tokens"], int) and profile["max_tokens"] > 0:
            self.max_tokens = int(profile["max_tokens"])
        if "max_steps" in profile and isinstance(profile["max_steps"], int) and profile["max_steps"] > 0:
            self.max_steps = int(profile["max_steps"])
        if "approval" in profile and profile["approval"] in APPROVAL_CHOICES:
            self.approval = str(profile["approval"])
        if "show_thinking" in profile and isinstance(profile["show_thinking"], bool):
            self.show_thinking = profile["show_thinking"]
        if "show_diff" in profile and isinstance(profile["show_diff"], bool):
            self.show_diff = profile["show_diff"]
        if "raw_output" in profile and isinstance(profile["raw_output"], bool):
            self.raw_output = profile["raw_output"]
        if "theme" in profile and profile["theme"] in THEME_CHOICES:
            self.theme = get_theme(str(profile["theme"]))
        if "allow_outside_workspace" in profile and isinstance(profile["allow_outside_workspace"], bool):
            self.allow_outside = profile["allow_outside_workspace"]

        self._last_prompt_tokens = 0
        self._last_prompt_chars = 0
        self._last_cached_tokens = 0
        st = new_client.status(timeout=2.0)
        ctx = _status_context_window(st)
        if ctx:
            self.context_window = ctx
        return {"profile": name, "base_url": new_client.base_url, "model": new_client.model, "status": st}

    def save(self, name: Optional[str] = None) -> Dict[str, Any]:
        """Persist current session history to disk and update session metadata."""
        use_name = name.strip() if isinstance(name, str) and name.strip() else self.session_name
        rec = save_session(
            self.messages,
            cwd=self.cwd,
            model=self.client.model,
            effort=self.effort,
            name=use_name,
            session_id=self.session_id,
            created_at=self.session_created_at,
        )
        self.session_id = str(rec["id"])
        self.session_name = rec.get("name")
        self.session_created_at = rec.get("created_at")
        return rec

    def load_from_record(self, record: Dict[str, Any], *, switch_cwd: bool = False) -> Dict[str, Any]:
        """Replace current conversation messages with a previously saved session record.

        The workspace stays the current folder; `switch_cwd=True` (`/resume <ref> --cd`) moves it to the
        folder the session was saved in. A differing saved folder is reported in `_last_resume_other_cwd`.
        """
        switched_cwd: Optional[str] = None
        missing_cwd: Optional[str] = None
        self._last_resume_other_cwd = None
        rec_cwd = str(record.get("cwd") or "").strip()
        if rec_cwd:
            if os.path.isdir(rec_cwd):
                target = os.path.realpath(rec_cwd)
                if target != os.path.realpath(self.cwd) and not switch_cwd:
                    self._last_resume_other_cwd = target
                elif target != os.path.realpath(self.cwd):
                    self.cwd = target
                    if self._custom_system_prompt is None:
                        proj_text, _ = load_project_instructions(self.cwd)
                        self._project_instructions = proj_text or None
                    self.system_prompt = build_system_prompt(
                        self.cwd,
                        self._custom_system_prompt,
                        tools_enabled=self.tools_enabled,
                        project_instructions=self._project_instructions,
                        model=getattr(self.client, "model", None),
                    )
                    switched_cwd = target
            else:
                missing_cwd = rec_cwd
        self._last_resume_cwd_change = (switched_cwd, missing_cwd)
        msgs = [{"role": "system", "content": self.system_prompt}]
        for m in record.get("messages") or []:
            if isinstance(m, dict) and m.get("role") != "system":
                msgs.append(dict(m))
        self.messages = msgs
        self._undo_stack.clear()
        self._turn_history.clear()
        self.tasks.clear()
        self._last_prompt_tokens = 0
        self._last_prompt_chars = 0
        self._last_cached_tokens = 0
        self.session_id = str(record.get("id") or "") or None
        self.session_name = record.get("name")
        self.session_created_at = record.get("created_at")
        self.client.reset_cache()
        return record

    def context_stats(self) -> Dict[str, Any]:
        """Return token estimates, context window utilization, and message breakdown."""
        est = self._estimate_tokens()
        ctx = self.context_window
        pct = round(100.0 * est / ctx, 1) if ctx and ctx > 0 else None
        cache_pct = (
            int(round(100.0 * self._last_cached_tokens / self._last_prompt_tokens))
            if self._last_prompt_tokens > 0
            else 0
        )
        return {
            "estimated_tokens": est,
            "last_prompt_tokens": self._last_prompt_tokens,
            "context_window": ctx,
            "percent_used": pct,
            "last_cached_tokens": self._last_cached_tokens,
            "last_cache_pct": cache_pct,
            "messages_count": len(self.messages),
            "user_turns": sum(1 for m in self.messages if m.get("role") == "user"),
            "tool_messages": sum(1 for m in self.messages if m.get("role") == "tool"),
        }

    def format_context_status(self, *, color: bool = False) -> str:
        st = self.context_stats()
        est = st["estimated_tokens"]
        ctx = st["context_window"]
        if ctx:
            pct = min(100.0, max(0.0, float(st["percent_used"] or 0.0)))
            filled = int(round(pct / 5.0))
            if color and self.theme.rule_stops and not self.theme.mono and filled > 0:
                bar_filled = gradient_text("█" * filled, self.theme.rule_stops, color=True)
                bar_empty = self.theme.style(self.theme.muted, "·" * (20 - filled), True)
                bar_str = bar_filled + bar_empty
            else:
                bar_color = RED if pct >= 85 else (YELLOW if pct >= 65 else GREEN)
                bar_str = _c(bar_color, "█" * filled + "·" * (20 - filled), color)
            head = f"Context usage: ~{est:,} / {ctx:,} tokens ({pct:.1f}%) [{bar_str}]"
        else:
            head = f"Context usage: ~{est:,} tokens (context window size unknown)"
        lines = [
            head,
            f"  Messages : {st['messages_count']} ({st['user_turns']} user turns, {st['tool_messages']} tool outputs)",
        ]
        if st["last_prompt_tokens"]:
            lines.append(
                f"  Last turn: {st['last_prompt_tokens']:,} prompt tokens ({st['last_cache_pct']}% KV cached)"
            )
        return "\n".join(lines)

    def session_stats(self) -> Dict[str, Any]:
        elapsed = round(max(0.0, time.monotonic() - self._session_started_at), 1)
        avg_tps = round(sum(self._tps_samples) / len(self._tps_samples), 1) if self._tps_samples else 0.0
        cache_pct = (
            int(round(100.0 * self._total_cached_tokens / self._total_prompt_tokens))
            if self._total_prompt_tokens > 0
            else 0
        )
        return {
            "elapsed_s": elapsed,
            "model_calls": self._model_calls,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_cached_tokens": self._total_cached_tokens,
            "cache_hit_pct": cache_pct,
            "total_completion_tokens": self._total_completion_tokens,
            "avg_decode_tok_s": avg_tps,
            "tool_calls": dict(self._tool_counts),
            "total_tool_calls": sum(self._tool_counts.values()),
        }

    def format_session_stats(self, *, color: bool = False) -> str:
        st = self.session_stats()
        th = self.theme
        hdr = (
            gradient_text("Session Telemetry", th.banner_stops, color=True, bold=True)
            if (color and th.banner_stops and not th.mono)
            else th.style(th.accent, "Session Telemetry", color)
        )
        lines = [
            hdr,
            f"  Model      : {self.client.model} ({self.client.base_url})",
            f"  Duration   : {st['elapsed_s']:.1f}s across {st['model_calls']} model call(s)",
            f"  Tokens     : {st['total_prompt_tokens']:,} in ({st['cache_hit_pct']}% KV cached) · {st['total_completion_tokens']:,} out",
        ]
        if st["avg_decode_tok_s"] > 0:
            lines.append(f"  Avg speed  : {st['avg_decode_tok_s']:.1f} tok/s")
        if st["tool_calls"]:
            top = ", ".join(f"{k}×{v}" for k, v in sorted(st["tool_calls"].items(), key=lambda kv: (-kv[1], kv[0])))
            lines.append(f"  Tools ({st['total_tool_calls']}) : {top}")
        else:
            lines.append("  Tools (0)  : none")
        return "\n".join(lines)

    def compact_with_model(self, focus: Optional[str] = None, *, err_stream=None) -> Dict[str, Any]:
        """Summarize older conversation turns using the model to reclaim context window space."""
        non_sys = self.messages[1:]
        if len(non_sys) <= 2:
            return {"compacted": False, "reason": "Not enough conversation history to compact yet."}

        before_tokens = self._estimate_tokens()
        user_indices = [i for i, m in enumerate(self.messages) if m.get("role") == "user"]
        if len(user_indices) >= 3:
            split_at = user_indices[-1]
            older = self.messages[1:split_at]
            recent = self.messages[split_at:]
        else:
            older = self.messages[1:]
            recent = []

        transcript_parts: List[str] = []
        for m in older:
            role = str(m.get("role") or "unknown").upper()
            raw_c = m.get("content")
            if isinstance(raw_c, list):
                t_bits = [str(p.get("text") or "") for p in raw_c if isinstance(p, dict) and p.get("type") == "text"]
                n_img = sum(1 for p in raw_c if isinstance(p, dict) and p.get("type") == "image_url")
                if n_img:
                    t_bits.append(f"[{n_img} image(s) attached]")
                content = "\n".join(b for b in t_bits if b).strip()
            else:
                content = str(raw_c or "").strip()
            if role == "TOOL" and len(content) > 1200:
                content = content[:800] + "\n[... truncated ...]\n" + content[-300:]
            elif len(content) > 4000:
                content = content[:3000] + "\n[... truncated ...]\n" + content[-800:]
            if m.get("tool_calls"):
                calls = ", ".join(
                    _summarize_tool_call(
                        str((tc.get("function") or {}).get("name", "")),
                        (tc.get("function") or {}).get("arguments", "{}"),
                    )
                    for tc in m["tool_calls"]
                )
                line = f"{role} [tools: {calls}]" + (f"\n{content}" if content else "")
            else:
                line = f"{role}: {content}"
            transcript_parts.append(line)

        transcript = "\n\n".join(transcript_parts)
        if len(transcript) > 28000:
            transcript = transcript[:14000] + "\n\n[... middle omitted ...]\n\n" + transcript[-12000:]

        focus_note = f"\nPay special attention to: {focus.strip()}" if focus and focus.strip() else ""
        prompt = (
            "Summarize the conversation transcript below so an AI coding assistant can seamlessly continue the work.\n"
            "Be concise and concrete. Include:\n"
            "1. User goals and constraints\n"
            "2. Key facts discovered and decisions made\n"
            "3. Exact file paths read, created, or modified\n"
            "4. Open tasks, errors, or next steps"
            f"{focus_note}\n\n"
            f"--- TRANSCRIPT ---\n{transcript}\n--- END ---"
        )
        try:
            res = self.client.stream_chat_completion(
                messages=[
                    {"role": "system", "content": "You summarize technical conversations concisely and accurately."},
                    {"role": "user", "content": prompt},
                ],
                tools=None,
                effort="low",
                temperature=0.2,
                max_tokens=min(2048, self.max_tokens),
            )
            summary = (res.get("content") or "").strip()
            if not summary:
                raise RuntimeError("model returned an empty summary")
            self.messages = [
                self.messages[0],
                {"role": "user", "content": f"[Compacted conversation summary]\n\n{summary}"},
                {"role": "assistant", "content": "Understood. I have the summary of our earlier work and am ready to continue."},
                *recent,
            ]
            self._last_prompt_tokens = 0
            self._last_prompt_chars = 0
            self._last_cached_tokens = 0
            self.client.reset_cache()
            return {
                "compacted": True,
                "mode": "llm",
                "before_tokens": before_tokens,
                "after_tokens": self._estimate_tokens(),
                "kept_recent_messages": len(recent),
                "summary": summary,
            }
        except Exception as exc:
            target = max(1024, int(before_tokens * 0.5))
            changed = self._compact(target)
            if err_stream is not None:
                err_stream.write(_c(YELLOW, f"  [LLM compaction unavailable ({exc}); used heuristic trim]\n", _use_color(err_stream)))
                err_stream.flush()
            return {
                "compacted": changed,
                "mode": "heuristic",
                "before_tokens": before_tokens,
                "after_tokens": self._estimate_tokens(),
                "fallback_reason": str(exc),
            }

    INTERRUPTED_NOTE = "(Stopped: the user interrupted this turn before it finished.)"

    def _close_interrupted_turn(self, n_before: int) -> None:
        """After Ctrl-C, leave a history the model will not try to finish.

        If nothing ran yet, the interrupted question is dropped, so the next message is answered on its own.
        If tools already ran (files may have changed), the turn is kept, every open tool call gets a result,
        and a short assistant note closes the turn.
        """
        turn = self.messages[n_before + 1:]
        if not any(m.get("role") == "tool" for m in turn):
            del self.messages[n_before:]
            return
        self._repair_history()
        self.messages.append({"role": "assistant", "content": self.INTERRUPTED_NOTE})

    TRIMMED_NOTE = "[earlier tool output removed to fit the context window]"
    DROPPED_NOTE = "[Earlier messages in this conversation were removed to fit the context window.]"
    SHORT_TOOL_CHARS = 400

    def _msg_chars(self, msgs: Optional[List[Dict[str, Any]]] = None) -> int:
        n = 0
        for m in (self.messages if msgs is None else msgs):
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text":
                        n += len(str(part.get("text") or ""))
                    elif isinstance(part, dict) and part.get("type") == "image_url":
                        n += 768  # approximate token-equivalent char weight for an attached image
                n += 16
            else:
                n += len(str(c or "")) + 16
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                n += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or "")) + 16
        return n

    def _estimate_tokens(self, extra_chars: int = 0) -> int:
        """Prompt size in tokens, scaled from the last prompt the server measured."""
        chars = self._msg_chars() + extra_chars
        if self._last_prompt_tokens and self._last_prompt_chars:
            ratio = self._last_prompt_chars / max(1, self._last_prompt_tokens - self._schema_tokens)
            ratio = min(6.0, max(1.5, ratio))
        else:
            ratio = 3.0
        return int(chars / ratio) + self._schema_tokens

    def _tool_call_label_map(self) -> Dict[str, str]:
        labels: Dict[str, str] = {}
        for m in self.messages:
            if m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m.get("tool_calls") or []:
                    tc_id = tc.get("id")
                    fn = tc.get("function") or {}
                    if tc_id and fn.get("name"):
                        labels[str(tc_id)] = _summarize_tool_call(str(fn["name"]), fn.get("arguments"))
        return labels

    def _default_keep_last_tools(self) -> int:
        """Keep more recent tool outputs intact on wide-context models so files aren't re-read."""
        ctx = self.context_window or 0
        if ctx >= 96_000:
            return 10
        if ctx >= 60_000:
            return 6
        return 2

    def _trimmed_tool_chars(self) -> int:
        ctx = self.context_window or 0
        if ctx >= 96_000:
            return 800
        if ctx >= 60_000:
            return 600
        return self.SHORT_TOOL_CHARS

    def _trim_old_tool_outputs(self, keep_last: Optional[int] = None) -> bool:
        """Shorten the oldest tool outputs (all but the last few), keeping tool identity + head & tail."""
        keep_n = self._default_keep_last_tools() if keep_last is None else max(0, int(keep_last))
        keep_chars = self._trimmed_tool_chars()

        def _is_trimmable_tool(m: Dict[str, Any]) -> bool:
            if m.get("role") != "tool":
                return False
            raw = m.get("content")
            if isinstance(raw, list):
                return any(isinstance(p, dict) and p.get("type") == "image_url" for p in raw)
            s = str(raw or "")
            return len(s) > keep_chars + 120 and not s.endswith(self.TRIMMED_NOTE)

        idx = [i for i, m in enumerate(self.messages) if _is_trimmable_tool(m)]
        if len(idx) <= keep_n:
            return False
        labels = self._tool_call_label_map()
        head_n = keep_chars // 2
        tail_n = keep_chars - head_n
        for i in idx[: max(1, (len(idx) - keep_n + 1) // 2)]:
            m = self.messages[i]
            tc_lbl = labels.get(str(m.get("tool_call_id") or "")) or str(m.get("name") or "tool")
            raw = m.get("content")
            if isinstance(raw, list):
                summary_txt = self._extract_text(raw).strip()
                trimmed_body = (
                    f"[trimmed {tc_lbl} — image omitted from older turn]\n"
                    f"{summary_txt[:keep_chars]}\n"
                    f"{self.TRIMMED_NOTE}"
                )
            else:
                c = str(raw or "")
                omitted = max(0, len(c) - (head_n + tail_n))
                trimmed_body = (
                    f"[trimmed {tc_lbl} — {omitted:,} chars omitted]\n"
                    f"{c[:head_n]}\n...\n{c[-tail_n:]}\n"
                    f"{self.TRIMMED_NOTE}"
                )
            self.messages[i] = dict(m, content=trimmed_body)
        return True

    def _drop_oldest_turn(self) -> bool:
        """Remove the oldest whole exchange (a user message and everything up to the next one), never the current turn."""
        users = [i for i, m in enumerate(self.messages) if m.get("role") == "user"]
        if len(users) < 2:
            return False
        start, end = users[0], users[1]
        del self.messages[start:end]
        first = self.messages[start]
        fc = first.get("content")
        if isinstance(fc, list):
            updated_parts = list(fc)
            if not (updated_parts and isinstance(updated_parts[0], dict) and str(updated_parts[0].get("text") or "").startswith(self.DROPPED_NOTE)):
                updated_parts.insert(0, {"type": "text", "text": self.DROPPED_NOTE})
            self.messages[start] = dict(first, content=updated_parts)
        elif not str(fc or "").startswith(self.DROPPED_NOTE):
            self.messages[start] = dict(first, content=f"{self.DROPPED_NOTE}\n\n{fc or ''}")
        return True

    def _compact(self, target_tokens: int) -> bool:
        """Make the conversation fit in target_tokens: shorten old tool output, then drop the oldest exchanges."""
        changed = False
        while self._estimate_tokens() > target_tokens:
            if self._trim_old_tool_outputs():
                changed = True
                continue
            if self._default_keep_last_tools() > 2 and self._trim_old_tool_outputs(keep_last=2):
                changed = True
                continue
            if self._drop_oldest_turn():
                changed = True
                continue
            if self._trim_old_tool_outputs(keep_last=1):
                changed = True
                continue
            break
        return changed

    def _complete_fitting(self, tools_schema, on_th, on_ct, err, extra: Optional[List[Dict[str, Any]]] = None):
        """One model call that fits the context window: compact before sending when near the limit, and once more
        (harder) if the server still says the prompt is too long."""
        extra = extra or []
        color = _use_color(err)
        if self.context_window:
            budget = int(self.context_window * 0.70)
            if self._estimate_tokens(self._msg_chars(extra)) > budget and self._compact(budget):
                err.write(_c(DIM, "  [context nearly full: shortened older tool output to make room]\n", color))
                err.flush()
        attempts = 0
        while True:
            try:
                msgs = self.messages + extra
                call_kw: Dict[str, Any] = {
                    "messages": msgs,
                    "tools": tools_schema,
                    "effort": self.effort,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "on_thinking": on_th,
                    "on_content": on_ct,
                }
                if self.top_p is not None:
                    call_kw["top_p"] = self.top_p
                res = self.client.stream_chat_completion(**call_kw)
                st_info = res.get("stats") or {}
                usage_info = res.get("usage") or {}
                pt = int(st_info.get("prompt_tokens") or usage_info.get("prompt_tokens") or 0)
                ct_tok = int(st_info.get("completion_tokens") or usage_info.get("completion_tokens") or 0)
                ptd_info = usage_info.get("prompt_tokens_details") if isinstance(usage_info, dict) else None
                cached_tok = int(st_info.get("cached_tokens") or (ptd_info.get("cached_tokens") if isinstance(ptd_info, dict) else 0) or 0)
                tps_val = float(st_info.get("decode_tok_s") or 0.0)
                if tps_val <= 0.0 and ct_tok >= 2:
                    tot_s = float(res.get("total_s") or 0.0)
                    ttft_v = float(res.get("ttft_s") or 0.0)
                    dec_s = max(0.0, tot_s - ttft_v) if tot_s > ttft_v else tot_s
                    if dec_s >= 0.05:
                        tps_val = ct_tok / dec_s
                self._model_calls += 1
                self._total_prompt_tokens += pt
                self._total_cached_tokens += cached_tok
                self._total_completion_tokens += ct_tok
                if tps_val > 0:
                    self._last_decode_tps = round(tps_val, 1)
                    self._tps_samples.append(tps_val)
                if pt > 0:
                    self._last_prompt_tokens = pt
                    self._last_prompt_chars = self._msg_chars(msgs)
                    self._last_cached_tokens = cached_tok
                return res
            except RuntimeError as exc:
                msg = str(exc)
                low_msg = msg.lower()
                is_ctx_err = (
                    "context window" in low_msg
                    or "context_length" in low_msg
                    or "maximum context length" in low_msg
                )
                is_gpu_oom = (
                    "not enough free gpu memory" in low_msg
                    or "out of memory" in low_msg
                    or "alloc_failed" in low_msg
                )
                if not (is_ctx_err or is_gpu_oom):
                    raise
                attempts += 1
                m = re.search(r"length (\d+) exceeds (?:active )?context window (\d+)", msg)
                if m:
                    self.context_window = int(m.group(2))
                    self._last_prompt_tokens = int(m.group(1))
                    self._last_prompt_chars = self._msg_chars(self.messages + extra)
                m_gpu = re.search(r"read a ([\d,]+)-token prompt", msg)
                if is_gpu_oom and m_gpu:
                    fail_tok = int(m_gpu.group(1).replace(",", ""))
                    self._last_prompt_tokens = fail_tok
                    self._last_prompt_chars = self._msg_chars(self.messages + extra)
                    # Learn the GPU's effective prefill ceiling so subsequent turns proactively compact before OOM.
                    learned_cap = max(4096, int(fail_tok * 0.85))
                    if not self.context_window or learned_cap < self.context_window:
                        self.context_window = learned_cap
                base_cap = self.context_window or 32768
                target = int(base_cap * ((0.65 if is_gpu_oom else 0.6) if attempts == 1 else 0.4))
                if attempts > 3 or not (self._compact(target) or self._trim_old_tool_outputs()
                                        or self._drop_oldest_turn() or self._trim_old_tool_outputs(keep_last=1)):
                    if is_gpu_oom:
                        raise RuntimeError(
                            "Not enough free GPU memory for this conversation even after compacting. "
                            "Try /compact, /clear, or restart with `--low-vram --ctx 24k`."
                        ) from None
                    raise RuntimeError(
                        "The conversation no longer fits in the model's context window. Type /clear to start over, "
                        "or restart the server with a larger --ctx."
                    ) from None
                note = (
                    "  [GPU memory tight: shortened older messages and retried]\n"
                    if is_gpu_oom
                    else "  [context full: shortened older messages and retried]\n"
                )
                err.write(_c(DIM, note, color))
                err.flush()

    def _repair_history(self) -> None:
        """After an interrupt, give every pending tool call a result so the history stays valid."""
        answered = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}
        fixed: List[Dict[str, Any]] = []
        for m in self.messages:
            fixed.append(m)
            if m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    if tc.get("id") not in answered:
                        fixed.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id"),
                            "name": (tc.get("function") or {}).get("name", ""),
                            "content": json.dumps({"error": "interrupted by the user"}),
                        })
                        answered.add(tc.get("id"))
        self.messages = fixed

    def run_turn(
        self,
        user_text: str,
        *,
        interactive: bool = False,
        out_stream=None,
        err_stream=None,
        extra_images: Optional[List[Tuple[Dict[str, Any], str]]] = None,
    ) -> Dict[str, Any]:
        if (
            self.auto_compact_pct is not None
            and 50.0 <= self.auto_compact_pct <= 98.0
            and self.context_window
            and len(self.messages) > 3
        ):
            pct_pre = self.context_stats().get("percent_used")
            if pct_pre is not None and pct_pre >= self.auto_compact_pct:
                o_ac = out_stream or sys.stdout
                e_ac = err_stream or sys.stderr
                if interactive:
                    o_ac.write(
                        _c(
                            DIM,
                            f"  [auto-compact: context at {int(round(pct_pre))}% (>= {int(round(self.auto_compact_pct))}%) — compacting…]\n",
                            _use_color(o_ac),
                        )
                    )
                    o_ac.flush()
                res_ac = self.compact_with_model(err_stream=e_ac)
                if interactive and res_ac.get("compacted"):
                    o_ac.write(
                        _c(
                            GREEN,
                            f"  ✓ Auto-compacted ({res_ac['mode']}): ~{res_ac['before_tokens']:,} -> ~{res_ac['after_tokens']:,} tokens.\n",
                            _use_color(o_ac),
                        )
                    )
                    o_ac.flush()
        expanded_text, attached, img_blocks = expand_mentions(user_text, self.cwd)
        queued = list(self._pending_images)
        self._pending_images.clear()
        if extra_images:
            queued.extend(extra_images)
        for blk, lbl in queued:
            img_blocks.append(blk)
            attached.append(lbl)
        if attached and interactive:
            o = out_stream or sys.stdout
            o.write(_c(DIM, f"  📎 attached {', '.join(attached)}\n", _use_color(o)))
            o.flush()
        n_before = len(self.messages)
        if img_blocks:
            user_content: Any = [{"type": "text", "text": expanded_text}, *img_blocks]
        else:
            user_content = expanded_text
        self.messages.append({"role": "user", "content": user_content})
        try:
            return self._run_turn(
                interactive=interactive,
                out_stream=out_stream,
                err_stream=err_stream,
                msg_start=n_before,
                raw_prompt=user_text,
            )
        except KeyboardInterrupt:
            self._close_interrupted_turn(n_before)
            raise
        except Exception as exc:
            turn = self.messages[n_before + 1:]
            if not any(m.get("role") == "tool" for m in turn):
                # Failed before anything ran (server error, lost connection): drop it so a retry starts clean.
                del self.messages[n_before:]
            else:
                # Tools already ran and may have changed files: keep what happened, close the turn.
                self._repair_history()
                self.messages.append({"role": "assistant", "content": f"(Stopped by an error before finishing: {exc})"})
            raise

    def _run_turn(
        self,
        *,
        interactive: bool,
        out_stream,
        err_stream,
        msg_start: Optional[int] = None,
        raw_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        out = out_stream or sys.stdout
        err = err_stream or sys.stderr
        color = _use_color(out)
        tools_schema = self._active_tool_schemas()
        used_tools: List[str] = []
        last_res: Dict[str, Any] = {}
        repeats: Dict[str, int] = {}  # (call, result) -> times seen this turn
        turn_changes: List[Dict[str, Any]] = []
        wrap_up: Optional[str] = None  # set when the turn must end: the reason, sent to the model with a last call
        start_idx = msg_start if msg_start is not None else max(1, len(self.messages) - 1)

        try:
            return self._run_turn_loop(
                out=out,
                err=err,
                color=color,
                interactive=interactive,
                tools_schema=tools_schema,
                used_tools=used_tools,
                last_res=last_res,
                repeats=repeats,
                turn_changes=turn_changes,
                wrap_up=wrap_up,
            )
        finally:
            if turn_changes:
                self._push_undo(turn_changes)
            if len(self.messages) > start_idx:
                self._turn_history.append({
                    "msg_start": start_idx,
                    "changes": turn_changes,
                    "prompt": raw_prompt,
                })

    @staticmethod
    def _undo_entry_bytes(changes: Sequence[Dict[str, Any]]) -> int:
        total = 0
        for ch in changes:
            for k in ("before_bytes", "dst_bytes"):
                b = ch.get(k)
                if isinstance(b, (bytes, bytearray)):
                    total += len(b)
        return total

    def _push_undo(self, turn_changes: List[Dict[str, Any]]) -> None:
        """Append an undo checkpoint while keeping in-memory snapshots bounded."""
        self._undo_stack.append(turn_changes)
        total_bytes = sum(self._undo_entry_bytes(c) for c in self._undo_stack)
        while len(self._undo_stack) > 1 and (
            len(self._undo_stack) > MAX_UNDO_TURNS or total_bytes > MAX_UNDO_TOTAL_BYTES
        ):
            evicted = self._undo_stack.pop(0)
            total_bytes -= self._undo_entry_bytes(evicted)
            for entry in self._turn_history:
                if entry.get("changes") is evicted:
                    entry["changes"] = []

    def _step_pacing_note(self, step: int, turn_changes: Sequence[Dict[str, Any]]) -> Optional[str]:
        """Return an ephemeral pacing nudge when a turn burns through most of its tool budget."""
        if not self.tools_enabled or self.plan_mode or self.max_steps < 6:
            return None
        mid_step = max(4, int(self.max_steps * 0.6))
        late_step = max(mid_step + 1, int(self.max_steps * 0.85))
        rem = self.max_steps - step
        if rem <= 0:
            return None
        if step == mid_step and not turn_changes:
            return (
                f"[Collider: step {step}/{self.max_steps} ({rem} tool steps left) and no file edits have been made yet. "
                "Wrap up exploration and begin implementing and verifying now.]"
            )
        if step == late_step:
            return (
                f"[Collider: step {step}/{self.max_steps} — only {rem} tool steps left before summary wrap-up. "
                "Finish edits and run verification now.]"
            )
        return None

    def _run_turn_loop(
        self,
        *,
        out,
        err,
        color: bool,
        interactive: bool,
        tools_schema,
        used_tools: List[str],
        last_res: Dict[str, Any],
        repeats: Dict[str, int],
        turn_changes: List[Dict[str, Any]],
        wrap_up: Optional[str],
    ) -> Dict[str, Any]:
        self._hit_step_limit = False
        consecutive_terminal_errors = 0
        low_ram_warned = False
        for step in range(self.max_steps + 1):
            if self.voice is not None and self.voice.is_interrupted():
                raise KeyboardInterrupt
            if self.tools_enabled and self.registry is not None:
                self.registry.refresh()
                tools_schema = self._active_tool_schemas()
            if step == self.max_steps and wrap_up is None:
                self._hit_step_limit = True
                wrap_up = (f"[Collider: this turn has used its limit of {self.max_steps} tool steps. Do not call any "
                           "more tools. Tell the user what you did, what you found, and what is left to do.]")
                err.write(_c(YELLOW, f"  [reached the limit of {self.max_steps} tool steps; asking for a summary]\n", _use_color(err)))
                err.flush()
            in_think = False
            started_content = False
            last_char = "\n"
            held: List[str] = []
            holding = True

            if interactive and step == 0:
                if color and self.theme.banner_stops and self.theme.framed_prompt:
                    hdr = gradient_text(f"⚡ {self.client.model}", self.theme.banner_stops, color=True, bold=True)
                else:
                    hdr = self.theme.style(self.theme.accent, f"⚡ {self.client.model}", color)
                out.write(f"\n{hdr}\n")
                out.flush()

            th_out = out if interactive else err
            th_color = _use_color(th_out)
            th_state = {"at_line_start": True, "t0": 0.0, "chars": 0}
            md = MarkdownStreamer(
                lambda s: out.write(s),
                enabled=bool(interactive and color and not self.raw_output),
                theme=self.theme,
            )
            spinner = _Spinner(
                out,
                enabled=bool(interactive and color),
                label="Thinking…" if self.effort != "none" else "Waiting…",
                theme=self.theme,
            )

            def on_th(chunk: str):
                nonlocal in_think
                if self.voice is not None and self.voice.is_interrupted():
                    raise KeyboardInterrupt
                if not chunk:
                    return
                spinner.stop()
                if not self.show_thinking:
                    return
                if not in_think:
                    chunk = chunk.lstrip("\n")
                    if not chunk:
                        return
                    th_out.write(_c(DIM, f"  {THINK_BAR} thinking…", th_color) + "\n")
                    in_think = True
                    th_state.update(at_line_start=True, t0=time.perf_counter(), chars=0)
                th_state["chars"] += len(chunk)
                parts = chunk.split("\n")
                for i, piece in enumerate(parts):
                    if i > 0:
                        th_out.write("\n")
                        th_state["at_line_start"] = True
                    if piece:
                        if th_state["at_line_start"]:
                            th_out.write(_c(DIM, f"  {THINK_BAR} ", th_color))
                            th_state["at_line_start"] = False
                        th_out.write(_c(DIM, piece, th_color))
                th_out.flush()

            def end_thinking():
                nonlocal in_think
                if not in_think:
                    return
                in_think = False
                if not th_state["at_line_start"]:
                    th_out.write("\n")
                secs = time.perf_counter() - th_state["t0"]
                th_out.write(_c(DIM, f"  {THINK_END} thought for {secs:.1f}s", th_color) + "\n\n")
                th_out.flush()

            def write_content(chunk: str):
                nonlocal started_content, last_char
                if self.voice is not None and self.voice.is_interrupted():
                    raise KeyboardInterrupt
                if not chunk:
                    return
                spinner.stop()
                end_thinking()
                started_content = True
                md.feed(chunk)
                last_char = chunk[-1]
                out.flush()
                if self.voice is not None and self.voice.active:
                    self.voice.feed_text(chunk)

            def on_ct(chunk: str):
                nonlocal holding
                if chunk:
                    spinner.stop()
                if holding:
                    held.append(chunk)
                    if _toolish_prefix_state("".join(held)) == "release":
                        holding = False
                        write_content("".join(held))
                        held.clear()
                    return
                write_content(chunk)

            extra_msgs: List[Dict[str, Any]] = []
            if self.voice is not None and self.voice.active and step == 0:
                extra_msgs.append({"role": "system", "content": VOICE_STYLE_INSTRUCTION})
            if self.plan_mode and step == 0:
                extra_msgs.append(
                    {
                        "role": "system",
                        "content": (
                            "[PLAN MODE ACTIVE — READ-ONLY] Explore the codebase using read-only tools only. "
                            "Do NOT edit files or run shell commands. Present a clear, concrete step-by-step plan "
                            "and wait for the user to exit Plan Mode (/go or /plan off) before making changes."
                        ),
                    }
                )
            if wrap_up:
                extra_msgs.append({"role": "user", "content": wrap_up})
            else:
                pace_note = self._step_pacing_note(step, turn_changes)
                if pace_note:
                    extra_msgs.append({"role": "user", "content": pace_note})
            extra = extra_msgs or None
            spinner.start()
            try:
                res = self._complete_fitting(tools_schema, on_th, on_ct, err, extra=extra)
            finally:
                spinner.stop()
            last_res = res
            tcs = [tc for tc in (res.get("tool_calls") or []) if isinstance(tc, dict)]
            if res.get("stuck"):
                st = res["stuck"]
                detail = st.get("detail") if isinstance(st, dict) else None
                err.write(_c(YELLOW, f"  [the server stopped a repeating tool loop{': ' + str(detail) if detail else ''}]\n", _use_color(err)))
                err.flush()
            content = res.get("content") or ""
            if wrap_up and tcs:
                tcs = []  # the turn is over: tool calls after the wrap-up note are not run
                if not content.strip():
                    res = dict(res, content="")
                    write_content(_c(YELLOW, "[Collider stopped this turn: the model kept asking for tools after it was "
                                             "told to answer. Ask again, or rephrase the task.]", color))
            if res.get("finish_reason") == "length" and tcs:
                # a call the token limit cut off has unfinished arguments: never run it (a guess at the missing part
                # could act on the wrong thing)
                def _whole(tc: Dict[str, Any]) -> bool:
                    try:
                        json.loads((tc.get("function") or {}).get("arguments") or "")
                        return True
                    except (TypeError, ValueError):
                        return False
                cut = [tc for tc in tcs if not _whole(tc)]
                if cut:
                    tcs = [tc for tc in tcs if _whole(tc)]
                    names = ", ".join(str((tc.get("function") or {}).get("name", "")) for tc in cut)
                    write_content(_c(YELLOW, f"[The token limit cut off a tool call ({names}); it was not run.]", color))
            text_calls: List[Dict[str, Any]] = []

            if holding and content:
                # The whole answer looked like the start of a tool call: decide now.
                known = set(self.registry.names()) if self.tools_enabled else None
                text_calls = extract_text_tool_calls(content, known) if not tcs and not wrap_up else []
                if not text_calls:
                    write_content(content)
                elif self.tools_enabled:
                    tcs = [
                        {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function", "function": c}
                        for c in text_calls
                    ]
                    content = ""
                else:
                    names = ", ".join(c["name"] for c in text_calls)
                    note = (
                        f"[The model tried to use a tool ({names}), but tools are off in chat mode. "
                        "Run `collider` for agent mode with tools.]"
                    )
                    write_content(_c(YELLOW, note, color))

            end_thinking()
            md.flush()
            out.flush()
            if self.voice is not None and self.voice.active:
                self.voice.flush_text()

            if tcs and self.tools_enabled:
                if started_content and last_char != "\n":
                    out.write("\n")
                # ids must be unique across the whole conversation (some servers reuse "call_0" every step)
                seen_ids = {
                    tc0.get("id") for m in self.messages if m.get("role") == "assistant" for tc0 in (m.get("tool_calls") or [])
                }
                for i, tc in enumerate(tcs):
                    tid = tc.get("id")
                    if not tid or tid in seen_ids:
                        tc["id"] = f"call_{uuid.uuid4().hex[:12]}"
                    seen_ids.add(tc["id"])
                    tc.setdefault("type", "function")
                    fn = tc.setdefault("function", {})
                    fn.setdefault("name", "")
                    if not isinstance(fn.get("arguments"), str):
                        fn["arguments"] = json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
                assistant_msg: Dict[str, Any] = {"role": "assistant", "content": content if content else None, "tool_calls": tcs}
                self.messages.append(assistant_msg)
                t_stream = out if interactive else err
                t_color = _use_color(t_stream)

                def _record_tool_result(
                    tc_obj: Dict[str, Any],
                    fn_name: str,
                    fn_args: Any,
                    tool_out: str,
                    ms: float,
                    outside: List[str],
                    snap: Optional[Dict[str, Any]],
                    skip_diff: bool = False,
                ) -> None:
                    nonlocal wrap_up, consecutive_terminal_errors
                    self._tool_counts[fn_name] = self._tool_counts.get(fn_name, 0) + 1
                    is_err = tool_out.startswith('{"error"')
                    term_failed = _terminal_output_failed(tool_out) if fn_name == "terminal" else False
                    if fn_name == "terminal":
                        if term_failed:
                            consecutive_terminal_errors += 1
                        else:
                            consecutive_terminal_errors = 0
                    elif fn_name in ("edit_file", "write_file") and not is_err:
                        consecutive_terminal_errors = 0
                    img_payload = _tool_image_message_content(tool_out) if (not is_err and fn_name == "view_image") else None
                    if img_payload is not None:
                        note = f"  ({img_payload[1]}, {ms:.0f}ms)\n"
                    else:
                        note = f"  ({len(tool_out)} chars, {ms:.0f}ms{', error' if is_err else ''})\n"
                    t_stream.write(_c(DIM, note, t_color))
                    if outside and is_err and tool_out.startswith('{"error": "not allowed'):
                        t_stream.write(_c(YELLOW, f"    blocked: {', '.join(outside)} is outside the workspace\n", t_color))
                    if not is_err and snap is not None:
                        diff_txt = self._record_and_format_diff(snap, turn_changes, color=t_color)
                        if diff_txt and interactive and not skip_diff:
                            t_stream.write(diff_txt)
                    if not is_err and fn_name == "update_tasks" and interactive and self.tasks:
                        t_stream.write(self.format_tasks(color=t_color) + "\n")
                    if self.hook_runner is not None and self.hook_runner.active:
                        try:
                            parsed_h = json.loads(fn_args) if isinstance(fn_args, str) and fn_args.strip() else (fn_args if isinstance(fn_args, dict) else {})
                        except Exception:
                            parsed_h = {}
                        post_notes = self.hook_runner.run_post_tool(
                            fn_name,
                            parsed_h if isinstance(parsed_h, dict) else {},
                            tool_out,
                            is_error=is_err,
                            cwd=self.cwd,
                        )
                        for pnote in post_notes:
                            tool_out = tool_out + "\n" + pnote
                            if interactive:
                                t_stream.write(_c(DIM, f"    {pnote}\n", t_color))
                    t_stream.flush()
                    key = _call_key(fn_name, fn_args) + "\x00" + str(hash(tool_out))
                    repeats[key] = repeats.get(key, 0) + 1
                    if repeats[key] >= LOOP_STOP_AT and wrap_up is None:
                        wrap_up = ("[Collider: you have made the same tool call with the same result "
                                   f"{repeats[key]} times. Do not call any more tools. Give the user your answer with "
                                   "what you have, and say plainly what you could not finish.]")
                        t_stream.write(_c(YELLOW, f"  [{fn_name} returned the same result {repeats[key]} times: "
                                                  "stopping tool use for this turn]\n", t_color))
                        t_stream.flush()
                    elif repeats[key] >= LOOP_WARN_AT:
                        tool_out += (f"\n[Collider: this exact call has returned this exact result {repeats[key]} times "
                                     "in this turn. Repeating it will not change anything. Try something different, or "
                                     "answer with what you have.]")
                    elif fn_name == "terminal" and term_failed and consecutive_terminal_errors >= 3 and consecutive_terminal_errors % 3 == 0:
                        tool_out += (
                            f"\n[Collider: {consecutive_terminal_errors} consecutive terminal commands failed without an edit. "
                            "Read the exact failing source/traceback or batch diagnostics into one command instead of probing step-by-step.]"
                        )
                    msg_content: Any = tool_out
                    if img_payload is not None:
                        parts_out = list(img_payload[0])
                        if repeats[key] >= LOOP_WARN_AT:
                            parts_out.append({
                                "type": "text",
                                "text": (
                                    f"[Collider: this exact call has returned this exact result {repeats[key]} times "
                                    "in this turn. Repeating it will not change anything. Try something different, or "
                                    "answer with what you have.]"
                                ),
                            })
                        msg_content = parts_out
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_obj.get("id"),
                            "name": fn_name,
                            "content": msg_content,
                        }
                    )

                idx_tc = 0
                while idx_tc < len(tcs):
                    # Batch consecutive read-only tool calls to run in parallel.
                    batch: List[Tuple[Dict[str, Any], str, Any]] = []
                    while idx_tc < len(tcs):
                        tc = tcs[idx_tc]
                        fn = tc.get("function") or {}
                        fn_name = str(fn.get("name", ""))
                        fn_args = fn.get("arguments", "{}")
                        if self._is_parallel_safe(fn_name, fn_args):
                            batch.append((tc, fn_name, fn_args))
                            idx_tc += 1
                        else:
                            break

                    if len(batch) >= 2:
                        for _, fn_name, _ in batch:
                            used_tools.append(fn_name)

                        def _run_ro(item: Tuple[Dict[str, Any], str, Any]) -> Tuple[str, float]:
                            _, nm, ag = item
                            t0 = time.perf_counter()
                            res_out = self.registry.execute(nm, ag, self.cwd)
                            return res_out, (time.perf_counter() - t0) * 1000.0

                        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(batch), 8)) as pool:
                            futs = [pool.submit(_run_ro, item) for item in batch]
                            try:
                                results = [f.result() for f in futs]
                            except KeyboardInterrupt:
                                for f in futs:
                                    f.cancel()
                                t_stream.write(_c(YELLOW, "  [stopped]\n", t_color))
                                t_stream.flush()
                                raise
                        for (tc, fn_name, fn_args), (tool_out, ms) in zip(batch, results):
                            summary = _summarize_tool_call(fn_name, fn_args)
                            t_stream.write(_c(DIM, f"  ⚙ {summary}", t_color))
                            _record_tool_result(tc, fn_name, fn_args, tool_out, ms, [], None)
                        continue

                    if len(batch) == 1:
                        single_list = batch
                    else:
                        tc = tcs[idx_tc]
                        fn = tc.get("function") or {}
                        single_list = [(tc, str(fn.get("name", "")), fn.get("arguments", "{}"))]
                        idx_tc += 1

                    for tc, fn_name, fn_args in single_list:
                        used_tools.append(fn_name)
                        summary = _summarize_tool_call(fn_name, fn_args)
                        t_stream.write(_c(DIM, f"  ⚙ {summary}", t_color))
                        t_stream.flush()
                        if fn_name == "terminal" and not low_ram_warned:
                            try:
                                _parsed_cmd = json.loads(fn_args) if isinstance(fn_args, str) and fn_args.strip() else (fn_args if isinstance(fn_args, dict) else {})
                                _cmd_str = str(_parsed_cmd.get("command") or "") if isinstance(_parsed_cmd, dict) else ""
                            except Exception:
                                _cmd_str = ""
                            if _cmd_str and _HEAVY_RAM_CMD_RE.search(_cmd_str):
                                _avail = _available_ram_gib()
                                if _avail is not None and _avail < 1.0:
                                    low_ram_warned = True
                                    t_stream.write(
                                        _c(
                                            YELLOW,
                                            f"\n  [low RAM: {_avail:.2f} GiB free — heavy browser/test commands may swap; consider a disk-residency profile like /profile qwen4-lite]",
                                            t_color,
                                        )
                                    )
                                    t_stream.flush()
                        t0 = time.perf_counter()
                        outside = self._outside_paths(fn_name, fn_args)
                        snap: Optional[Dict[str, Any]] = None
                        pre_diff_shown = False

                        def _maybe_show_pre_diff() -> None:
                            nonlocal pre_diff_shown
                            if pre_diff_shown or not interactive or not self.show_diff or fn_name not in ("edit_file", "write_file"):
                                return
                            try:
                                parsed_a = json.loads(fn_args) if isinstance(fn_args, str) and fn_args.strip() else (fn_args if isinstance(fn_args, dict) else {})
                            except Exception:
                                parsed_a = {}
                            if not isinstance(parsed_a, dict):
                                return
                            lbl_p, bef, aft = preview_edit_file(parsed_a, self.cwd)
                            if lbl_p is not None and bef != aft:
                                diff_pre = format_unified_diff(lbl_p, bef, aft, color=t_color, theme=self.theme)
                                if diff_pre:
                                    t_stream.write("\n" + diff_pre)
                                    t_stream.flush()
                                    pre_diff_shown = True

                        try:
                            spec_cur = self.registry.get(fn_name) if self.registry is not None else None
                            pre_hook_ok, pre_hook_msg = True, ""
                            if self.hook_runner is not None and self.hook_runner.active:
                                try:
                                    parsed_pre = json.loads(fn_args) if isinstance(fn_args, str) and fn_args.strip() else (fn_args if isinstance(fn_args, dict) else {})
                                except Exception:
                                    parsed_pre = {}
                                pre_hook_ok, pre_hook_msg = self.hook_runner.run_pre_tool(
                                    fn_name,
                                    parsed_pre if isinstance(parsed_pre, dict) else {},
                                    self.cwd,
                                )
                            if self.plan_mode and (spec_cur is None or not spec_cur.read_only):
                                tool_out = json.dumps(
                                    {
                                        "error": f"blocked: Plan Mode is active (read-only); {fn_name!r} is disabled. "
                                                 "Present your plan and wait for the user to run /go or /plan off."
                                    }
                                )
                            elif not pre_hook_ok:
                                tool_out = json.dumps({"error": f"blocked by pre_tool hook: {pre_hook_msg}"}, ensure_ascii=False)
                            elif outside:
                                _maybe_show_pre_diff()
                                if not self._allowed_outside(fn_name, outside):
                                    tool_out = json.dumps({"error": f"not allowed: {', '.join(outside)} is outside the workspace "
                                                                    f"{self.cwd}. Change files inside it, or ask the user to run "
                                                                    "Collider with --allow-outside-workspace."})
                                else:
                                    snap = self._snapshot_before_write(fn_name, fn_args)
                                    tool_out = self.registry.execute(fn_name, fn_args, self.cwd)
                            else:
                                approval_reason = self._approval_reason(fn_name, fn_args)
                                if approval_reason:
                                    _maybe_show_pre_diff()
                                if approval_reason and not self._confirm_approval(
                                    approval_reason, approval_prefix_key(fn_name, fn_args)
                                ):
                                    tool_out = json.dumps({
                                        "error": f"not allowed by --approval {self.approval}: {approval_reason}. "
                                                 "Ask the user to approve or run with --approval workspace."
                                    })
                                else:
                                    snap = self._snapshot_before_write(fn_name, fn_args)
                                    tail_preview = None
                                    tool_shimmer = _ToolShimmer(
                                        t_stream,
                                        summary,
                                        enabled=bool(interactive and t_color and not pre_diff_shown),
                                        theme=self.theme,
                                    )
                                    if fn_name == "terminal" and interactive and t_color and self.registry is not None:
                                        tail_preview = _ShellTailPreview(
                                            t_stream,
                                            _c(DIM, f"  ⚙ {summary}", t_color),
                                            enabled=True,
                                        )

                                        def _on_shell_line(ln: str) -> None:
                                            tool_shimmer.stop()
                                            tail_preview.push(ln)

                                        self.registry.set_shell_output_callback(_on_shell_line)
                                    tool_shimmer.start()
                                    try:
                                        tool_out = self.registry.execute(fn_name, fn_args, self.cwd)
                                    finally:
                                        tool_shimmer.stop()
                                        if tail_preview is not None and self.registry is not None:
                                            self.registry.set_shell_output_callback(None)
                                            tail_preview.clear()
                        except KeyboardInterrupt:
                            t_stream.write(_c(YELLOW, "  [stopped]\n", t_color))
                            t_stream.flush()
                            raise
                        ms = (time.perf_counter() - t0) * 1000.0
                        _record_tool_result(tc, fn_name, fn_args, tool_out, ms, outside, snap, skip_diff=pre_diff_shown)
                continue

            if tcs and not self.tools_enabled:
                names = ", ".join(str((tc.get("function") or {}).get("name", "")) for tc in tcs)
                write_content(_c(YELLOW, f"[The model asked for tools ({names}), but tools are off in this mode.]", color))
                content = content or ""

            if res.get("finish_reason") == "length":
                st = res.get("stats") or {}
                used = int(st.get("prompt_tokens") or 0) + int(st.get("completion_tokens") or 0)
                if self.context_window and used >= self.context_window - 64:
                    note = (f"[Stopped: the context window ({self.context_window} tokens) is full. Older messages will be "
                            "shortened on the next message; /clear starts over.]")
                else:
                    note = f"[Stopped at the {self.max_tokens}-token limit; raise it with --max-tokens.]"
                write_content(("\n" if started_content and last_char != "\n" else "") + _c(YELLOW, note, color))
            md.flush()
            if started_content and last_char != "\n":
                out.write("\n")
            if interactive or os.environ.get("COLLIDER_SHOW_STATS") == "1":
                out.write(_format_stats_line(res, color) + "\n")
                if interactive and self.context_window:
                    pct_now = self.context_stats().get("percent_used")
                    if pct_now is not None and pct_now >= 85.0:
                        out.write(
                            _c(
                                YELLOW,
                                f"  [context at {int(round(pct_now))}% — run /compact soon to keep earlier reads intact]\n",
                                color,
                            )
                        )
            out.flush()
            self.messages.append({"role": "assistant", "content": content})
            return {"ok": True, "content": content, "tools": used_tools, "steps": step + 1, "response": res}

        # Not reached: the last step always ends the turn (tool calls after the wrap-up note are not run).
        self.messages.append({"role": "assistant", "content": last_res.get("content", "") or ""})
        return {"ok": True, "content": last_res.get("content", ""), "tools": used_tools, "steps": self.max_steps, "response": last_res}


def parse_bench_args(
    raw: str,
    available_profiles: Sequence[str],
) -> Tuple[List[str], Optional[str], str, Optional[str]]:
    """Parse `/bench <p1> <p2> [...] [--out <path>] [-- <prompt>]` arguments.

    Returns `(targets, out_path, prompt_text, error_msg)`.
    """
    avail_set = set(available_profiles or [])
    s = (raw or "").strip()
    if not s:
        return [], None, "", "empty"
    tokens = s.split()
    targets: List[str] = []
    out_path: Optional[str] = None
    prompt_start_idx: Optional[int] = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--":
            prompt_start_idx = i + 1
            break
        if tok in ("--out", "-o"):
            if i + 1 >= len(tokens):
                return [], None, "", "Missing path after --out"
            out_path = tokens[i + 1]
            i += 2
            continue
        if tok.startswith("--out="):
            out_path = tok.split("=", 1)[1].strip() or None
            if not out_path:
                return [], None, "", "Missing path after --out="
            i += 1
            continue
        if tok in avail_set:
            if tok not in targets:
                targets.append(tok)
            i += 1
            continue
        if not targets:
            return [], None, "", f"Unknown profile {tok!r}"
        prompt_start_idx = i
        break
    prompt_text = " ".join(tokens[prompt_start_idx:]).strip() if prompt_start_idx is not None else ""
    if not targets:
        return [], out_path, prompt_text, "Specify at least one configured profile"
    return targets, out_path, prompt_text, None


def format_bench_table(rows: Sequence[Dict[str, Any]]) -> str:
    """Format a compact aligned side-by-side comparison table for `/bench` results."""
    headers = ("Profile", "Model", "Status", "TTFT", "Speed", "Total", "In/Out", "VRAM", "RAM Free")
    table_rows: List[Tuple[str, ...]] = []
    for r in rows:
        ttft_s = f"{r['ttft_s']:.1f}s" if r.get("ttft_s") is not None else "-"
        tps_s = f"{r['decode_tok_s']:.1f} tok/s" if (r.get("decode_tok_s") or 0) > 0 else "-"
        tot_s = f"{r['total_s']:.1f}s" if r.get("total_s") is not None else "-"
        pt = r.get("prompt_tokens")
        ct = r.get("completion_tokens")
        tok_s = f"{pt or 0}/{ct or 0}" if (pt is not None or ct is not None) else "-"
        vram_m = r.get("vram_mib")
        vram_s = f"{vram_m / 1024.0:.2f} GiB" if vram_m is not None else "-"
        ram_f = r.get("ram_avail_gib")
        ram_s = f"{ram_f:.2f} GiB" if ram_f is not None else "-"
        table_rows.append(
            (
                str(r.get("profile") or ""),
                str(r.get("model") or "")[:24],
                str(r.get("status") or "ok"),
                ttft_s,
                tps_s,
                tot_s,
                tok_s,
                vram_s,
                ram_s,
            )
        )
    widths = [max(len(headers[c]), *(len(tr[c]) for tr in table_rows)) for c in range(len(headers))] if table_rows else [len(h) for h in headers]

    def _fmt_row(cols: Tuple[str, ...]) -> str:
        return "  ".join(cols[c].ljust(widths[c]) if c < 3 else cols[c].rjust(widths[c]) for c in range(len(cols)))

    sep = "  ".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep]
    for tr in table_rows:
        lines.append(_fmt_row(tr))
    return "\n".join(lines)


def format_bench_report(
    rows: Sequence[Dict[str, Any]],
    prompt_text: str,
    *,
    as_json: bool = False,
) -> str:
    """Render full `/bench` results as JSON or Markdown (summary table + per-model responses)."""
    if as_json:
        return json.dumps({"prompt": prompt_text, "results": list(rows)}, indent=2, ensure_ascii=False) + "\n"
    md_lines = [
        "# Collider Model Benchmark",
        "",
        "## Summary",
        "",
        "| Profile | Model | Status | TTFT | Speed | Total | In/Out | VRAM | RAM Free |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ttft_s = f"{r['ttft_s']:.1f}s" if r.get("ttft_s") is not None else "-"
        tps_s = f"{r['decode_tok_s']:.1f} tok/s" if (r.get("decode_tok_s") or 0) > 0 else "-"
        tot_s = f"{r['total_s']:.1f}s" if r.get("total_s") is not None else "-"
        tok_s = f"{r.get('prompt_tokens') or 0}/{r.get('completion_tokens') or 0}"
        vram_s = f"{r['vram_mib'] / 1024.0:.2f} GiB" if r.get("vram_mib") is not None else "-"
        ram_s = f"{r['ram_avail_gib']:.2f} GiB" if r.get("ram_avail_gib") is not None else "-"
        md_lines.append(
            f"| `{r.get('profile', '')}` | `{r.get('model', '')}` | {r.get('status', 'ok')} | "
            f"{ttft_s} | {tps_s} | {tot_s} | {tok_s} | {vram_s} | {ram_s} |"
        )
    md_lines.extend(["", "## Prompt", "", "```text", prompt_text, "```", ""])
    for r in rows:
        md_lines.append(f"## {r.get('profile', '')} ({r.get('model', '')})")
        md_lines.append("")
        if r.get("error"):
            md_lines.append(f"> Error: {r['error']}")
        else:
            md_lines.append(str(r.get("content") or "(empty response)"))
        md_lines.append("")
    return "\n".join(md_lines)


HELP_TEXT = (
    "  /voice [cmd]        Toggle full-duplex voice (on|off|pause|mute|ptt|speed|list|<name>)\n"
    "  /clear              Reset conversation history\n"
    "  /tools              List registered built-in, custom, and MCP tools\n"
    "  /effort <level>     Set reasoning effort (none, low, medium, high, xhigh)\n"
    "  /model [id]         Switch model ID or list models from the active server\n"
    "  /profile [name]     Switch backend profile (Ollama, llama.cpp, Neutrino, etc.)\n"
    "  /theme [name]       Switch color theme (cyberpunk, neon, ocean, default, mono)\n"
    "  /think [on|off]     Show or hide the model's thinking (shown by default)\n"
    "  /diff [on|off]      Show or hide colored file edit diffs (shown by default)\n"
    "  /approval <mode>    Set approval mode (workspace, edits, ask)\n"
    "  /plan [on|off|text] Toggle read-only Plan Mode (or plan a task immediately)\n"
    "  /go [note]          Exit Plan Mode and execute the agreed plan\n"
    "  /tasks [clear]      Show or clear the session's live task checklist\n"
    "  /undo [--list]      Revert file changes from the last turn (or preview checkpoints)\n"
    "  /rewind [N]         Roll back conversation history & file changes by N turns\n"
    "  /retry [effort]     Rewind the last turn and re-run it (optionally with new effort)\n"
    "  /fork [name]        Branch this conversation into a new saved session\n"
    "  /test [cmd]         Run project tests (auto-detected or test_cmd) with optional auto-fix\n"
    "  /ask <prof> [q]     Get a second opinion from another profile without switching\n"
    "  /feed-ask [note]    Send the last /ask second opinion to the primary model to act on\n"
    "  /bench <p1> <p2>    Benchmark 2+ profiles side-by-side on the same prompt (--out file)\n"
    "  /review [--staged|r] Review git diff (working tree, --staged, or against <ref>)\n"
    "  /commit             Draft a commit message from git diff and commit after confirmation\n"
    "  /ps                 List managed background processes\n"
    "  /kill <id|all>      Stop a managed background process (or all)\n"
    "  /copy [code]        Copy last assistant reply (or last code block) to clipboard\n"
    "  /paste-image [text] Attach clipboard screenshot for vision models\n"
    "  /config [set k v]   View or save defaults to ~/.config/collider/config.json\n"
    "  /context            Show token usage, context window capacity, and KV cache stats\n"
    "  /stats              Show cumulative session token, speed, and tool telemetry\n"
    "  /compact [focus]    Summarize older turns with the model to free context space\n"
    "  /save [name]        Save the current session (optionally with a name)\n"
    "  /resume <id|name>   Load a previously saved session\n"
    "  /sessions [all|search q] List or search saved sessions\n"
    "  /export [path.md]   Export this session transcript to a Markdown file\n"
    "  /status             Query server health and KV cache telemetry\n"
    "  /gpu                Show GPU VRAM, system RAM, and loaded local models\n"
    "  /unload             Unload the model from GPU / stop the local server\n"
    "  /exit               Quit Collider (also Ctrl-D, or Ctrl-C twice)"
)


def read_pasted_lines(first: str, stream=None, wait_s: float = 0.03) -> str:
    """Join lines that arrive in one burst (a multi-line paste) into one message.

    A paste reaches input() one line at a time; lines still waiting on stdin right after the first are part of it.
    """
    import select

    stream = stream or sys.stdin
    lines = [first]
    try:
        while True:
            r, _, _ = select.select([stream], [], [], wait_s)
            if not r:
                break
            nxt = stream.readline() if stream is not sys.stdin else input("")
            if nxt == "" and stream is not sys.stdin:
                break
            lines.append(nxt.rstrip("\n"))
    except (EOFError, OSError, ValueError):
        pass
    return "\n".join(lines)


def _fmt_tok_short(n: int) -> str:
    return f"{n / 1000.0:.1f}k" if n >= 1000 else str(n)


def _format_local_timestamp(iso_utc: str) -> str:
    raw = (iso_utc or "").strip()
    if not raw:
        return ""
    try:
        dt = datetime.datetime.strptime(raw, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return raw.replace("T", " ").rstrip("Z")


def _clip_block(text: str, *, max_lines: int = 6, max_chars: int = 500) -> str:
    raw_lines = [ln.rstrip() for ln in (text or "").strip().splitlines()]
    # Collapse runs of blank lines to at most one
    cleaned: List[str] = []
    for ln in raw_lines:
        if not ln and (not cleaned or not cleaned[-1]):
            continue
        cleaned.append(ln)
    if not cleaned:
        return ""
    out_lines: List[str] = []
    used = 0
    truncated = False
    for ln in cleaned:
        if len(out_lines) >= max_lines:
            truncated = True
            break
        remaining = max_chars - used
        if remaining <= 0:
            truncated = True
            break
        if len(ln) > remaining:
            out_lines.append(ln[: max(1, remaining - 1)].rstrip() + "…")
            used = max_chars
            truncated = True
            break
        out_lines.append(ln)
        used += len(ln) + 1
    if truncated and out_lines and not out_lines[-1].endswith("…"):
        out_lines.append("…")
    return "\n".join(out_lines)


def format_resume_summary(
    session: AgentSession,
    record: Dict[str, Any],
    *,
    color: bool = False,
) -> str:
    """Build a compact context + conversation recap printed when resuming a session."""
    st = session.context_stats()
    est = int(st.get("estimated_tokens") or 0)
    ctx_win = st.get("context_window")
    pct = st.get("percent_used")
    if ctx_win:
        pct_i = int(round(float(pct or 0.0)))
        ctx_str = f"~{_fmt_tok_short(est)} / {_fmt_tok_short(int(ctx_win))} ({pct_i}%)"
        ctx_warn = pct_i >= 80
    else:
        ctx_str = f"~{_fmt_tok_short(est)} tok"
        ctx_warn = False

    meta_parts = [f"ctx {ctx_str}", f"{st['messages_count']} msgs"]
    if st.get("tool_messages"):
        meta_parts.append(f"{st['tool_messages']} tool results")
    saved_ts = _format_local_timestamp(str(record.get("updated_at") or record.get("created_at") or ""))
    if saved_ts:
        meta_parts.append(f"saved {saved_ts}")
    rec_model = str(record.get("model") or "").strip()
    if rec_model and rec_model != session.client.model:
        meta_parts.append(f"was {rec_model}")

    lines: List[str] = []
    meta_line = "  " + " · ".join(meta_parts)
    if ctx_warn:
        meta_line += "  (tip: /compact)"
        lines.append(_c(YELLOW, meta_line, color))
    else:
        lines.append(_c(DIM, meta_line, color))

    user_texts = [
        _content_to_text(m.get("content")).strip()
        for m in session.messages
        if m.get("role") == "user" and _content_to_text(m.get("content")).strip()
    ]
    asst_texts = [
        _content_to_text(m.get("content")).strip()
        for m in session.messages
        if m.get("role") == "assistant" and _content_to_text(m.get("content")).strip()
    ]
    if not user_texts and not asst_texts:
        return "\n".join(lines)

    last_user = user_texts[-1] if user_texts else ""
    last_asst = asst_texts[-1] if asst_texts else ""

    # If the session ends right at a /compact summary, render the summary body itself instead of the boilerplate ack.
    compacted_hdr = "[Compacted conversation summary]"
    if last_user.startswith(compacted_hdr):
        body = last_user[len(compacted_hdr) :].strip()
        clipped = _clip_block(body, max_lines=16, max_chars=1200)
        if clipped:
            lines.append(_c(CYAN, "  Compacted summary:", color))
            for ln in clipped.splitlines():
                lines.append(_c(DIM, f"    {ln}", color))
        return "\n".join(lines)

    if len(user_texts) > 1:
        first_one = " ".join(user_texts[0].split())
        if first_one.startswith(compacted_hdr):
            lines.append(_c(DIM, "  (includes earlier compacted summary)", color))
        else:
            if len(first_one) > 110:
                first_one = first_one[:107] + "…"
            lines.append(_c(DIM, f"  Started with: {first_one}", color))

    if last_user:
        one_u = " ".join(last_user.split())
        if len(one_u) > 160:
            one_u = one_u[:157] + "…"
        lines.append(_c(DIM, f"  Last prompt:  {one_u}", color))

    if last_asst:
        clipped_a = _clip_block(last_asst, max_lines=6, max_chars=480)
        if clipped_a:
            lines.append(_c(CYAN, "  Last reply:", color))
            for ln in clipped_a.splitlines():
                lines.append(_c(DIM, f"    {ln}", color))

    return "\n".join(lines)


def _resume_completion_items(
    cwd: str,
    prefix: str = "",
    *,
    limit: int = 20,
) -> List[Tuple[str, str]]:
    """Build `/resume` completion items: current workspace first, then other workspaces tagged by folder."""
    cur_real = os.path.realpath(cwd) if cwd else ""
    local_rows = list_sessions(cwd=cwd, limit=12) if cwd else []
    all_rows = list_sessions(cwd=None, limit=max(limit, 20))
    seen_ids = set()
    merged: List[Dict[str, Any]] = []
    for r in local_rows + all_rows:
        rid = str(r.get("id") or "")
        if rid and rid in seen_ids:
            continue
        seen_ids.add(rid)
        merged.append(r)

    p_low = (prefix or "").strip().lower()
    out_items: List[Tuple[str, str]] = []
    for r in merged:
        ref = str(r.get("name") or r["id"])
        r_cwd = str(r.get("cwd") or "")
        same_ws = bool(cur_real and r_cwd and os.path.realpath(r_cwd) == cur_real)
        ws_tag = "" if same_ws else (Path(r_cwd).name or r_cwd)
        if p_low:
            if (
                p_low not in ref.lower()
                and p_low not in str(r["id"]).lower()
                and p_low not in ws_tag.lower()
            ):
                continue
        prefix_tag = f"[{ws_tag}] " if ws_tag else ""
        desc = f"{prefix_tag}{r['turns']} turns · {r['preview']}"
        out_items.append((ref, desc))
        if len(out_items) >= limit:
            break
    return out_items


def run_agent_session(
    client: ColliderClient,
    registry: Optional[ToolRegistry],
    *,
    cwd: Optional[str] = None,
    server_status: Optional[dict] = None,
    one_shot_prompt: Optional[str] = None,
    effort: str = "medium",
    temperature: float = 0.4,
    top_p: Optional[float] = None,
    max_tokens: int = 16384,
    show_thinking: bool = True,
    system_prompt: Optional[str] = None,
    project_instructions: Optional[str] = None,
    instruction_sources: Optional[List[str]] = None,
    resumed_session: Optional[Dict[str, Any]] = None,
    profiles: Optional[Dict[str, Dict[str, Any]]] = None,
    active_profile: Optional[str] = None,
    custom_commands: Optional[Dict[str, CustomCommand]] = None,
    autosave: bool = False,
    interactive: Optional[bool] = None,
    input_fn=None,
    allow_outside_workspace: bool = False,
    approval: str = "workspace",
    show_diff: bool = True,
    raw_output: bool = False,
    theme: str = "default",
    hook_runner: Optional[HookRunner] = None,
    on_unload: Optional[Callable[[ColliderClient], str]] = None,
    on_ensure_primary: Optional[Callable[[ColliderClient], Optional[dict]]] = None,
    on_profile_change: Optional[Callable[[ColliderClient, Optional[str]], None]] = None,
    strata_profile: Optional[str] = None,
    low_vram: bool = False,
    test_cmd: Optional[str] = None,
    bell_after_s: float = 15.0,
    auto_compact_pct: Optional[float] = None,
    max_steps: int = 50,
    voice_enabled: bool = False,
    voice_name: str = "af_heart",
    voice_speed: float = 1.05,
    voice_ptt: bool = False,
    voice_aec: bool = True,
    voice_wake: str = "aria",
    voice_wake_window: float = 20.0,
    voice_stt: str = "parakeet",
    voice_stt_model: str = "distil-large-v3",
) -> int:
    """Run one-shot or interactive REPL session."""
    ctx = _status_context_window(server_status)
    session = AgentSession(
        client,
        registry,
        cwd=cwd,
        effort=effort,
        temperature=temperature,
        max_tokens=max_tokens,
        show_thinking=show_thinking,
        system_prompt=system_prompt,
        project_instructions=project_instructions,
        allow_outside_workspace=allow_outside_workspace,
        approval=approval,
        show_diff=show_diff,
        raw_output=raw_output,
        theme=theme,
        hook_runner=hook_runner,
        max_steps=max_steps,
        context_window=ctx,
        session_id=(str(resumed_session["id"]) if resumed_session and resumed_session.get("id") else None),
        session_name=(resumed_session.get("name") if resumed_session else None),
        session_created_at=(resumed_session.get("created_at") if resumed_session else None),
        initial_messages=(resumed_session.get("messages") if resumed_session else None),
    )
    color = _use_color(sys.stdout)
    voice_ctrl = VoiceController(
        voice=voice_name,
        speed=voice_speed,
        ptt=voice_ptt,
        aec_enabled=voice_aec,
        wake_word=voice_wake,
        wake_window_s=voice_wake_window,
        stt_engine=voice_stt,
        stt_model=voice_stt_model,
        on_status=lambda msg: (sys.stdout.write(f"\n{_c(YELLOW, msg, color)}\n"), sys.stdout.flush()),
    )
    session.voice = voice_ctrl
    if top_p is not None:
        session.top_p = float(top_p)
    if auto_compact_pct is not None and 50.0 <= float(auto_compact_pct) <= 98.0:
        session.auto_compact_pct = float(auto_compact_pct)
    if interactive is None:
        interactive = one_shot_prompt is None and sys.stdin.isatty()
    read_line = input_fn or input
    if interactive:
        def _confirm(q: str) -> Optional[str]:
            prompt = "\n" + _c(YELLOW, "  ? ", color) + q
            try:
                if input_fn is None:
                    # Write prompt directly so GNU readline does not miscalculate ANSI/newline widths.
                    sys.stdout.write(prompt)
                    sys.stdout.flush()
                    return input("")
                return read_line(prompt)
            except EOFError:
                return "n"
            except KeyboardInterrupt:
                return None  # Ctrl-C at the question stops the turn

        session.confirm = _confirm

    if one_shot_prompt is not None:
        try:
            session.run_turn(one_shot_prompt, interactive=False)
            if session._hit_step_limit or autosave:
                try:
                    rec = session.save()
                    print(
                        _c(
                            DIM,
                            f"  [session saved: {rec['id']} — run `collider --resume {rec['id']}` to continue]",
                            _use_color(sys.stderr),
                        ),
                        file=sys.stderr,
                    )
                except OSError:
                    pass
            return 0
        except KeyboardInterrupt:
            print(file=sys.stderr)
            return 130
        except Exception as exc:
            print(f"{_c(RED, '✗', _use_color(sys.stderr))} {exc}", file=sys.stderr)
            return 1

    profs = dict(profiles or {})
    cur_profile = active_profile
    active_strata: Optional[str] = (
        str(strata_profile).strip()
        if strata_profile
        else (str((profs.get(cur_profile) or {}).get("strata_profile") or "").strip() or None)
    )
    primary_base_url = client.base_url
    active_unloaded = False
    custom_cmds = dict(custom_commands or {})
    model_cache: Dict[str, Any] = {"base_url": "", "ts": 0.0, "ids": []}

    def _custom_specs() -> List[SlashCommandSpec]:
        return [
            SlashCommandSpec(
                name=f"/{c.name}",
                args="[args]" if "$ARGUMENTS" in c.template else "",
                description=f"[{c.source}] {c.description}",
                takes_arg=("$ARGUMENTS" in c.template),
            )
            for c in sorted(custom_cmds.values(), key=lambda x: x.name)
        ]

    def _resume_provider(prefix: str) -> List[Tuple[str, str]]:
        return _resume_completion_items(session.cwd, prefix, limit=20)

    def _profile_provider(prefix: str) -> List[Tuple[str, str]]:
        p_low = prefix.lower()
        out_items: List[Tuple[str, str]] = []
        for pname in sorted(profs):
            if p_low and not pname.lower().startswith(p_low):
                continue
            pcfg = profs[pname]
            tag = " (active)" if pname == cur_profile else ""
            desc = f"{pcfg.get('model', 'default')} @ {pcfg.get('base_url', 'default')}{tag}"
            out_items.append((pname, desc))
        return out_items

    def _model_provider(prefix: str) -> List[Tuple[str, str]]:
        now = time.monotonic()
        if model_cache["base_url"] != session.client.base_url or (now - model_cache["ts"]) > 15.0:
            raw_models = session.client.list_models(timeout=1.0) or []
            ids = [str(m["id"]) for m in raw_models if isinstance(m, dict) and m.get("id")]
            if session.client.model and session.client.model not in ids:
                ids.insert(0, session.client.model)
            model_cache.update(base_url=session.client.base_url, ts=now, ids=ids)
        p_low = prefix.lower()
        return [
            (mid, "active" if mid == session.client.model else "")
            for mid in model_cache["ids"]
            if not p_low or p_low in mid.lower()
        ]

    def _theme_provider(prefix: str) -> List[Tuple[str, str]]:
        p_low = prefix.lower()
        return [
            (name, get_theme(name).description + (" (active)" if name == session.theme.name else ""))
            for name in THEME_CHOICES
            if name.startswith(p_low)
        ]

    def _status_footer() -> Tuple[str, str]:
        st = session.context_stats()
        ctx_part = f"ctx {int(round(st['percent_used']))}%" if st.get("percent_used") is not None else f"~{st['estimated_tokens']} tok"
        tps_part = f" · {session._last_decode_tps:.1f} tok/s" if session._last_decode_tps > 0 else ""
        vram_part = ""
        gpu_snap = read_gpu_ram_snapshot(cache_ttl=2.5)
        if gpu_snap and gpu_snap.get("vram_total_mib"):
            used_m = int(gpu_snap.get("vram_used_mib") or 0)
            tot_g = float(gpu_snap["vram_total_mib"]) / 1024.0
            if used_m < 150:
                vram_part = " · vram idle"
            else:
                vram_part = f" · vram {used_m / 1024.0:.1f}/{tot_g:.0f}G"
        plan_part = "[PLAN] · " if session.plan_mode else ""
        voice_part = f"{voice_ctrl.footer_tag()} · " if voice_ctrl.active else ""
        prof_part = f"{cur_profile} · " if cur_profile else ""
        right = f"{voice_part}{plan_part}{ctx_part}{tps_part}{vram_part} · {prof_part}{session.client.model} · {session.effort} · {session.approval}"
        return "/ commands · @ file · Ctrl-R history", right

    def _kill_provider(prefix: str) -> List[Tuple[str, str]]:
        p_low = prefix.lower()
        out_k: List[Tuple[str, str]] = []
        running_bg = [p for p in get_background_manager().list() if p["running"]]
        if running_bg and "all".startswith(p_low):
            out_k.append(("all", f"stop all {len(running_bg)} running processes"))
        for p in running_bg:
            if p["id"].lower().startswith(p_low):
                out_k.append((p["id"], f"pid {p['pid']} · {p['command'][:48]}"))
        return out_k

    arg_providers = {
        "/resume": _resume_provider,
        "/profile": _profile_provider,
        "/ask": _profile_provider,
        "/bench": _profile_provider,
        "/model": _model_provider,
        "/theme": _theme_provider,
        "/kill": _kill_provider,
    }

    rl_mod = None
    rl_hist_path = None
    live_prompt: Optional[InteractivePrompt] = None
    if interactive:
        if input_fn is None:
            if supports_live_prompt():
                live_prompt = InteractivePrompt(
                    cwd_fn=lambda: session.cwd,
                    history_path=history_file(),
                    color=color,
                    custom_commands_fn=_custom_specs,
                    arg_providers=arg_providers,
                    theme_fn=lambda: session.theme,
                    status_footer_fn=_status_footer,
                )
            else:
                try:
                    import readline as _rl

                    rl_mod = _rl
                    rl_mod.set_history_length(2000)
                    rl_hist_path = history_file()
                    if rl_hist_path.is_file():
                        rl_mod.read_history_file(str(rl_hist_path))
                    install_readline_completer(
                        rl_mod,
                        lambda: session.cwd,
                        custom_commands_fn=_custom_specs,
                        arg_providers=arg_providers,
                    )
                except Exception:
                    rl_mod = None
                    rl_hist_path = None
        if session.tools_enabled:
            threading.Thread(
                target=client.warm_prefix,
                args=(
                    [{"role": "system", "content": session.system_prompt}, {"role": "user", "content": "hi"}],
                    registry.openai_schemas(),
                    session.effort,
                ),
                daemon=True,
            ).start()
        kv_lbl = (server_status or {}).get("kv_label", "OpenAI Local API")
        n_tools = len(registry.names()) if registry else 0
        tool_note = f"{n_tools} tools" if session.tools_enabled else "chat only, no tools"
        print()
        if color and session.theme.framed_prompt and session.theme.banner_stops:
            try:
                bw = max(40, min(80, shutil.get_terminal_size((72, 24)).columns - 2))
            except Exception:
                bw = 68
            print(gradient_rule(bw, session.theme.rule_stops, color=True))
            title_txt = gradient_text("⚡ Fermion Collider", session.theme.banner_stops, color=True, bold=True)
            print(
                f"{title_txt} · "
                f"{session.theme.style(session.theme.secondary, client.model, True)} "
                f"{session.theme.style(session.theme.muted, f'({client.base_url})', True)}"
            )
        else:
            print(
                f"{_c(CYAN, '⚡', color)} {_c(BOLD, 'Fermion Collider', color)} · "
                f"{_c(GREEN, client.model, color)} {_c(DIM, f'({client.base_url})', color)}"
            )
        prof_note = f" · profile={cur_profile}" if cur_profile else ""
        print(_c(DIM, f"  {kv_lbl} · {tool_note} · effort={session.effort} · approval={session.approval}{prof_note}", color))
        git_info = git_workspace_summary(session.cwd)
        if git_info:
            if git_info["dirty"] == 0:
                g_detail = "clean"
            else:
                g_parts = []
                if git_info["staged"]:
                    g_parts.append(f"{git_info['staged']} staged")
                if git_info["unstaged"]:
                    g_parts.append(f"{git_info['unstaged']} modified")
                if git_info["untracked"]:
                    g_parts.append(f"{git_info['untracked']} untracked")
                g_detail = ", ".join(g_parts)
            print(_c(DIM, f"  Git: {git_info['branch']} ({g_detail})", color))
        if instruction_sources:
            print(_c(DIM, f"  Instructions: {', '.join(instruction_sources)}", color))
        if custom_cmds:
            cmd_names = ", ".join(f"/{n}" for n in sorted(custom_cmds)[:6])
            extra_c = f" (+{len(custom_cmds) - 6} more)" if len(custom_cmds) > 6 else ""
            print(_c(DIM, f"  Custom commands: {cmd_names}{extra_c}", color))
        if hook_runner is not None and hook_runner.active:
            print(_c(DIM, f"  Hooks: {len(hook_runner.hooks)} active", color))
        if resumed_session:
            label = resumed_session.get("name") or resumed_session.get("id") or "saved"
            turns = sum(1 for m in session.messages if m.get("role") == "user")
            print(_c(GREEN, f"  Resumed session: {label} ({turns} turns)", color))
            rec_cwd = str(resumed_session.get("cwd") or "").strip()
            if rec_cwd and not os.path.isdir(rec_cwd):
                print(_c(YELLOW, f"  Note: saved workspace not found ({rec_cwd}); staying in {session.cwd}", color))
            recap = format_resume_summary(session, resumed_session, color=color)
            if recap:
                print(recap)
        print(_c(DIM, f"  Workspace: {session.cwd}  ·  type / for commands · @file to attach", color))
        if voice_enabled:
            try:
                vinfo = voice_ctrl.start()
                aec_lbl = "PipeWire AEC3" if vinfo["aec"] else "no AEC"
                mode_lbl = "Push-to-Talk" if voice_ctrl.ptt else "Full-Duplex hands-free"
                print(
                    _c(
                        GREEN,
                        f"  🎙 Voice LIVE ({mode_lbl} · {aec_lbl} · {voice_ctrl.voice} · 0 MiB VRAM)",
                        color,
                    )
                )
            except Exception as vexc:
                print(_c(YELLOW, f"  ! Could not start voice mode: {vexc}", color))
        print()

    last_ctrl_c = 0.0
    try:
        while True:
            input_from_voice = False
            try:
                if voice_ctrl.active and not voice_ctrl.ptt and interactive and input_fn is None:
                    kind, vline, stt_s = voice_ctrl.poll_duplex_input()
                    if kind == "eof":
                        print(f"\n{_c(DIM, 'Goodbye from Fermion Collider!', color)}")
                        return 0
                    if kind == "voice":
                        input_from_voice = True
                        print(
                            f"\n{_c(CYAN, '🎙 You:', color)} {vline} "
                            f"{_c(DIM, f'(Phonon {stt_s:.2f}s)', color)}"
                        )
                    line = vline
                else:
                    prompt_str = f"\n{_c(BOLD, '❯', color)} " if interactive else ""
                    if live_prompt is not None:
                        line = live_prompt.read_line("❯")
                    elif interactive and input_fn is None:
                        sys.stdout.write(prompt_str)
                        sys.stdout.flush()
                        line = input("")
                    else:
                        line = read_line(prompt_str)
                    if (
                        not line.strip()
                        and voice_ctrl.active
                        and voice_ctrl.ptt
                        and interactive
                        and input_fn is None
                    ):
                        vline, stt_s = voice_ctrl.record_ptt_utterance()
                        if vline:
                            input_from_voice = True
                            print(
                                f"{_c(CYAN, '🎙 You:', color)} {vline} "
                                f"{_c(DIM, f'(Phonon {stt_s:.2f}s)', color)}"
                            )
                            line = vline
            except EOFError:
                if interactive:
                    print(f"\n{_c(DIM, 'Goodbye from Fermion Collider!', color)}")
                return 0
            except KeyboardInterrupt:
                if not interactive:
                    return 130
                now = time.monotonic()
                if now - last_ctrl_c <= CTRL_C_EXIT_WINDOW_S:
                    print(f"\n{_c(DIM, 'Goodbye from Fermion Collider!', color)}")
                    return 0
                last_ctrl_c = now
                print("\n" + _c(DIM, "(Press Ctrl-C again to exit, or Ctrl-D / /exit)", color))
                continue

            if interactive and input_fn is None and live_prompt is None and not input_from_voice:
                line = read_pasted_lines(line)
            if interactive and not input_from_voice:
                def _cont_line(p: str) -> str:
                    if live_prompt is not None:
                        return live_prompt.read_line("…")
                    if input_fn is None:
                        sys.stdout.write(p)
                        sys.stdout.flush()
                        return input("")
                    return read_line(p)

                line = read_multiline_input(line, _cont_line)
            text = line.strip()
            if not text:
                continue
            if text.startswith("/") and "\n" not in text:
                parts = text.split()
                cmd = parts[0].lower()
                if cmd in ("/exit", "/quit", "/q"):
                    if interactive:
                        print(_c(DIM, "Goodbye from Fermion Collider!", color))
                    return 0
                if cmd in ("/", "/help"):
                    print(HELP_TEXT)
                    if custom_cmds:
                        print("\nCustom commands:")
                        for c in sorted(custom_cmds.values(), key=lambda x: x.name):
                            print(f"  /{c.name:18s} [{c.source}] {c.description}")
                    continue
                if cmd == "/clear":
                    session.reset()
                    print(_c(GREEN, "✓ Conversation cleared.", color))
                    continue
                if cmd == "/voice":
                    v_arg = text[len("/voice"):].strip()
                    try:
                        v_msg = voice_ctrl.handle_slash_command(v_arg)
                        print(_c(GREEN, f"✓ {v_msg}", color))
                    except Exception as vexc:
                        print(_c(RED, f"✗ {vexc}", color))
                    continue
                if cmd == "/tools":
                    if not session.tools_enabled:
                        print("  No tools active (chat mode).")
                    else:
                        for t in registry.list_tools():
                            print(f"  - {t.name:20s} [{t.source}] {t.description}")
                    continue
                if cmd == "/effort":
                    eff = normalize_effort(parts[1]) if len(parts) >= 2 else None
                    if eff:
                        session.effort = eff
                        print(_c(GREEN, f"✓ Reasoning effort set to {session.effort}.", color))
                    else:
                        print(f"Current effort: {session.effort} (usage: /effort none|low|medium|high|xhigh)")
                    continue
                if cmd == "/model":
                    target_model = text[len("/model"):].strip()
                    if target_model:
                        session.switch_model(target_model)
                        model_cache["ts"] = 0.0
                        print(_c(GREEN, f"✓ Model set to {session.client.model} ({session.client.base_url}).", color))
                    else:
                        print(f"Current model: {session.client.model} ({session.client.base_url})")
                        models = session.client.list_models(timeout=2.0) or []
                        ids = [str(m["id"]) for m in models if isinstance(m, dict) and m.get("id")]
                        if ids:
                            print("Available models:")
                            for mid in ids:
                                mark = "*" if mid == session.client.model else " "
                                print(f"  {mark} {mid}")
                        else:
                            print("  (usage: /model <model-id>)")
                    continue
                if cmd == "/profile":
                    target_prof = text[len("/profile"):].strip()
                    if not target_prof:
                        if not profs:
                            print("No profiles configured. Add a \"profiles\" object in ~/.config/collider/config.json, e.g.:")
                            print('  "profiles": { "ollama": { "base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5-coder:14b", "no_autostart": true } }')
                        else:
                            print(f"Configured profiles (active: {cur_profile or 'default'}):")
                            for pname in sorted(profs):
                                pcfg = profs[pname]
                                mark = "*" if pname == cur_profile else " "
                                print(f"  {mark} {pname:16s} {pcfg.get('model', 'default')} @ {pcfg.get('base_url', 'default')}")
                        continue
                    if target_prof not in profs:
                        avail = ", ".join(sorted(profs)) or "none"
                        print(_c(RED, f"✗ Unknown profile {target_prof!r}. Available: {avail}", color))
                        continue
                    prev_client = session.client
                    prev_strata = active_strata
                    target_pcfg = profs[target_prof]
                    target_base = str(target_pcfg.get("base_url") or prev_client.base_url)
                    if low_vram and target_base != prev_client.base_url and _is_loopback(prev_client.host):
                        if interactive:
                            print(_c(DIM, "  [GPU swap: unloading previous model to free VRAM...]", color), flush=True)
                        if prev_client.base_url == primary_base_url and on_unload is not None:
                            on_unload(prev_client)
                        else:
                            stop_local_server(prev_client, strata_profile=prev_strata)
                        time.sleep(0.25)
                    info = session.switch_profile(target_prof, target_pcfg)
                    cur_profile = target_prof
                    active_strata = str(target_pcfg.get("strata_profile") or "").strip() or None
                    if on_profile_change is not None:
                        on_profile_change(session.client, active_strata)
                    model_cache["ts"] = 0.0
                    if not info.get("status"):
                        try:
                            st_re = None
                            target_orochi = str(target_pcfg.get("orochi_model") or "").strip() or None
                            target_ninfer = str(target_pcfg.get("ninfer_model") or "").strip() or None
                            target_ninfer_args = list(target_pcfg["ninfer_args"]) if isinstance(target_pcfg.get("ninfer_args"), list) else None
                            if session.client.base_url == primary_base_url and on_ensure_primary is not None:
                                st_re = on_ensure_primary(session.client)
                            elif target_ninfer and not target_pcfg.get("no_autostart") and _is_loopback(session.client.host):
                                m_n = ensure_local_server(
                                    session.client,
                                    autostart=True,
                                    ctx=(str(target_pcfg["ctx"]) if target_pcfg.get("ctx") is not None else None),
                                    ninfer_model=target_ninfer,
                                    ninfer_args=target_ninfer_args,
                                    quiet=not interactive,
                                )
                                st_re = m_n.status
                            elif target_orochi and not target_pcfg.get("no_autostart") and _is_loopback(session.client.host):
                                m_o = ensure_local_server(
                                    session.client,
                                    autostart=True,
                                    ctx=(str(target_pcfg["ctx"]) if target_pcfg.get("ctx") is not None else None),
                                    orochi_model=target_orochi,
                                    orochi_vram_cap_mb=(int(target_pcfg["orochi_vram_cap_mb"]) if target_pcfg.get("orochi_vram_cap_mb") is not None else None),
                                    orochi_vram_reserve=(float(target_pcfg["orochi_vram_reserve"]) if target_pcfg.get("orochi_vram_reserve") is not None else None),
                                    quiet=not interactive,
                                )
                                st_re = m_o.status
                            elif active_strata and not target_pcfg.get("no_autostart") and _is_loopback(session.client.host):
                                st_re = start_strata_profile(active_strata, session.client, quiet=not interactive)
                            if st_re:
                                info["status"] = st_re
                                ctx_re = _status_context_window(st_re)
                                if ctx_re:
                                    session.context_window = ctx_re
                        except Exception as exc:
                            print(_c(YELLOW, f"  Could not auto-start {target_prof}: {exc}", color))
                    active_unloaded = not bool(info.get("status"))
                    live_note = "reachable" if info.get("status") else "not responding yet"
                    print(
                        _c(
                            GREEN,
                            f"✓ Switched to profile {target_prof}: {info['model']} @ {info['base_url']} ({live_note}).",
                            color,
                        )
                    )
                    continue
                if cmd == "/theme":
                    raw_args = parts[1:]
                    save_flag = "--save" in raw_args
                    name_args = [a for a in raw_args if a != "--save"]
                    target_th = name_args[0].lower() if name_args else ""
                    if not target_th:
                        print(f"Current theme: {session.theme.name}")
                        for tname in THEME_CHOICES:
                            t = get_theme(tname)
                            mark = "*" if tname == session.theme.name else " "
                            swatch = gradient_rule(8, t.rule_stops, char="█", color=color) if (color and t.rule_stops) else "        "
                            print(f"  {mark} {tname:11s} {swatch}  {t.description}")
                        print(_c(DIM, "  Tip: /theme cyberpunk --save  (persists to config.json)", color))
                        continue
                    if target_th not in THEME_CHOICES:
                        print(_c(RED, f"✗ Unknown theme {target_th!r}. Available: {', '.join(THEME_CHOICES)}", color))
                        continue
                    session.theme = get_theme(target_th)
                    preview = gradient_text(f"Theme set to {session.theme.name}", session.theme.banner_stops, color=color, bold=True) if (color and session.theme.banner_stops) else f"Theme set to {session.theme.name}"
                    saved_note = ""
                    if save_flag:
                        try:
                            cp = save_user_config_updates({"theme": session.theme.name})
                            saved_note = f" (saved to {cp})"
                        except OSError as exc:
                            saved_note = f" (could not save: {exc})"
                    print(f"{session.theme.style(session.theme.success, '✓', color)} {preview} — {session.theme.description}{saved_note}")
                    continue
                if cmd == "/config":
                    if len(parts) >= 4 and parts[1].lower() == "set":
                        ckey = parts[2].strip()
                        raw_val = text.split(None, 3)[3].strip()
                        parsed_val: Any = None
                        valid = True
                        if ckey == "theme" and raw_val.lower() in THEME_CHOICES:
                            parsed_val = raw_val.lower()
                            session.theme = get_theme(parsed_val)
                        elif ckey == "approval" and raw_val.lower() in APPROVAL_CHOICES:
                            parsed_val = raw_val.lower()
                            session.approval = parsed_val
                        elif ckey == "effort" and normalize_effort(raw_val):
                            parsed_val = normalize_effort(raw_val)
                            session.effort = str(parsed_val)
                        elif ckey in ("all_tools", "show_diff", "show_thinking", "raw_output", "allow_outside_workspace"):
                            low = raw_val.lower()
                            if low in ("true", "1", "on", "yes"):
                                parsed_val = True
                            elif low in ("false", "0", "off", "no"):
                                parsed_val = False
                            else:
                                valid = False
                            if valid:
                                if ckey == "show_diff":
                                    session.show_diff = bool(parsed_val)
                                elif ckey == "show_thinking":
                                    session.show_thinking = bool(parsed_val)
                                elif ckey == "raw_output":
                                    session.raw_output = bool(parsed_val)
                                elif ckey == "allow_outside_workspace":
                                    session.allow_outside = bool(parsed_val)
                        elif ckey == "bell_after_s":
                            try:
                                parsed_val = max(0.0, float(raw_val))
                                bell_after_s = parsed_val
                            except ValueError:
                                valid = False
                        elif ckey == "auto_compact_pct":
                            if raw_val.lower() in ("off", "none", "0", "false"):
                                parsed_val = 0
                                session.auto_compact_pct = None
                            else:
                                try:
                                    v_ac = float(raw_val)
                                    if 50.0 <= v_ac <= 98.0:
                                        parsed_val = int(round(v_ac)) if v_ac.is_integer() else v_ac
                                        session.auto_compact_pct = v_ac
                                    else:
                                        valid = False
                                except ValueError:
                                    valid = False
                        elif ckey == "default_profile":
                            parsed_val = raw_val
                        else:
                            valid = False
                        if not valid:
                            print(_c(RED, f"✗ Invalid config setting: {ckey} = {raw_val!r}", color))
                            continue
                        try:
                            cp = save_user_config_updates({ckey: parsed_val})
                            print(_c(GREEN, f"✓ Saved {ckey} = {parsed_val!r} to {cp}.", color))
                        except OSError as exc:
                            print(_c(RED, f"✗ Could not save config: {exc}", color))
                        continue
                    print(f"Config file: {user_config_path()}")
                    print(f"  theme={session.theme.name} · effort={session.effort} · approval={session.approval}")
                    print(
                        f"  show_diff={session.show_diff} · show_thinking={session.show_thinking} "
                        f"· raw_output={session.raw_output} · bell_after_s={bell_after_s:g} "
                        f"· auto_compact_pct={session.auto_compact_pct or 'off'}"
                    )
                    print(
                        _c(
                            DIM,
                            "  Usage: /config set <theme|approval|effort|show_diff|show_thinking|raw_output|all_tools|bell_after_s|auto_compact_pct|default_profile> <value>",
                            color,
                        )
                    )
                    continue
                if cmd == "/ps":
                    procs = get_background_manager().list()
                    if not procs:
                        print("  No managed background processes.")
                    else:
                        print("\nManaged background processes:")
                        for p in procs:
                            st_lbl = "RUNNING" if p["running"] else f"EXITED({p['exit_code']})"
                            print(f"  - {p['id']:5s} [{st_lbl:10s}] pid={p['pid']} ({p['elapsed_s']:.1f}s)  {p['command']}")
                        print()
                    continue
                if cmd == "/kill":
                    target_id = parts[1].strip() if len(parts) >= 2 else ""
                    if not target_id:
                        print("Usage: /kill <id|all>  (run /ps to list processes)")
                        continue
                    if target_id.lower() == "all":
                        n_stopped = get_background_manager().stop_all()
                        print(_c(GREEN, f"✓ Stopped {n_stopped} background process(es).", color))
                    else:
                        res_k = get_background_manager().stop(target_id)
                        if res_k.get("error"):
                            print(_c(RED, f"✗ {res_k['error']}", color))
                        else:
                            print(_c(GREEN, f"✓ Stopped {target_id} (pid {res_k['pid']}).", color))
                    continue
                if cmd == "/commit":
                    if not shutil.which("git"):
                        print(_c(RED, "✗ git is not installed.", color))
                        continue
                    # Prefer staged changes; otherwise offer to commit all tracked modified changes
                    staged_proc = subprocess.run(
                        ["git", "diff", "--cached"],
                        cwd=session.cwd,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=15.0,
                    )
                    diff_for_commit = (staged_proc.stdout or "").strip()
                    use_all_flag = False
                    if not diff_for_commit:
                        diff_all, err_msg = gather_git_diff(session.cwd)
                        if diff_all is None:
                            print(_c(YELLOW, err_msg, color))
                            continue
                        diff_for_commit = diff_all
                        use_all_flag = True
                    if len(diff_for_commit) > 20000:
                        diff_for_commit = diff_for_commit[:20000] + "\n[... truncated ...]"
                    scope_note = "all tracked changes (`git commit -a`)" if use_all_flag else "staged changes"
                    manual_msg = text[len("/commit"):].strip()
                    if manual_msg:
                        commit_msg = " ".join(manual_msg.splitlines()[:1]).strip().strip("\"`")
                    else:
                        if interactive:
                            print(_c(DIM, f"  Drafting commit message from {scope_note}...", color), flush=True)
                        try:
                            draft_res = session.client.stream_chat_completion(
                                messages=[
                                    {"role": "system", "content": "Write a concise, accurate single-line git commit message (<=72 chars, imperative mood). Output ONLY the commit message, no quotes or markdown."},
                                    {"role": "user", "content": f"Draft a commit message for this diff:\n\n{diff_for_commit}"},
                                ],
                                tools=None,
                                effort="none",
                                temperature=0.2,
                                max_tokens=256,
                            )
                            commit_msg = " ".join((draft_res.get("content") or "").strip().splitlines()[:1]).strip().strip("\"`")
                        except Exception as exc:
                            print(_c(RED, f"✗ Could not draft commit message: {exc}", color))
                            continue
                    if not commit_msg:
                        print(_c(YELLOW, "Model returned an empty commit message.", color))
                        continue
                    print(f"\nProposed commit message ({scope_note}):\n  {_c(BOLD, commit_msg, color)}")
                    ans = session.confirm(f"Commit with this message? [y/N] ") if session.confirm else "n"
                    if (ans or "").strip().lower() in ("y", "yes"):
                        c_cmd = ["git", "commit", "-a", "-m", commit_msg] if use_all_flag else ["git", "commit", "-m", commit_msg]
                        c_proc = subprocess.run(c_cmd, cwd=session.cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30.0)
                        if c_proc.returncode == 0:
                            first_out = (c_proc.stdout or "").strip().splitlines()[0] if (c_proc.stdout or "").strip() else "Committed."
                            print(_c(GREEN, f"✓ {first_out}", color))
                        else:
                            print(_c(RED, f"✗ git commit failed: {(c_proc.stderr or c_proc.stdout).strip()}", color))
                    else:
                        print(_c(DIM, "Commit cancelled.", color))
                    continue
                if cmd == "/think":
                    session.show_thinking = (
                        parts[1].lower() in ("on", "1", "true", "yes")
                        if len(parts) >= 2
                        else not session.show_thinking
                    )
                    print(_c(GREEN, f"✓ Show thinking: {'ON' if session.show_thinking else 'OFF'}", color))
                    continue
                if cmd == "/diff":
                    session.show_diff = (
                        parts[1].lower() in ("on", "1", "true", "yes")
                        if len(parts) >= 2
                        else not session.show_diff
                    )
                    print(_c(GREEN, f"✓ Show diffs: {'ON' if session.show_diff else 'OFF'}", color))
                    continue
                if cmd == "/approval":
                    mode = parts[1].lower() if len(parts) >= 2 else ""
                    if mode in APPROVAL_CHOICES:
                        session.approval = mode
                        print(_c(GREEN, f"✓ Approval mode set to {session.approval}.", color))
                    else:
                        print(f"Current approval mode: {session.approval} (usage: /approval {'|'.join(APPROVAL_CHOICES)})")
                    continue
                if cmd == "/tasks":
                    if len(parts) >= 2 and parts[1].lower() == "clear":
                        session.tasks.clear()
                        print(_c(GREEN, "✓ Task checklist cleared.", color))
                    else:
                        print("Session tasks:")
                        print(session.format_tasks(color=color))
                    continue
                if cmd == "/rewind":
                    n_rw = 1
                    if len(parts) >= 2:
                        try:
                            n_rw = max(1, int(parts[1]))
                        except ValueError:
                            print("Usage: /rewind [N]  (e.g. /rewind 2)")
                            continue
                    rw = session.rewind(n_rw)
                    if rw["rewound_turns"] == 0:
                        print(_c(YELLOW, "Nothing to rewind in this session.", color))
                    else:
                        print(_c(GREEN, f"✓ Rewound {rw['rewound_turns']} turn(s) ({rw['remaining_turns']} remaining).", color))
                        for item in rw["restored_files"]:
                            print(f"  - {item}")
                    continue
                if cmd == "/fork":
                    fname = text[len("/fork"):].strip() or None
                    try:
                        rec = session.fork(name=fname)
                        label = f"{rec['name']} ({rec['id']})" if rec.get("name") else rec["id"]
                        print(_c(GREEN, f"✓ Forked conversation to new session: {label}", color))
                    except OSError as exc:
                        print(_c(RED, f"✗ Could not fork session: {exc}", color))
                    continue
                if cmd == "/undo":
                    if len(parts) >= 2 and parts[1].lower() in ("--list", "list", "-l"):
                        cps = session.list_undo_checkpoints()
                        if not cps:
                            print("  No undo checkpoints recorded in this session.")
                        else:
                            print(f"\nUndo checkpoints ({len(cps)}, newest first):")
                            for cp in cps:
                                print(f"  #{cp['step']}: {', '.join(cp['files'])}")
                            print()
                        continue
                    restored = session.undo_last()
                    if not restored:
                        print(_c(YELLOW, "Nothing to undo in this session.", color))
                    else:
                        print(_c(GREEN, "✓ Reverted last turn's file changes:", color))
                        for item in restored:
                            print(f"  - {item}")
                    continue
                if cmd == "/ask":
                    rest_ask = text[len("/ask"):].strip()
                    if not rest_ask:
                        avail = ", ".join(sorted(profs)) or "none"
                        print(f"Usage: /ask <profile> [question]  (available profiles: {avail})")
                        continue
                    ask_parts = rest_ask.split(None, 1)
                    target_prof = ask_parts[0]
                    ask_q = ask_parts[1].strip() if len(ask_parts) > 1 else ""
                    if target_prof not in profs:
                        avail = ", ".join(sorted(profs)) or "none"
                        print(_c(RED, f"✗ Unknown profile {target_prof!r}. Available: {avail}", color))
                        continue
                    pcfg = profs[target_prof]
                    alt_base = str(pcfg.get("base_url") or session.client.base_url)
                    alt_key = str(pcfg.get("api_key") or session.client.api_key)
                    alt_model = str(pcfg.get("model") or session.client.model)
                    alt_effort = normalize_effort(pcfg.get("effort")) or "none"
                    ask_q_expanded = ask_q
                    if ask_q:
                        ask_q_expanded, ask_attached, _ask_imgs = expand_mentions(ask_q, session.cwd)
                        if ask_attached and interactive:
                            print(_c(DIM, f"  📎 attached {', '.join(ask_attached)}", color))
                    ask_user_msg = session.build_ask_handoff(ask_q_expanded or None)
                    if ask_user_msg is None:
                        print(_c(YELLOW, "No assistant reply or staged diff yet — pass a question: /ask <profile> <question>", color))
                        continue
                    alt_client = ColliderClient(base_url=alt_base, api_key=alt_key, model=alt_model)
                    alt_strata = str(pcfg.get("strata_profile") or "").strip() or None
                    alt_temp_managed = None
                    swapped_gpu = bool(
                        low_vram
                        and alt_client.base_url != session.client.base_url
                        and _is_loopback(session.client.host)
                        and _is_loopback(alt_client.host)
                    )
                    if swapped_gpu:
                        if interactive:
                            print(_c(DIM, f"  [GPU swap: unloading {session.client.model} to free VRAM for {target_prof}...]", color), flush=True)
                        if session.client.base_url == primary_base_url and on_unload is not None:
                            on_unload(session.client)
                        else:
                            stop_local_server(session.client, strata_profile=active_strata)
                        active_unloaded = True
                        time.sleep(0.3)
                    try:
                        if (
                            _is_loopback(alt_client.host)
                            and not pcfg.get("no_autostart")
                            and alt_client.status(timeout=1.0) is None
                        ):
                            if alt_strata:
                                if interactive:
                                    print(_c(DIM, f"  [GPU swap: starting Strata profile {alt_strata}...]", color), flush=True)
                                start_strata_profile(alt_strata, alt_client, quiet=not interactive)
                            else:
                                alt_orochi = str(pcfg.get("orochi_model") or "").strip() or None
                                alt_ninfer = str(pcfg.get("ninfer_model") or "").strip() or None
                                alt_ninfer_args = list(pcfg["ninfer_args"]) if isinstance(pcfg.get("ninfer_args"), list) else None
                                alt_temp_managed = ensure_local_server(
                                    alt_client,
                                    autostart=True,
                                    kv=str(pcfg.get("kv") or "auto"),
                                    ctx=(str(pcfg["ctx"]) if pcfg.get("ctx") is not None else None),
                                    no_spec=bool(pcfg.get("no_spec", False)),
                                    low_vram=bool(pcfg.get("low_vram", low_vram)),
                                    effort=alt_effort,
                                    orochi_model=alt_orochi,
                                    orochi_vram_cap_mb=(int(pcfg["orochi_vram_cap_mb"]) if pcfg.get("orochi_vram_cap_mb") is not None else None),
                                    orochi_vram_reserve=(float(pcfg["orochi_vram_reserve"]) if pcfg.get("orochi_vram_reserve") is not None else None),
                                    ninfer_model=alt_ninfer,
                                    ninfer_args=alt_ninfer_args,
                                    quiet=not interactive,
                                )
                        print(
                            f"\n{session.theme.style(session.theme.accent, f'◆ Second opinion ({target_prof} · {alt_model})', color)}"
                        )
                        alt_md = MarkdownStreamer(sys.stdout.write, enabled=(not session.raw_output and color), theme=session.theme)
                        alt_state = {
                            "thinking_shown": False,
                            "content_started": False,
                            "t0": time.perf_counter(),
                            "last_draw": 0.0,
                            "think_chars": 0,
                        }

                        def _on_alt_thinking(chunk: str) -> None:
                            if not chunk:
                                return
                            alt_state["think_chars"] += len(chunk)
                            if not interactive:
                                return
                            now_t = time.perf_counter()
                            if not alt_state["thinking_shown"] or (now_t - alt_state["last_draw"]) >= 0.3:
                                alt_state["thinking_shown"] = True
                                alt_state["last_draw"] = now_t
                                dt_live = now_t - alt_state["t0"]
                                est_tok = max(1, alt_state["think_chars"] // 4)
                                sys.stdout.write(
                                    _c(DIM, f"\r  ┊ reviewing… {dt_live:.1f}s (~{est_tok} tok)   ", color)
                                )
                                sys.stdout.flush()

                        def _on_alt_content(chunk: str) -> None:
                            if not alt_state["content_started"]:
                                alt_state["content_started"] = True
                                if alt_state["thinking_shown"] and interactive:
                                    dt_t = time.perf_counter() - alt_state["t0"]
                                    sys.stdout.write(
                                        _c(DIM, f"\r  └ thought for {dt_t:.1f}s                  \n", color)
                                    )
                                    sys.stdout.flush()
                            alt_md.feed(chunk)

                        alt_temp = 0.3
                        if pcfg.get("temp") is not None:
                            try:
                                alt_temp = float(pcfg["temp"])
                            except (TypeError, ValueError):
                                alt_temp = 0.3
                        alt_max_tok = 6144
                        if pcfg.get("max_tokens") is not None:
                            try:
                                alt_max_tok = max(512, int(pcfg["max_tokens"]))
                            except (TypeError, ValueError):
                                alt_max_tok = 6144
                        alt_call_kw: Dict[str, Any] = {
                            "messages": [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are a concise, critical technical reviewer providing a grounded second opinion. "
                                        "Base your findings on the tool execution trace, git status, and git diff provided."
                                    ),
                                },
                                {"role": "user", "content": ask_user_msg},
                            ],
                            "tools": None,
                            "effort": alt_effort,
                            "temperature": alt_temp,
                            "max_tokens": alt_max_tok,
                            "on_thinking": _on_alt_thinking,
                            "on_content": _on_alt_content,
                        }
                        if pcfg.get("top_p") is not None:
                            try:
                                alt_call_kw["top_p"] = float(pcfg["top_p"])
                            except (TypeError, ValueError):
                                pass
                        alt_res = alt_client.stream_chat_completion(**alt_call_kw)
                        alt_md.flush()
                        alt_content = str(alt_res.get("content") or "")
                        alt_thinking = str(alt_res.get("thinking") or "").strip()
                        if alt_content:
                            if not alt_content.endswith("\n"):
                                sys.stdout.write("\n")
                            session._last_ask = {
                                "profile": target_prof,
                                "model": alt_model,
                                "question": ask_q,
                                "content": alt_content,
                            }
                        elif alt_thinking:
                            if alt_state["thinking_shown"] and interactive:
                                sys.stdout.write("\n")
                            print(
                                _c(
                                    YELLOW,
                                    f"  (Model hit max_tokens while thinking [finish={alt_res.get('finish_reason') or 'length'}]; showing reasoning tail:)",
                                    color,
                                )
                            )
                            tail_th = alt_thinking[-2400:]
                            if len(alt_thinking) > 2400:
                                tail_th = "...\n" + tail_th
                            print(tail_th)
                            session._last_ask = {
                                "profile": target_prof,
                                "model": alt_model,
                                "question": ask_q,
                                "content": tail_th,
                            }
                        else:
                            print(
                                _c(
                                    YELLOW,
                                    f"  (No response content returned by {target_prof}; finish={alt_res.get('finish_reason') or 'unknown'})",
                                    color,
                                )
                            )
                        stats_str = _format_stats_line(alt_res, color)
                        if stats_str and (interactive or os.environ.get("COLLIDER_SHOW_STATS") == "1"):
                            print(stats_str)
                        if interactive and session._last_ask:
                            print(_c(DIM, "  Tip: run /feed-ask [instruction] to send this review to the active model.", color))
                        sys.stdout.flush()
                    except KeyboardInterrupt:
                        print("\n" + _c(YELLOW, f"[second opinion from {target_prof} interrupted]", color))
                    except Exception as exc:
                        print(_c(RED, f"✗ Second opinion failed ({target_prof} @ {alt_base}): {exc}", color))
                    finally:
                        if alt_temp_managed is not None and alt_temp_managed.process is not None:
                            alt_temp_managed.stop()
                            if swapped_gpu and interactive:
                                print(
                                    _c(DIM, f"  [GPU swap: Stopped {target_prof}; active model will reload on your next prompt.]", color),
                                    flush=True,
                                )
                        elif swapped_gpu:
                            u_res = stop_local_server(alt_client, strata_profile=alt_strata)
                            if interactive:
                                note_u = u_res.get("message") if u_res.get("stopped") else f"Finished {target_prof}"
                                print(
                                    _c(DIM, f"  [GPU swap: {note_u} Active model will reload on your next prompt.]", color),
                                    flush=True,
                                )
                        alt_client.close()
                    continue
                if cmd == "/bench":
                    rest_b = text[len("/bench"):].strip()
                    b_targets, b_out_path, b_prompt_raw, b_err = parse_bench_args(rest_b, sorted(profs))
                    if b_err:
                        avail = ", ".join(sorted(profs)) or "none"
                        if b_err == "empty":
                            print(
                                f"Usage: /bench <profile1> <profile2> [...] [--out report.md] [-- prompt]\n"
                                f"  Available profiles: {avail}"
                            )
                        else:
                            print(_c(RED, f"✗ /bench: {b_err}. Available profiles: {avail}", color))
                        continue
                    b_prompt_expanded = b_prompt_raw
                    if b_prompt_raw:
                        b_prompt_expanded, b_attached, _b_imgs = expand_mentions(b_prompt_raw, session.cwd)
                        if b_attached and interactive:
                            print(_c(DIM, f"  📎 attached {', '.join(b_attached)}", color))
                        bench_user_msg = b_prompt_expanded
                        bench_sys_msg = (
                            "You are a concise, precise software engineer answering a benchmark prompt. "
                            "Be concrete, accurate, and direct."
                        )
                    else:
                        handoff_b = session.build_ask_handoff(None)
                        if handoff_b is None:
                            print(
                                _c(
                                    YELLOW,
                                    "No conversation reply or staged diff yet — pass a prompt: /bench <p1> <p2> -- <prompt>",
                                    color,
                                )
                            )
                            continue
                        bench_user_msg = handoff_b
                        bench_sys_msg = (
                            "You are a concise, critical technical reviewer providing a grounded second opinion. "
                            "Base your findings on the tool execution trace, git status, and git diff provided."
                        )

                    needs_primary_unload = bool(
                        low_vram
                        and _is_loopback(session.client.host)
                        and any(
                            str(profs[tp].get("base_url") or session.client.base_url).rstrip("/") != session.client.base_url.rstrip("/")
                            for tp in b_targets
                        )
                    )
                    if needs_primary_unload and not active_unloaded:
                        if interactive:
                            print(_c(DIM, f"  [GPU swap: unloading {session.client.model} before benchmark...]", color), flush=True)
                        if session.client.base_url == primary_base_url and on_unload is not None:
                            on_unload(session.client)
                        else:
                            stop_local_server(session.client, strata_profile=active_strata)
                        active_unloaded = True
                        time.sleep(0.3)

                    bench_rows: List[Dict[str, Any]] = []
                    bench_interrupted = False
                    total_b = len(b_targets)
                    for idx_b, tp in enumerate(b_targets, start=1):
                        pcfg_b = profs[tp]
                        b_base = str(pcfg_b.get("base_url") or session.client.base_url)
                        b_key = str(pcfg_b.get("api_key") or session.client.api_key)
                        b_model = str(pcfg_b.get("model") or session.client.model)
                        b_effort = normalize_effort(pcfg_b.get("effort")) or "none"
                        b_strata = str(pcfg_b.get("strata_profile") or "").strip() or None
                        b_client = ColliderClient(base_url=b_base, api_key=b_key, model=b_model)
                        b_temp_managed = None
                        b_swapped = bool(
                            low_vram
                            and _is_loopback(b_client.host)
                            and (b_client.base_url != session.client.base_url or active_unloaded)
                        )
                        print(
                            f"\n{session.theme.style(session.theme.accent, f'◆ [{idx_b}/{total_b}] Bench: {tp} · {b_model}', color)}",
                            flush=True,
                        )
                        row_b: Dict[str, Any] = {
                            "profile": tp,
                            "model": b_model,
                            "status": "ok",
                            "ttft_s": None,
                            "total_s": None,
                            "decode_tok_s": None,
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "vram_mib": None,
                            "ram_avail_gib": None,
                            "content": "",
                            "error": None,
                        }
                        try:
                            if (
                                _is_loopback(b_client.host)
                                and not pcfg_b.get("no_autostart")
                                and b_client.status(timeout=1.0) is None
                            ):
                                if b_strata:
                                    if interactive:
                                        print(_c(DIM, f"  [GPU swap: starting Strata profile {b_strata}...]", color), flush=True)
                                    start_strata_profile(b_strata, b_client, quiet=not interactive)
                                else:
                                    b_orochi = str(pcfg_b.get("orochi_model") or "").strip() or None
                                    b_ninfer = str(pcfg_b.get("ninfer_model") or "").strip() or None
                                    b_ninfer_args = list(pcfg_b["ninfer_args"]) if isinstance(pcfg_b.get("ninfer_args"), list) else None
                                    b_temp_managed = ensure_local_server(
                                        b_client,
                                        autostart=True,
                                        kv=str(pcfg_b.get("kv") or "auto"),
                                        ctx=(str(pcfg_b["ctx"]) if pcfg_b.get("ctx") is not None else None),
                                        no_spec=bool(pcfg_b.get("no_spec", False)),
                                        low_vram=bool(pcfg_b.get("low_vram", low_vram)),
                                        effort=b_effort,
                                        orochi_model=b_orochi,
                                        orochi_vram_cap_mb=(int(pcfg_b["orochi_vram_cap_mb"]) if pcfg_b.get("orochi_vram_cap_mb") is not None else None),
                                        orochi_vram_reserve=(float(pcfg_b["orochi_vram_reserve"]) if pcfg_b.get("orochi_vram_reserve") is not None else None),
                                        ninfer_model=b_ninfer,
                                        ninfer_args=b_ninfer_args,
                                        quiet=not interactive,
                                    )
                            b_md = MarkdownStreamer(sys.stdout.write, enabled=(not session.raw_output and color), theme=session.theme)
                            b_st = {"shown": False, "started": False, "t0": time.perf_counter(), "last": 0.0, "chars": 0}

                            def _on_b_th(ch: str) -> None:
                                if not ch:
                                    return
                                b_st["chars"] += len(ch)
                                if not interactive:
                                    return
                                now_b = time.perf_counter()
                                if not b_st["shown"] or (now_b - b_st["last"]) >= 0.3:
                                    b_st["shown"] = True
                                    b_st["last"] = now_b
                                    dt_b = now_b - b_st["t0"]
                                    est_b = max(1, b_st["chars"] // 4)
                                    sys.stdout.write(_c(DIM, f"\r  ┊ running… {dt_b:.1f}s (~{est_b} tok)   ", color))
                                    sys.stdout.flush()

                            def _on_b_ct(ch: str) -> None:
                                if not b_st["started"]:
                                    b_st["started"] = True
                                    if b_st["shown"] and interactive:
                                        dt_b = time.perf_counter() - b_st["t0"]
                                        sys.stdout.write(_c(DIM, f"\r  └ thought for {dt_b:.1f}s                  \n", color))
                                        sys.stdout.flush()
                                b_md.feed(ch)

                            b_temp = 0.3
                            if pcfg_b.get("temp") is not None:
                                try:
                                    b_temp = float(pcfg_b["temp"])
                                except (TypeError, ValueError):
                                    b_temp = 0.3
                            b_max_tok = 6144
                            if pcfg_b.get("max_tokens") is not None:
                                try:
                                    b_max_tok = max(512, int(pcfg_b["max_tokens"]))
                                except (TypeError, ValueError):
                                    b_max_tok = 6144
                            b_kw: Dict[str, Any] = {
                                "messages": [
                                    {"role": "system", "content": bench_sys_msg},
                                    {"role": "user", "content": bench_user_msg},
                                ],
                                "tools": None,
                                "effort": b_effort,
                                "temperature": b_temp,
                                "max_tokens": b_max_tok,
                                "on_thinking": _on_b_th,
                                "on_content": _on_b_ct,
                            }
                            if pcfg_b.get("top_p") is not None:
                                try:
                                    b_kw["top_p"] = float(pcfg_b["top_p"])
                                except (TypeError, ValueError):
                                    pass
                            b_res = b_client.stream_chat_completion(**b_kw)
                            b_md.flush()
                            b_content = str(b_res.get("content") or "")
                            if b_content and not b_content.endswith("\n"):
                                sys.stdout.write("\n")
                            st_b = b_res.get("stats") or {}
                            us_b = b_res.get("usage") or {}
                            pt_b = int(st_b.get("prompt_tokens") or us_b.get("prompt_tokens") or 0)
                            ct_b = int(st_b.get("completion_tokens") or us_b.get("completion_tokens") or 0)
                            ttft_b = float(b_res["ttft_s"]) if b_res.get("ttft_s") is not None else None
                            tot_b = float(b_res["total_s"]) if b_res.get("total_s") is not None else None
                            tps_b = float(st_b.get("decode_tok_s") or 0.0)
                            if tps_b <= 0.0 and ct_b >= 2 and tot_b is not None:
                                dec_b = max(0.0, tot_b - (ttft_b or 0.0)) if (ttft_b is not None and tot_b > ttft_b) else tot_b
                                if dec_b >= 0.05:
                                    tps_b = ct_b / dec_b
                            snap_b = read_gpu_ram_snapshot(cache_ttl=0.0)
                            row_b.update(
                                status=str(b_res.get("finish_reason") or "ok"),
                                ttft_s=round(ttft_b, 2) if ttft_b is not None else None,
                                total_s=round(tot_b, 2) if tot_b is not None else None,
                                decode_tok_s=round(tps_b, 1) if tps_b > 0 else None,
                                prompt_tokens=pt_b,
                                completion_tokens=ct_b,
                                vram_mib=(snap_b.get("vram_used_mib") if snap_b else None),
                                ram_avail_gib=(snap_b.get("ram_avail_gib") if snap_b else None),
                                content=b_content,
                            )
                            s_line_b = _format_stats_line(b_res, color)
                            if s_line_b and (interactive or os.environ.get("COLLIDER_SHOW_STATS") == "1"):
                                print(s_line_b)
                        except KeyboardInterrupt:
                            bench_interrupted = True
                            row_b["status"] = "interrupted"
                            print("\n" + _c(YELLOW, f"[benchmark interrupted during {tp}]", color))
                        except Exception as exc:
                            row_b["status"] = "error"
                            row_b["error"] = str(exc)
                            print(_c(RED, f"✗ Bench failed ({tp} @ {b_base}): {exc}", color))
                        finally:
                            if b_temp_managed is not None and b_temp_managed.process is not None:
                                b_temp_managed.stop()
                            elif b_swapped:
                                stop_local_server(b_client, strata_profile=b_strata)
                                if b_client.base_url == session.client.base_url:
                                    active_unloaded = True
                            b_client.close()
                        bench_rows.append(row_b)
                        if bench_interrupted:
                            break

                    session._last_bench = bench_rows
                    if bench_rows:
                        print(f"\n{session.theme.style(session.theme.accent, '◆ Benchmark Summary', color)}")
                        print(format_bench_table(bench_rows))
                        if b_out_path:
                            out_p = Path(b_out_path).expanduser()
                            if not out_p.is_absolute():
                                out_p = Path(session.cwd) / out_p
                            try:
                                out_p.parent.mkdir(parents=True, exist_ok=True)
                                as_j = out_p.suffix.lower() == ".json"
                                rep_txt = format_bench_report(bench_rows, bench_user_msg, as_json=as_j)
                                out_p.write_text(rep_txt, encoding="utf-8")
                                print(_c(GREEN, f"✓ Saved benchmark report to {out_p} ({len(rep_txt.encode('utf-8'))} bytes).", color))
                            except OSError as exc:
                                print(_c(RED, f"✗ Could not write benchmark report: {exc}", color))
                        if active_unloaded and interactive:
                            print(_c(DIM, "  [Active model will reload on your next prompt.]", color))
                        print()
                    continue
                if cmd == "/context":
                    print(session.format_context_status(color=color))
                    continue
                if cmd == "/stats":
                    print(session.format_session_stats(color=color))
                    continue
                if cmd == "/compact":
                    focus = text[len("/compact"):].strip() or None
                    res_c = session.compact_with_model(focus=focus, err_stream=sys.stderr)
                    if not res_c.get("compacted"):
                        print(_c(YELLOW, res_c.get("reason") or "Nothing to compact.", color))
                    else:
                        print(
                            _c(
                                GREEN,
                                f"✓ Compacted ({res_c['mode']}): ~{res_c['before_tokens']:,} -> ~{res_c['after_tokens']:,} tokens.",
                                color,
                            )
                        )
                        if autosave:
                            try:
                                session.save()
                            except OSError:
                                pass
                    continue
                if cmd == "/save":
                    sname = text[len("/save"):].strip() or None
                    try:
                        rec = session.save(name=sname)
                        label = f"{rec['name']} ({rec['id']})" if rec.get("name") else rec["id"]
                        print(_c(GREEN, f"✓ Saved session: {label}", color))
                    except OSError as exc:
                        print(_c(RED, f"✗ Could not save session: {exc}", color))
                    continue
                if cmd == "/resume":
                    ref = text[len("/resume"):].strip()
                    want_cd = False
                    ref_parts = ref.split()
                    if "--cd" in ref_parts:
                        want_cd = True
                        ref = " ".join(t for t in ref_parts if t != "--cd")
                    if not ref:
                        print("Usage: /resume <id|name> [--cd]  (--cd switches to the session's folder; /sessions all lists all workspaces)")
                        recent = _resume_completion_items(session.cwd, "", limit=8)
                        if recent:
                            print("Recent sessions:")
                            for r_ref, r_desc in recent:
                                print(f"  - {r_ref}  ({r_desc})")
                        continue
                    try:
                        rec = load_session(ref, cwd=session.cwd)
                        session.load_from_record(rec, switch_cwd=want_cd)
                        switched_cwd, missing_cwd = session._last_resume_cwd_change
                        label = rec.get("name") or rec.get("id")
                        turns = sum(1 for m in session.messages if m.get("role") == "user")
                        print(_c(GREEN, f"✓ Resumed session: {label} ({turns} turns)", color))
                        if switched_cwd:
                            custom_cmds.clear()
                            custom_cmds.update(load_custom_commands(session.cwd))
                            print(_c(DIM, f"  Workspace switched: {switched_cwd}", color))
                        elif missing_cwd:
                            print(_c(YELLOW, f"  Note: saved workspace not found ({missing_cwd}); staying in {session.cwd}", color))
                        elif session._last_resume_other_cwd:
                            print(_c(YELLOW, f"  Note: this session was saved in {session._last_resume_other_cwd}; the workspace "
                                             f"stays {session.cwd} (use /resume {ref} --cd to switch)", color))
                        recap = format_resume_summary(session, rec, color=color)
                        if recap:
                            print(recap)
                    except RuntimeError as exc:
                        print(_c(RED, f"✗ {exc}", color))
                    continue
                if cmd == "/sessions":
                    if len(parts) >= 2 and parts[1].lower() == "search":
                        q_str = text.split(None, 2)[2].strip() if len(parts) >= 3 else ""
                        if not q_str:
                            print("Usage: /sessions search <keyword>")
                            continue
                        hits = search_sessions(q_str, cwd=session.cwd, limit=20)
                        scope_lbl = session.cwd
                        if not hits:
                            hits = search_sessions(q_str, cwd=None, limit=20)
                            scope_lbl = "all workspaces"
                        if not hits:
                            print(f"  No saved sessions matching {q_str!r}.")
                        else:
                            print(f"\nSessions matching {q_str!r} ({scope_lbl}):")
                            for r in hits:
                                tag = f" [{r['name']}]" if r.get("name") else ""
                                ts = (r.get("updated_at") or "").replace("T", " ").rstrip("Z")
                                print(f"  - {r['id']}{tag}  ({r['turns']} turns, {ts})  {r['snippet']}")
                            print()
                        continue
                    if len(parts) >= 2 and parts[1].lower() == "prune":
                        keep_n = 30
                        if len(parts) >= 3:
                            try:
                                keep_n = max(0, int(parts[2]))
                            except ValueError:
                                print(_c(RED, f"Usage: /sessions prune [keep_count] (got {parts[2]!r})", color))
                                continue
                        keep_ids = (session.session_id,) if session.session_id else ()
                        res = prune_sessions(max_unnamed=keep_n, keep_ids=keep_ids)
                        freed_kb = res["freed_bytes"] / 1024.0
                        freed_lbl = f"{freed_kb / 1024.0:.1f} MB" if freed_kb >= 1024.0 else f"{freed_kb:.1f} KB"
                        if res["removed"] or res["removed_tmp"]:
                            tmp_note = f" + {res['removed_tmp']} stale tmp" if res["removed_tmp"] else ""
                            print(
                                _c(
                                    GREEN,
                                    f"✓ Pruned {res['removed']} unnamed session(s){tmp_note} (freed {freed_lbl}); "
                                    f"kept {res['kept_named']} named, {res['kept_unnamed']} unnamed.",
                                    color,
                                )
                            )
                        else:
                            print(_c(DIM, f"  Nothing to prune (keeping up to {keep_n} unnamed sessions; named sessions are always kept).", color))
                        continue
                    show_all = len(parts) >= 2 and parts[1].lower() == "all"
                    rows = list_sessions(cwd=None if show_all else session.cwd, limit=20)
                    if not rows:
                        scope = "any workspace" if show_all else session.cwd
                        print(f"  No saved sessions for {scope}.")
                    else:
                        print(f"\nSaved sessions ({'all workspaces' if show_all else session.cwd}):")
                        for r in rows:
                            tag = f" [{r['name']}]" if r.get("name") else ""
                            ts = (r.get("updated_at") or "").replace("T", " ").rstrip("Z")
                            print(f"  - {r['id']}{tag}  ({r['turns']} turns, {ts})  {r['preview']}")
                        print()
                    continue
                if cmd == "/copy":
                    copy_code = len(parts) >= 2 and parts[1].lower() == "code"
                    last_assistant = next(
                        (str(m.get("content") or "") for m in reversed(session.messages) if m.get("role") == "assistant" and m.get("content")),
                        "",
                    )
                    if not last_assistant:
                        print(_c(YELLOW, "No assistant reply to copy yet.", color))
                        continue
                    payload_txt = extract_last_code_block(last_assistant) if copy_code else last_assistant
                    if payload_txt is None:
                        print(_c(YELLOW, "No fenced code block found in the last assistant reply.", color))
                        continue
                    ok_cp, detail = copy_to_clipboard(payload_txt)
                    if ok_cp:
                        kind_lbl = "code block" if copy_code else "last reply"
                        print(_c(GREEN, f"✓ Copied {kind_lbl} ({len(payload_txt)} chars) via {detail}.", color))
                    else:
                        print(_c(RED, f"✗ Could not copy to clipboard: {detail}", color))
                    continue
                if cmd == "/export":
                    raw_out = text[len("/export"):].strip()
                    if raw_out:
                        exp_path = Path(raw_out).expanduser()
                        if not exp_path.is_absolute():
                            exp_path = Path(session.cwd) / exp_path
                    else:
                        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
                        exp_path = Path(session.cwd) / f"collider-export-{stamp}.md"
                    try:
                        md_body = export_session_markdown(
                            session.messages,
                            cwd=session.cwd,
                            model=session.client.model,
                            effort=session.effort,
                            session_name=session.session_name,
                            session_id=session.session_id,
                        )
                        exp_path.parent.mkdir(parents=True, exist_ok=True)
                        exp_path.write_text(md_body, encoding="utf-8")
                        print(_c(GREEN, f"✓ Exported session to {exp_path} ({len(md_body.encode('utf-8'))} bytes).", color))
                    except OSError as exc:
                        print(_c(RED, f"✗ Could not export session: {exc}", color))
                    continue
                if cmd == "/gpu":
                    snap = read_gpu_ram_snapshot(cache_ttl=0.0)
                    print()
                    if snap and snap.get("vram_total_mib"):
                        used_m = int(snap.get("vram_used_mib") or 0)
                        tot_m = int(snap["vram_total_mib"])
                        free_m = max(0, tot_m - used_m)
                        pct_v = (used_m / tot_m * 100.0) if tot_m else 0.0
                        bar_w = 20
                        filled = min(bar_w, int(round((pct_v / 100.0) * bar_w)))
                        bar = "█" * filled + "░" * (bar_w - filled)
                        util_s = f" · util {snap['gpu_util']}%" if snap.get("gpu_util") is not None else ""
                        print(f"  GPU:  {snap.get('gpu_name', 'NVIDIA GPU')}{util_s}")
                        print(f"  VRAM: [{bar}] {used_m / 1024.0:.2f} / {tot_m / 1024.0:.2f} GiB ({pct_v:.0f}%, {free_m} MiB free)")
                    else:
                        print("  GPU:  (no NVIDIA GPU telemetry available)")
                    if snap and snap.get("ram_total_gib"):
                        print(
                            f"  RAM:  {snap['ram_used_gib']:.2f} / {snap['ram_total_gib']:.2f} GiB used "
                            f"({snap['ram_avail_gib']:.2f} GiB available)"
                        )
                    local_rows = probe_local_profiles(profs, active_base_url=session.client.base_url)
                    if local_rows:
                        print("  Local backends:")
                        for row in local_rows:
                            p_lbl = ", ".join(row["profiles"]) if row["profiles"] else "active"
                            st_lbl = row["state"]
                            mods = ", ".join(row["loaded_models"]) if row["loaded_models"] else "none"
                            color_st = GREEN if st_lbl == "loaded" else (YELLOW if st_lbl == "idle" else DIM)
                            print(f"    - {row['base_url']} ({p_lbl}): {_c(color_st, st_lbl, color)} · loaded: {mods}")
                    print()
                    continue
                if cmd == "/unload":
                    msg = (
                        on_unload(session.client)
                        if (session.client.base_url == primary_base_url and on_unload is not None)
                        else str(stop_local_server(session.client, strata_profile=active_strata).get("message") or "Done.")
                    )
                    active_unloaded = True
                    print(_c(GREEN, f"✓ {msg}", color))
                    continue
                if cmd == "/status":
                    st = session.client.status(timeout=2.0)
                    if not st:
                        print("  Server unavailable.")
                    else:
                        payload_st = dict(st)
                        if cur_profile:
                            payload_st.setdefault("profile", cur_profile)
                        payload_st.setdefault("base_url", session.client.base_url)
                        payload_st.setdefault("model", session.client.model)
                        if session.context_window and "context_window" not in payload_st and "max_seq" not in payload_st:
                            payload_st["context_window"] = session.context_window
                        vram = _gpu_vram_mib()
                        if vram is not None and "gpu_vram_mib" not in payload_st:
                            payload_st["gpu_vram_mib"] = vram
                        ram_avail = _available_ram_gib()
                        if ram_avail is not None and "ram_avail_gib" not in payload_st:
                            payload_st["ram_avail_gib"] = ram_avail
                        print(json.dumps(payload_st, indent=2))
                    continue
                custom_key = cmd[1:]
                if custom_key in custom_cmds:
                    cobj = custom_cmds[custom_key]
                    arg_tail = text[len(parts[0]):].strip()
                    text = cobj.render(arg_tail)
                    if interactive:
                        print(_c(DIM, f"  [template /{cobj.name} ({cobj.source})]", color))
                elif cmd == "/retry":
                    if not session._turn_history or not session._turn_history[-1].get("prompt"):
                        print(_c(YELLOW, "No previous turn to retry.", color))
                        continue
                    retry_arg = parts[1] if len(parts) >= 2 else None
                    if retry_arg:
                        new_eff = normalize_effort(retry_arg)
                        if not new_eff:
                            print(_c(RED, f"✗ Invalid effort {retry_arg!r} (use: none|low|medium|high|xhigh)", color))
                            continue
                        session.effort = new_eff
                    prev_prompt = str(session._turn_history[-1]["prompt"])
                    rw = session.rewind(1)
                    eff_note = f" (effort={session.effort})" if retry_arg else ""
                    rev_note = f"; reverted {len(rw['restored_files'])} file change(s)" if rw["restored_files"] else ""
                    if interactive:
                        print(_c(DIM, f"  [retrying last turn{eff_note}{rev_note}]", color))
                    text = prev_prompt
                elif cmd == "/test":
                    custom_tcmd = text[len("/test"):].strip() or None
                    resolved_cmd = detect_test_command(session.cwd, custom_tcmd or test_cmd)
                    if not resolved_cmd:
                        print(_c(YELLOW, "No test command detected. Pass one explicitly (`/test pytest`) or set `\"test_cmd\"` in .collider.json.", color))
                        continue
                    print(_c(DIM, f"  Running tests: {resolved_cmd}", color), flush=True)
                    tail_prev = _ShellTailPreview(
                        sys.stderr,
                        _c(DIM, f"  ⚙ {resolved_cmd}", _use_color(sys.stderr)),
                        enabled=bool(interactive and _use_color(sys.stderr)),
                    )
                    t0_test = time.perf_counter()
                    try:
                        res_t = run_shell_command(
                            resolved_cmd,
                            session.cwd,
                            timeout_s=180,
                            on_output=(tail_prev.push if interactive and _use_color(sys.stderr) else None),
                        )
                    finally:
                        tail_prev.clear()
                    elapsed_t = time.perf_counter() - t0_test
                    rc_t = res_t.get("exit_code")
                    out_t = (res_t.get("stdout") or "") + (("\n" + res_t["stderr"]) if res_t.get("stderr") else "")
                    out_t = out_t.strip()
                    if rc_t == 0:
                        print(_c(GREEN, f"✓ Tests passed (`{resolved_cmd}` in {elapsed_t:.1f}s).", color))
                        continue
                    print(_c(RED, f"✗ Tests failed (exit {rc_t}, {elapsed_t:.1f}s): `{resolved_cmd}`", color))
                    if out_t:
                        tail_lines = out_t.splitlines()[-25:]
                        print("\n".join(f"  {ln}" for ln in tail_lines))
                    ans_fix = session.confirm("Send failure output to model to fix? [y/N] ") if session.confirm else "n"
                    if (ans_fix or "").strip().lower() in ("y", "yes"):
                        snippet_t = out_t[-12000:] if len(out_t) > 12000 else out_t
                        text = (
                            f"The test command `{resolved_cmd}` failed (exit code {rc_t}). "
                            f"Diagnose the root cause, fix it cleanly, and re-run `{resolved_cmd}` to verify:\n\n"
                            f"```\n{snippet_t}\n```"
                        )
                    else:
                        continue
                elif cmd == "/feed-ask":
                    if not session._last_ask or not session._last_ask.get("content"):
                        print(_c(YELLOW, "No /ask second opinion recorded yet. Run `/ask <profile> [question]` first.", color))
                        continue
                    note_fa = text[len("/feed-ask"):].strip()
                    fa = session._last_ask
                    directive = (
                        note_fa
                        if note_fa
                        else "Verify each concrete finding against the code, fix every real bug cleanly, and ignore any false alarms."
                    )
                    if interactive:
                        print(_c(DIM, f"  [feeding {fa['profile']} ({fa['model']}) second opinion to {session.client.model}]", color))
                    text = (
                        f"Second opinion from `{fa['profile']}` ({fa['model']}):\n\n"
                        f"{fa['content']}\n\n"
                        f"Instruction: {directive}"
                    )
                elif cmd == "/review":
                    ref_arg = text[len("/review"):].strip() or None
                    diff_txt, label_or_err = gather_git_diff(session.cwd, ref=ref_arg)
                    if diff_txt is None:
                        print(_c(YELLOW, label_or_err, color))
                        continue
                    if interactive:
                        print(_c(DIM, f"  [reviewing {label_or_err} ({len(diff_txt)} chars)]", color))
                    text = (
                        f"Review the following `{label_or_err}` carefully. Focus on bugs, edge cases, "
                        "security/safety issues, regressions, and concrete improvements (with file/line references):\n\n"
                        f"```diff\n{diff_txt}\n```"
                    )
                elif cmd == "/plan":
                    plan_tail = text[len("/plan"):].strip()
                    low = plan_tail.lower()
                    if not plan_tail:
                        session.plan_mode = not session.plan_mode
                        state_s = "ON (read-only tools)" if session.plan_mode else "OFF (full tools)"
                        print(_c(GREEN, f"✓ Plan Mode: {state_s}", color))
                        continue
                    if low in ("on", "1", "true", "yes"):
                        session.plan_mode = True
                        print(_c(GREEN, "✓ Plan Mode: ON (read-only tools)", color))
                        continue
                    if low in ("off", "0", "false", "no", "exit"):
                        session.plan_mode = False
                        print(_c(GREEN, "✓ Plan Mode: OFF (full tools)", color))
                        continue
                    session.plan_mode = True
                    if interactive:
                        print(_c(DIM, "  [Plan Mode: ON — read-only exploration]", color))
                    text = plan_tail
                elif cmd == "/go":
                    session.plan_mode = False
                    note_tail = text[len("/go"):].strip()
                    if interactive:
                        print(_c(GREEN, "✓ Plan Mode: OFF — executing plan.", color))
                    text = (
                        f"Plan approved. Execute the plan now. {note_tail}".strip()
                        if note_tail
                        else "Plan approved. Execute the plan step by step and verify your changes."
                    )
                elif cmd == "/paste-image":
                    img_res, info_str = read_clipboard_image()
                    if img_res is None:
                        print(_c(YELLOW, info_str, color))
                        continue
                    img_bytes, img_mime = img_res
                    blk = _image_block_from_bytes(img_bytes, img_mime)
                    lbl = f"clipboard ({img_mime}, {len(img_bytes) / 1024.0:.1f} KB)"
                    inline_prompt = text[len("/paste-image"):].strip()
                    session._pending_images.append((blk, lbl))
                    if inline_prompt:
                        text = inline_prompt
                    else:
                        print(_c(GREEN, f"✓ Attached {lbl} via {info_str} — type your prompt next.", color))
                        continue
                else:
                    print(_c(YELLOW, f"Unknown command: {cmd} (try /help)", color))
                    continue

            try:
                if active_unloaded:
                    st_re = None
                    if session.client.base_url == primary_base_url and on_ensure_primary is not None:
                        if interactive:
                            print(_c(DIM, f"  [GPU swap: reloading {session.client.model} onto GPU...]", color), flush=True)
                        st_re = on_ensure_primary(session.client)
                    elif (profs.get(cur_profile) or {}).get("ninfer_model") and _is_loopback(session.client.host):
                        p_nf = profs.get(cur_profile) or {}
                        if interactive:
                            print(_c(DIM, f"  [GPU swap: reloading ninfer-serve ({session.client.model}) onto GPU...]", color), flush=True)
                        m_re = ensure_local_server(
                            session.client,
                            autostart=True,
                            ctx=(str(p_nf["ctx"]) if p_nf.get("ctx") is not None else None),
                            ninfer_model=str(p_nf["ninfer_model"]),
                            ninfer_args=(list(p_nf["ninfer_args"]) if isinstance(p_nf.get("ninfer_args"), list) else None),
                            quiet=not interactive,
                        )
                        st_re = m_re.status
                    elif (profs.get(cur_profile) or {}).get("orochi_model") and _is_loopback(session.client.host):
                        p_or = profs.get(cur_profile) or {}
                        if interactive:
                            print(_c(DIM, f"  [GPU swap: reloading Orochi ({session.client.model}) onto GPU...]", color), flush=True)
                        m_re = ensure_local_server(
                            session.client,
                            autostart=True,
                            ctx=(str(p_or["ctx"]) if p_or.get("ctx") is not None else None),
                            orochi_model=str(p_or["orochi_model"]),
                            orochi_vram_cap_mb=(int(p_or["orochi_vram_cap_mb"]) if p_or.get("orochi_vram_cap_mb") is not None else None),
                            orochi_vram_reserve=(float(p_or["orochi_vram_reserve"]) if p_or.get("orochi_vram_reserve") is not None else None),
                            quiet=not interactive,
                        )
                        st_re = m_re.status
                    elif active_strata and _is_loopback(session.client.host):
                        if interactive:
                            print(_c(DIM, f"  [GPU swap: reloading Strata profile {active_strata} onto GPU...]", color), flush=True)
                        st_re = start_strata_profile(active_strata, session.client, quiet=not interactive)
                    active_unloaded = False
                    ctx_re = _status_context_window(st_re)
                    if ctx_re:
                        session.context_window = ctx_re
                t_turn = time.perf_counter()
                voice_ctrl.begin_turn()
                try:
                    session.run_turn(text, interactive=interactive)
                except KeyboardInterrupt:
                    was_barge_in = voice_ctrl.is_interrupted()
                    voice_ctrl.end_turn(interrupted=True)
                    if was_barge_in:
                        continue
                    raise
                else:
                    voice_ctrl.end_turn(interrupted=False)
                if interactive and bell_after_s > 0 and (time.perf_counter() - t_turn) >= bell_after_s:
                    if getattr(sys.stdout, "isatty", lambda: False)():
                        sys.stdout.write("\a")
                        sys.stdout.flush()
                if autosave and any(m.get("role") == "user" for m in session.messages):
                    try:
                        session.save()
                    except OSError:
                        pass
            except KeyboardInterrupt:
                print("\n" + _c(YELLOW, "[interrupted]", color))
                if not interactive:
                    return 130
            except Exception as exc:
                print(f"\n{_c(RED, '✗', _use_color(sys.stderr))} {exc}", file=sys.stderr)
    finally:
        try:
            voice_ctrl.stop()
        except Exception:
            pass
        if live_prompt is not None:
            live_prompt.save_history()
        if rl_mod is not None and rl_hist_path is not None:
            try:
                rl_hist_path.parent.mkdir(parents=True, exist_ok=True)
                rl_mod.write_history_file(str(rl_hist_path))
            except Exception:
                pass
