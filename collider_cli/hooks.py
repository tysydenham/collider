"""Zero-dependency pre/post-tool shell lifecycle hooks for Fermion Collider (`hooks.json`)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import find_repo_root, is_repo_trusted, user_config_path

DEFAULT_HOOK_TIMEOUT = 15.0


@dataclass(frozen=True)
class HookSpec:
    event: str  # "pre_tool" or "post_tool"
    match: str  # regex or "*" matching tool name
    command: str
    timeout: float = DEFAULT_HOOK_TIMEOUT
    source: str = "user"

    def matches(self, tool_name: str) -> bool:
        m = (self.match or "*").strip()
        if not m or m == "*":
            return True
        try:
            return bool(re.fullmatch(m, tool_name))
        except re.error:
            return m == tool_name


def _default_warn(msg: str) -> None:
    print(f"✗ {msg}", file=sys.stderr, flush=True)


def _read_hooks_file(path: Path, source: str, warn: Callable[[str], None]) -> List[HookSpec]:
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        warn(f"Could not load hooks from {path} ({exc}); ignoring")
        return []
    if not isinstance(raw, dict):
        warn(f"Hooks file {path} must be a JSON object; ignoring")
        return []
    specs: List[HookSpec] = []
    for event in ("pre_tool", "post_tool"):
        entries = raw.get(event)
        if not isinstance(entries, list):
            continue
        for item in entries:
            if not isinstance(item, dict):
                continue
            cmd = str(item.get("command") or "").strip()
            if not cmd:
                continue
            match_pat = str(item.get("match") or "*").strip()
            try:
                timeout = float(item.get("timeout") or DEFAULT_HOOK_TIMEOUT)
                if timeout <= 0:
                    timeout = DEFAULT_HOOK_TIMEOUT
            except (TypeError, ValueError):
                timeout = DEFAULT_HOOK_TIMEOUT
            specs.append(HookSpec(event=event, match=match_pat, command=cmd, timeout=min(120.0, timeout), source=source))
    return specs


def load_hooks(
    cwd: Optional[str | Path] = None,
    *,
    warn: Optional[Callable[[str], None]] = None,
) -> "HookRunner":
    """Discover `hooks.json` from `~/.config/collider/`, `<git-root>/.collider/`, and `<cwd>/.collider/`."""
    w = warn or _default_warn
    user_hooks = user_config_path().parent / "hooks.json"
    work = Path(cwd or os.getcwd()).expanduser().resolve()
    root = find_repo_root(work)

    specs: List[HookSpec] = []
    seen_paths: set[str] = set()
    candidates: List[Tuple[str, Path]] = [("user", user_hooks)]
    # A repository's own hooks run shell commands, so they only load once the user trusts that repository
    # (see `config.resolve_repo_trust`); user-level hooks always load.
    if is_repo_trusted(work):
        if root is not None and root != work:
            candidates.append(("project", root / ".collider" / "hooks.json"))
        candidates.append(("project", work / ".collider" / "hooks.json"))

    for source, path in candidates:
        real = str(path.resolve()) if path.exists() else str(path)
        if real in seen_paths:
            continue
        seen_paths.add(real)
        specs.extend(_read_hooks_file(path, source, w))
    return HookRunner(specs)


class HookRunner:
    """Executes configured `pre_tool` and `post_tool` shell hooks with timeouts."""

    def __init__(self, hooks: Optional[List[HookSpec]] = None):
        self.hooks: List[HookSpec] = list(hooks or [])

    @property
    def active(self) -> bool:
        return bool(self.hooks)

    def _run_one(self, hook: HookSpec, payload: Dict[str, Any], cwd: str) -> Tuple[int, str]:
        bash = ("/bin/bash" if os.path.exists("/bin/bash") else shutil.which("bash")) if os.name == "posix" else None
        env = dict(os.environ)
        env["COLLIDER_HOOK_EVENT"] = hook.event
        env["COLLIDER_TOOL_NAME"] = str(payload.get("tool") or "")
        env["COLLIDER_CWD"] = cwd
        args_d = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {}
        if isinstance(args_d.get("path"), str):
            env["COLLIDER_TOOL_PATH"] = args_d["path"]
        stdin_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            proc = subprocess.run(
                [bash, "-c", hook.command] if bash else hook.command,
                shell=(bash is None),
                cwd=cwd,
                input=stdin_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                timeout=hook.timeout,
            )
        except subprocess.TimeoutExpired:
            return 124, f"hook timed out after {hook.timeout:g}s: {hook.command}"
        except OSError as exc:
            return 127, f"hook failed to launch ({exc}): {hook.command}"
        out = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        combined = "\n".join(x for x in (out, err) if x)[:2000]
        return int(proc.returncode), combined

    def run_pre_tool(self, tool_name: str, args: Dict[str, Any], cwd: str) -> Tuple[bool, str]:
        """Run matching `pre_tool` hooks. Any non-zero exit code blocks the tool call."""
        matching = [h for h in self.hooks if h.event == "pre_tool" and h.matches(tool_name)]
        if not matching:
            return True, ""
        payload = {"event": "pre_tool", "tool": tool_name, "arguments": args, "cwd": cwd}
        for hook in matching:
            rc, msg = self._run_one(hook, payload, cwd)
            if rc != 0:
                reason = msg or f"blocked by pre_tool hook `{hook.command}` (exit {rc})"
                return False, reason
        return True, ""

    def run_post_tool(
        self,
        tool_name: str,
        args: Dict[str, Any],
        tool_out: str,
        *,
        is_error: bool,
        cwd: str,
    ) -> List[str]:
        """Run matching `post_tool` hooks and return any non-empty feedback messages."""
        matching = [h for h in self.hooks if h.event == "post_tool" and h.matches(tool_name)]
        if not matching:
            return []
        payload = {
            "event": "post_tool",
            "tool": tool_name,
            "arguments": args,
            "is_error": is_error,
            "output_preview": tool_out[:2000],
            "cwd": cwd,
        }
        notes: List[str] = []
        for hook in matching:
            rc, msg = self._run_one(hook, payload, cwd)
            if rc != 0:
                notes.append(f"[post_tool hook `{hook.command}` exited {rc}: {msg or 'no output'}]")
            elif msg:
                notes.append(f"[post_tool hook `{hook.command}`: {msg}]")
        return notes
