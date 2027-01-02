"""Interactive zero-dependency terminal prompt with live `/` command & `@file` popups (stdlib only)."""
from __future__ import annotations

import os
import select
import shutil
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .theme import THEME_CHOICES, Theme, get_theme, gradient_rule

BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[1;36m"
REVERSE = "\033[7m"
RESET = "\033[0m"


@dataclass(frozen=True)
class SlashCommandSpec:
    name: str
    args: str
    description: str
    takes_arg: bool = False


SLASH_COMMANDS: Tuple[SlashCommandSpec, ...] = (
    SlashCommandSpec("/help", "", "Show available slash commands"),
    SlashCommandSpec("/clear", "", "Reset conversation history"),
    SlashCommandSpec("/tools", "", "List registered built-in, custom, and MCP tools"),
    SlashCommandSpec("/effort", "<level>", "Set reasoning effort (none|low|medium|high|xhigh)", takes_arg=True),
    SlashCommandSpec("/model", "[id]", "Switch model or list models from server", takes_arg=True),
    SlashCommandSpec("/profile", "[name]", "Switch backend profile (Ollama, llama.cpp, Neutrino, etc.)", takes_arg=True),
    SlashCommandSpec("/theme", "[name]", "Switch color theme (cyberpunk, neon, ocean, default, mono)", takes_arg=True),
    SlashCommandSpec("/think", "[on|off]", "Show or hide model thinking", takes_arg=False),
    SlashCommandSpec("/diff", "[on|off]", "Show or hide colored file edit diffs", takes_arg=False),
    SlashCommandSpec("/approval", "<mode>", "Set approval mode (workspace|edits|ask)", takes_arg=True),
    SlashCommandSpec("/plan", "[on|off|prompt]", "Toggle read-only Plan Mode (or plan a task)", takes_arg=False),
    SlashCommandSpec("/go", "[note]", "Exit Plan Mode and execute the plan", takes_arg=False),
    SlashCommandSpec("/tasks", "[clear]", "Show or clear the session's live task checklist", takes_arg=False),
    SlashCommandSpec("/undo", "[--list]", "Revert file changes from the last turn (or list checkpoints)", takes_arg=False),
    SlashCommandSpec("/rewind", "[N]", "Roll back both conversation & file edits by N turns", takes_arg=False),
    SlashCommandSpec("/retry", "[effort]", "Rewind the last turn and re-run it (optionally with new effort)", takes_arg=False),
    SlashCommandSpec("/fork", "[name]", "Branch this conversation into a new saved session", takes_arg=False),
    SlashCommandSpec("/test", "[cmd]", "Run project tests and optionally send failures to the model to fix", takes_arg=False),
    SlashCommandSpec("/ask", "<profile> [q]", "Get a second opinion from another profile without switching", takes_arg=True),
    SlashCommandSpec("/feed-ask", "[note]", "Send the last /ask second opinion to the primary model to act on", takes_arg=False),
    SlashCommandSpec("/bench", "<p1> <p2> [-- q]", "Benchmark 2+ profiles side-by-side on the same prompt", takes_arg=True),
    SlashCommandSpec("/review", "[--staged|ref]", "Review current git diff, --staged diff, or diff against <ref>", takes_arg=False),
    SlashCommandSpec("/commit", "", "Draft a commit message from git diff and commit after approval", takes_arg=False),
    SlashCommandSpec("/ps", "", "List managed background processes", takes_arg=False),
    SlashCommandSpec("/kill", "<id|all>", "Stop a managed background process (or all)", takes_arg=True),
    SlashCommandSpec("/copy", "[code]", "Copy last answer (or last code block) to clipboard", takes_arg=False),
    SlashCommandSpec("/paste-image", "[prompt]", "Attach a clipboard image (Wayland/X11/macOS) for vision models", takes_arg=False),
    SlashCommandSpec("/config", "[set k v]", "Show or persist settings in ~/.config/collider/config.json", takes_arg=False),
    SlashCommandSpec("/context", "", "Show token usage, context bar, and KV cache stats"),
    SlashCommandSpec("/stats", "", "Show cumulative session token, speed, and tool telemetry"),
    SlashCommandSpec("/compact", "[focus]", "Summarize older turns to free context space", takes_arg=False),
    SlashCommandSpec("/save", "[name]", "Save the current session (optionally named)", takes_arg=False),
    SlashCommandSpec("/resume", "<id|name>", "Load a previously saved session", takes_arg=True),
    SlashCommandSpec("/sessions", "[all|search q|prune [N]]", "List, search, or prune saved sessions", takes_arg=False),
    SlashCommandSpec("/export", "[path.md]", "Export this session transcript to Markdown", takes_arg=False),
    SlashCommandSpec("/status", "", "Query server health and KV cache telemetry"),
    SlashCommandSpec("/gpu", "", "Show GPU VRAM, system RAM, and loaded local models"),
    SlashCommandSpec("/unload", "", "Unload the model from GPU / stop the local server"),
    SlashCommandSpec("/voice", "[on|off|name|pause|mute|ptt|speed]", "Toggle full-duplex hands-free voice (Phonon + Kokoro)", takes_arg=False),
    SlashCommandSpec("/exit", "", "Quit Collider"),
)

_SUBCOMMAND_ARGS = {
    "/effort": ("none", "low", "medium", "high", "xhigh"),
    "/retry": ("none", "low", "medium", "high", "xhigh"),
    "/approval": ("workspace", "edits", "ask"),
    "/think": ("on", "off"),
    "/diff": ("on", "off"),
    "/plan": ("on", "off"),
    "/tasks": ("clear",),
    "/undo": ("--list",),
    "/review": ("--staged",),
    "/sessions": ("all", "search"),
    "/copy": ("code",),
    "/voice": ("on", "off", "wake", "pause", "mute", "ptt", "stop", "status", "list", "speed", "af_heart", "af_bella", "am_michael"),
}

_SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", ".tox", "dist", "build"})


@dataclass(frozen=True)
class CompletionItem:
    insert: str
    label: str
    description: str = ""
    replace_start: int = 0
    replace_end: int = 0
    submit_on_enter: bool = False


def _workspace_candidates(cwd: str, prefix: str, limit: int = 24) -> List[CompletionItem]:
    """List relative workspace files/dirs matching `@<prefix>`."""
    root = Path(cwd).expanduser().resolve()
    clean = prefix.lstrip("./") if prefix.startswith("./") else prefix
    clean_lower = clean.lower()
    hits: List[Tuple[int, str, bool]] = []  # (rank, rel_posix, is_dir)

    # Walk bounded depth so large workspaces stay instantaneous
    max_scanned = 1500
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        rel_dir = os.path.relpath(dirpath, root)
        depth = 0 if rel_dir == "." else rel_dir.count(os.sep) + 1
        if depth > 4:
            dirnames[:] = []
            continue
        for d in dirnames:
            scanned += 1
            rel = d if rel_dir == "." else os.path.join(rel_dir, d)
            rel_posix = rel.replace(os.sep, "/") + "/"
            low = rel_posix.lower()
            if not clean_lower or low.startswith(clean_lower):
                hits.append((0, rel_posix, True))
            elif clean_lower in low:
                hits.append((1, rel_posix, True))
            if scanned >= max_scanned:
                break
        for fn in sorted(filenames):
            if fn.startswith(".") and not clean.startswith("."):
                continue
            scanned += 1
            rel = fn if rel_dir == "." else os.path.join(rel_dir, fn)
            rel_posix = rel.replace(os.sep, "/")
            low = rel_posix.lower()
            if not clean_lower or low.startswith(clean_lower):
                hits.append((0, rel_posix, False))
            elif fn.lower().startswith(clean_lower):
                hits.append((1, rel_posix, False))
            elif clean_lower in low:
                hits.append((2, rel_posix, False))
            if scanned >= max_scanned:
                break
        if scanned >= max_scanned:
            break

    hits.sort(key=lambda x: (x[0], x[2], x[1]))
    out: List[CompletionItem] = []
    for _, rel_posix, is_dir in hits[:limit]:
        suffix = "" if is_dir else " "
        out.append(
            CompletionItem(
                insert="@" + rel_posix + suffix,
                label="@" + rel_posix,
                description="dir" if is_dir else "file",
                submit_on_enter=False,
            )
        )
    return out


def get_completions(
    line: str,
    cursor: int,
    cwd: str,
    *,
    custom_commands: Optional[Sequence[SlashCommandSpec]] = None,
    arg_providers: Optional[Dict[str, Callable[[str], List[Tuple[str, str]]]]] = None,
) -> Tuple[str, List[CompletionItem]]:
    """Return `(kind, items)` for the current input line & cursor position.

    `kind` is `"slash"`, `"arg"`, `"file"`, or `""` when no popup should be shown.
    """
    before = line[:cursor]
    if not before:
        return "", []

    # 1. Slash command or slash-command argument at start of line
    if before.startswith("/") and "\n" not in before:
        if " " not in before:
            needle = before.lower()
            items: List[CompletionItem] = []
            custom_by_key = {spec.name.lower(): spec for spec in (custom_commands or [])}
            all_specs: List[SlashCommandSpec] = [
                custom_by_key.pop(spec.name.lower(), spec) for spec in SLASH_COMMANDS
            ]
            all_specs.extend(custom_by_key.values())
            for spec in all_specs:
                key = spec.name.lower()
                if key.startswith(needle):
                    lbl = f"{spec.name} {spec.args}".strip()
                    ins = spec.name + (" " if spec.takes_arg else "")
                    items.append(
                        CompletionItem(
                            insert=ins,
                            label=lbl,
                            description=spec.description,
                            replace_start=0,
                            replace_end=cursor,
                            submit_on_enter=(not spec.takes_arg),
                        )
                    )
            return ("slash", items) if items else ("", [])

        parts = before.split(" ", 1)
        cmd = parts[0].lower()
        arg_prefix = parts[1]
        arg_start = len(parts[0]) + 1
        if cmd in _SUBCOMMAND_ARGS and " " not in arg_prefix:
            choices = _SUBCOMMAND_ARGS[cmd]
            items = [
                CompletionItem(
                    insert=ch,
                    label=f"{cmd} {ch}",
                    description="",
                    replace_start=arg_start,
                    replace_end=cursor,
                    submit_on_enter=True,
                )
                for ch in choices
                if ch.startswith(arg_prefix.lower())
            ]
            return ("arg", items) if items else ("", [])
        if arg_providers and cmd in arg_providers and (" " not in arg_prefix or (cmd == "/bench" and " -- " not in f" {arg_prefix} ")):
            if cmd == "/bench" and " " in arg_prefix:
                last_sp = arg_prefix.rfind(" ")
                cur_tok = arg_prefix[last_sp + 1 :]
                tok_start_b = arg_start + last_sp + 1
                used_toks = set(arg_prefix[:last_sp].split())
                if cur_tok.startswith("-"):
                    return "", []
                try:
                    provided = [
                        (val, desc)
                        for val, desc in arg_providers[cmd](cur_tok)
                        if val not in used_toks
                    ]
                except Exception:
                    provided = []
                items = [
                    CompletionItem(
                        insert=val + " ",
                        label=f"/bench ... {val}",
                        description=desc,
                        replace_start=tok_start_b,
                        replace_end=cursor,
                        submit_on_enter=False,
                    )
                    for val, desc in provided
                ]
                return ("arg", items) if items else ("", [])
            try:
                provided = arg_providers[cmd](arg_prefix)
            except Exception:
                provided = []
            items = [
                CompletionItem(
                    insert=val + (" " if cmd == "/bench" else ""),
                    label=f"{cmd} {val}",
                    description=desc,
                    replace_start=arg_start,
                    replace_end=cursor,
                    submit_on_enter=(cmd != "/bench"),
                )
                for val, desc in provided
            ]
            return ("arg", items) if items else ("", [])
        if cmd == "/theme" and " " not in arg_prefix:
            items = [
                CompletionItem(
                    insert=ch,
                    label=f"/theme {ch}",
                    description=get_theme(ch).description,
                    replace_start=arg_start,
                    replace_end=cursor,
                    submit_on_enter=True,
                )
                for ch in THEME_CHOICES
                if ch.startswith(arg_prefix.lower())
            ]
            return ("arg", items) if items else ("", [])
        return "", []

    # 2. `@file` mention at the current token
    tok_start = max(before.rfind(" "), before.rfind("\t"), before.rfind("\n")) + 1
    token = before[tok_start:]
    if token.startswith("@") and ":" not in token and "#" not in token:
        prefix = token[1:]
        raw_items = _workspace_candidates(cwd, prefix)
        items = [
            CompletionItem(
                insert=it.insert,
                label=it.label,
                description=it.description,
                replace_start=tok_start,
                replace_end=cursor,
                submit_on_enter=False,
            )
            for it in raw_items
        ]
        return ("file", items) if items else ("", [])

    return "", []


def install_readline_completer(
    rl_mod,
    cwd_fn,
    *,
    custom_commands_fn: Optional[Callable[[], Sequence[SlashCommandSpec]]] = None,
    arg_providers: Optional[Dict[str, Callable[[str], List[Tuple[str, str]]]]] = None,
) -> None:
    """Attach a tab completer for `/` commands and `@file` mentions onto stdlib `readline`."""

    def _completer(text: str, state: int) -> Optional[str]:
        try:
            buf = rl_mod.get_line_buffer()
            end_idx = rl_mod.get_endidx()
            custom = custom_commands_fn() if custom_commands_fn else None
            _kind, items = get_completions(
                buf,
                end_idx,
                cwd_fn(),
                custom_commands=custom,
                arg_providers=arg_providers,
            )
            if not items:
                return None
            matches = [it.insert for it in items]
            return matches[state] if state < len(matches) else None
        except Exception:
            return None

    try:
        delims = rl_mod.get_completer_delims()
        for ch in ("/", "@", "-", "."):
            delims = delims.replace(ch, "")
        rl_mod.set_completer_delims(delims)
        rl_mod.set_completer(_completer)
        rl_mod.parse_and_bind("tab: complete")
    except Exception:
        pass


def _char_width(ch: str) -> int:
    if not ch or unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _word_left_pos(buf: str, cursor: int) -> int:
    """Move cursor left to the start of the previous word."""
    i = max(0, min(cursor, len(buf)))
    while i > 0 and buf[i - 1].isspace():
        i -= 1
    while i > 0 and not buf[i - 1].isspace():
        i -= 1
    return i


def _word_right_pos(buf: str, cursor: int) -> int:
    """Move cursor right to the end of the next word."""
    n = len(buf)
    i = max(0, min(cursor, n))
    while i < n and buf[i].isspace():
        i += 1
    while i < n and not buf[i].isspace():
        i += 1
    return i


def _search_history(history: Sequence[str], query: str, *, skip: int = 0) -> Optional[Tuple[int, str]]:
    """Reverse case-insensitive substring search through `history`, skipping `skip` newest matches."""
    q = (query or "").lower()
    seen = 0
    for idx in range(len(history) - 1, -1, -1):
        entry = history[idx]
        if not q or q in entry.lower():
            if seen == skip:
                return idx, entry
            seen += 1
    return None


def _layout_input(prompt_vis_len: int, buf: str, cursor: int, width: int) -> Tuple[List[str], int, int, int]:
    """Split `buf` into terminal-width visual rows and compute `(rows, end_row, cursor_row, cursor_col)`.

    Handles explicit newlines (`\\n`) as well as automatic wrapping. Explicitly starting a new row
    whenever column reaches `width` avoids VT100 deferred-wrap ambiguity across terminal emulators.
    """
    w = max(8, int(width))
    rows: List[str] = [""]
    row = 0
    col = min(prompt_vis_len, w - 1)
    cursor_row = 0
    cursor_col = col
    cursor_clamped = max(0, min(cursor, len(buf)))

    for idx, ch in enumerate(buf):
        if ch == "\n":
            if idx == cursor_clamped:
                cursor_row, cursor_col = row, col
            rows.append("")
            row += 1
            col = 0
            continue
        cw = _char_width(ch)
        if col + cw > w and col > 0:
            rows.append("")
            row += 1
            col = 0
        if idx == cursor_clamped:
            cursor_row, cursor_col = row, col
        rows[row] += ch
        col += cw
        if col >= w:
            rows.append("")
            row += 1
            col = 0

    if cursor_clamped == len(buf):
        cursor_row, cursor_col = row, col

    end_row = len(rows) - 1
    return rows, end_row, cursor_row, cursor_col


def supports_live_prompt() -> bool:
    """True when POSIX termios raw-mode live popup prompt can be used safely."""
    if os.name != "posix":
        return False
    if os.environ.get("COLLIDER_SIMPLE_PROMPT", "").strip().lower() in ("1", "true", "yes"):
        return False
    if os.environ.get("TERM", "").strip().lower() in ("", "dumb"):
        return False
    return bool(getattr(sys.stdin, "isatty", lambda: False)() and getattr(sys.stdout, "isatty", lambda: False)())


class InteractivePrompt:
    """Pure-stdlib POSIX interactive prompt with history and live `/` & `@` dropdown menus."""

    MAX_POPUP_ROWS = 8

    def __init__(
        self,
        *,
        cwd_fn,
        history_path: Optional[Path] = None,
        color: bool = True,
        custom_commands_fn: Optional[Callable[[], Sequence[SlashCommandSpec]]] = None,
        arg_providers: Optional[Dict[str, Callable[[str], List[Tuple[str, str]]]]] = None,
        theme_fn: Optional[Callable[[], Theme]] = None,
        status_footer_fn: Optional[Callable[[], Tuple[str, str]]] = None,
    ):
        self.cwd_fn = cwd_fn
        self.history_path = history_path
        self.color = color
        self.custom_commands_fn = custom_commands_fn
        self.arg_providers = arg_providers or {}
        self.theme_fn = theme_fn
        self.status_footer_fn = status_footer_fn
        self.history: List[str] = []
        self._load_history()

    def _load_history(self) -> None:
        if not self.history_path or not self.history_path.is_file():
            return
        try:
            lines = self.history_path.read_text(encoding="utf-8", errors="replace").splitlines()
            self.history = [ln for ln in lines if ln.strip()][-2000:]
        except OSError:
            pass

    def add_history(self, entry: str) -> None:
        clean = entry.strip()
        if not clean or "\n" in clean:
            return
        if self.history and self.history[-1] == clean:
            return
        self.history.append(clean)
        if len(self.history) > 2000:
            self.history = self.history[-2000:]

    def save_history(self) -> None:
        if not self.history_path:
            return
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            self.history_path.write_text("\n".join(self.history[-2000:]) + ("\n" if self.history else ""), encoding="utf-8")
        except OSError:
            pass

    def _c(self, code: str, text: str) -> str:
        return f"{code}{text}{RESET}" if self.color else text

    def _read_byte_timeout(self, fd: int, timeout: float) -> bytes:
        r, _, _ = select.select([fd], [], [], timeout)
        if not r:
            return b""
        return os.read(fd, 1)

    def _read_key(self, fd: int) -> str:
        ch = os.read(fd, 1)
        if not ch:
            return "EOF"
        if ch == b"\x1b":
            nxt = self._read_byte_timeout(fd, 0.03)
            if not nxt:
                return "ESC"
            if nxt in (b"\r", b"\n"):
                return "ALT_ENTER"
            if nxt in (b"b", b"B"):
                return "WORD_LEFT"
            if nxt in (b"f", b"F"):
                return "WORD_RIGHT"
            if nxt in (b"[", b"O"):
                seq = bytearray(nxt)
                while len(seq) < 10:
                    b2 = self._read_byte_timeout(fd, 0.02)
                    if not b2:
                        break
                    seq.extend(b2)
                    if 64 <= b2[0] <= 126:
                        break
                s = seq.decode("latin1")
                mapping = {
                    "[A": "UP", "OA": "UP",
                    "[B": "DOWN", "OB": "DOWN",
                    "[C": "RIGHT", "OC": "RIGHT",
                    "[D": "LEFT", "OD": "LEFT",
                    "[1;5C": "WORD_RIGHT", "[5C": "WORD_RIGHT", "[1;3C": "WORD_RIGHT", "[1;9C": "WORD_RIGHT",
                    "[1;5D": "WORD_LEFT", "[5D": "WORD_LEFT", "[1;3D": "WORD_LEFT", "[1;9D": "WORD_LEFT",
                    "[H": "HOME", "OH": "HOME", "[1~": "HOME",
                    "[F": "END", "OF": "END", "[4~": "END",
                    "[3~": "DELETE",
                    "[Z": "SHIFT_TAB",
                }
                return mapping.get(s, "ESC_OTHER")
            return "ESC_OTHER"
        # Decode multi-byte UTF-8 sequence if needed
        b0 = ch[0]
        if b0 >= 0xC0:
            need = 1 if b0 < 0xE0 else (2 if b0 < 0xF0 else 3)
            buf = bytearray(ch)
            for _ in range(need):
                more = self._read_byte_timeout(fd, 0.02)
                if not more:
                    break
                buf.extend(more)
            return buf.decode("utf-8", errors="replace")
        return ch.decode("utf-8", errors="replace")

    def _has_queued_input(self, fd: int, wait_s: float = 0.015) -> bool:
        r, _, _ = select.select([fd], [], [], wait_s)
        return bool(r)

    def _term_width(self) -> int:
        try:
            return max(10, os.get_terminal_size(sys.stdout.fileno()).columns)
        except Exception:
            try:
                return max(10, shutil.get_terminal_size((80, 24)).columns)
            except Exception:
                return 80

    def read_line(self, prompt_symbol: str = "❯") -> str:
        """Read one interactive user prompt (supporting live `/` & `@` popups and multiline)."""
        import termios
        import tty

        fd = sys.stdin.fileno()
        out = sys.stdout
        old_attr = termios.tcgetattr(fd)

        buf = ""
        cursor = 0
        hist_idx = len(self.history)
        hist_saved = ""
        popup_dismissed = False
        sel_idx = 0
        rendered_popup_lines = 0
        prev_cursor_row = 0
        search_mode = False
        search_query = ""
        search_skip = 0
        search_saved_buf = ""
        search_saved_cursor = 0
        theme = self.theme_fn() if self.theme_fn else get_theme("default")
        framed = bool(theme.framed_prompt and self.color)
        prompt_prefix = f"{theme.style(theme.prompt_symbol, prompt_symbol, self.color)} "
        prompt_vis_len = sum(_char_width(c) for c in prompt_symbol) + 1

        def clear_render() -> None:
            """Return cursor to row 0 of the prompt and clear all wrapped input and popup rows."""
            nonlocal rendered_popup_lines, prev_cursor_row
            if prev_cursor_row > 0:
                out.write(f"\033[{prev_cursor_row}A")
            out.write("\r\033[J")
            rendered_popup_lines = 0
            prev_cursor_row = 0

        def render() -> Tuple[str, List[CompletionItem]]:
            nonlocal sel_idx, rendered_popup_lines, prev_cursor_row
            width = self._term_width()
            if prev_cursor_row > 0:
                out.write(f"\033[{prev_cursor_row}A")
            out.write("\r\033[J")

            if search_mode:
                hit = _search_history(self.history, search_query, skip=search_skip)
                matched_text = hit[1] if hit is not None else "(no match)"
                s_prefix = f"(reverse-i-search)'{search_query}': "
                hint_line = theme.style(theme.muted, "  Ctrl-R older match · Enter/Tab accept · Esc cancel"[: width - 1], self.color)
                out.write(theme.style(theme.accent, s_prefix, self.color) + matched_text[: max(0, width - len(s_prefix) - 1)])
                out.write("\r\n\033[2K" + hint_line)
                out.write("\033[1A")
                col = min(width - 1, len(s_prefix) - 3)  # cursor inside `'query'`
                out.write(f"\r\033[{col}C" if col > 0 else "\r")
                rendered_popup_lines = 1
                prev_cursor_row = 0
                out.flush()
                return "", []

            custom_cmds = self.custom_commands_fn() if self.custom_commands_fn else None
            kind, items = (
                ("", [])
                if popup_dismissed
                else get_completions(
                    buf,
                    cursor,
                    self.cwd_fn(),
                    custom_commands=custom_cmds,
                    arg_providers=self.arg_providers,
                )
            )
            if items:
                sel_idx = max(0, min(sel_idx, len(items) - 1))
            else:
                sel_idx = 0

            rows, end_row, cursor_row, cursor_col = _layout_input(prompt_vis_len, buf, cursor, width)
            out.write(prompt_prefix + "\r\n".join(rows))

            rendered_popup_lines = 0
            if items:
                max_rows = self.MAX_POPUP_ROWS
                start = 0
                if sel_idx >= max_rows:
                    start = sel_idx - max_rows + 1
                visible = items[start : start + max_rows]
                hint = "↑↓ select · Tab complete · Enter run · Esc close" if kind in ("slash", "arg") else "↑↓ select · Tab/Enter insert · Esc close"
                lines_to_draw: List[str] = []
                for idx, it in enumerate(visible, start=start):
                    is_sel = idx == sel_idx
                    marker = "▸ " if is_sel else "  "
                    lbl = f"{it.label:22s}"
                    desc = it.description
                    if is_sel:
                        row = "  " + theme.style(theme.accent, marker + lbl, self.color) + (
                            " " + self._c(BOLD, desc[: max(0, width - len(lbl) - 6)]) if desc else ""
                        )
                    else:
                        row = "  " + theme.style(theme.muted, marker + lbl + (" " + desc[: max(0, width - len(lbl) - 6)] if desc else ""), self.color)
                    lines_to_draw.append(row)
                extra = len(items) - len(visible)
                footer = f"  ({extra} more) · {hint}" if extra > 0 else f"  {hint}"
                lines_to_draw.append(theme.style(theme.muted, footer[: width - 1], self.color))
                for ln in lines_to_draw:
                    out.write("\r\n\033[2K" + ln)
                rendered_popup_lines = len(lines_to_draw)
            elif framed:
                rule = gradient_rule(max(8, width - 1), theme.rule_stops, color=self.color)
                left_txt, right_txt = ("/ commands · @ file · Ctrl-R history", "")
                if self.status_footer_fn:
                    try:
                        left_txt, right_txt = self.status_footer_fn()
                    except Exception:
                        pass
                avail = max(10, width - 2)
                if right_txt and len(left_txt) + len(right_txt) + 2 <= avail:
                    gap = " " * (avail - len(left_txt) - len(right_txt))
                    footer_line = (
                        " " + theme.style(theme.muted, left_txt, self.color)
                        + gap
                        + theme.style(theme.secondary, right_txt, self.color)
                    )
                elif right_txt:
                    footer_line = " " + theme.style(theme.secondary, right_txt[:avail], self.color)
                else:
                    footer_line = " " + theme.style(theme.muted, left_txt[:avail], self.color)
                out.write("\r\n\033[2K" + rule)
                out.write("\r\n\033[2K" + footer_line)
                rendered_popup_lines = 2

            # Move cursor from bottom (end_row + rendered_popup_lines) back to (cursor_row, cursor_col)
            up_rows = rendered_popup_lines + (end_row - cursor_row)
            if up_rows > 0:
                out.write(f"\033[{up_rows}A")
            out.write(f"\r\033[{cursor_col}C" if cursor_col > 0 else "\r")
            prev_cursor_row = cursor_row
            out.flush()
            return kind, items

        def apply_item(it: CompletionItem) -> None:
            nonlocal buf, cursor, sel_idx, popup_dismissed
            buf = buf[: it.replace_start] + it.insert + buf[it.replace_end :]
            cursor = it.replace_start + len(it.insert)
            sel_idx = 0
            popup_dismissed = False

        if framed:
            w0 = self._term_width()
            out.write("\n" + gradient_rule(max(8, w0 - 1), theme.rule_stops, color=self.color) + "\n")
        else:
            out.write("\n")
        out.flush()
        try:
            tty.setcbreak(fd)
            while True:
                kind, items = render()
                key = self._read_key(fd)

                if key == "EOF":
                    clear_render()
                    out.write(prompt_prefix + buf + "\n")
                    out.flush()
                    raise EOFError

                if key == "\x03":  # Ctrl-C
                    clear_render()
                    out.flush()
                    raise KeyboardInterrupt

                if key == "\x04":  # Ctrl-D
                    if not buf:
                        clear_render()
                        out.flush()
                        raise EOFError
                    if cursor < len(buf):
                        buf = buf[:cursor] + buf[cursor + 1 :]
                        popup_dismissed = False
                    continue

                if key == "\x12":  # Ctrl-R: reverse incremental history search
                    if not search_mode:
                        search_mode = True
                        search_query = ""
                        search_skip = 0
                        search_saved_buf = buf
                        search_saved_cursor = cursor
                    else:
                        if _search_history(self.history, search_query, skip=search_skip + 1) is not None:
                            search_skip += 1
                        else:
                            search_skip = 0
                    continue

                if search_mode:
                    if key in ("ESC", "\x07"):  # Esc / Ctrl-G cancels search
                        search_mode = False
                        buf = search_saved_buf
                        cursor = search_saved_cursor
                        continue
                    if key in ("\r", "\n", "\t", "LEFT", "RIGHT"):
                        hit = _search_history(self.history, search_query, skip=search_skip)
                        search_mode = False
                        if hit is not None:
                            buf = hit[1]
                            cursor = len(buf)
                            popup_dismissed = True
                        else:
                            buf = search_saved_buf
                            cursor = search_saved_cursor
                        continue
                    if key in ("\x7f", "\x08"):
                        if search_query:
                            search_query = search_query[:-1]
                            search_skip = 0
                        continue
                    if len(key) == 1 and ord(key) >= 32:
                        search_query += key
                        search_skip = 0
                        continue
                    continue

                if key == "ALT_ENTER":
                    buf = buf[:cursor] + "\n" + buf[cursor:]
                    cursor += 1
                    popup_dismissed = False
                    sel_idx = 0
                    continue

                if key == "WORD_LEFT":
                    cursor = _word_left_pos(buf, cursor)
                    continue

                if key == "WORD_RIGHT":
                    cursor = _word_right_pos(buf, cursor)
                    continue

                if key == "ESC":
                    if items:
                        popup_dismissed = True
                    continue

                if key in ("\r", "\n"):
                    # If more bytes are already queued, this is a multi-line paste: keep reading!
                    if self._has_queued_input(fd, 0.015):
                        pasted = [buf]
                        while self._has_queued_input(fd, 0.02):
                            chunk = os.read(fd, 4096).decode("utf-8", errors="replace")
                            if not chunk:
                                break
                            pasted.append(chunk)
                        joined = "".join(pasted[1:]).replace("\r\n", "\n").replace("\r", "\n")
                        full_text = buf + "\n" + joined.rstrip("\n")
                        clear_render()
                        out.write(prompt_prefix + f"[pasted {len(full_text.splitlines())} lines]\n")
                        out.flush()
                        return full_text

                    if items:
                        chosen = items[sel_idx]
                        if kind == "file":
                            apply_item(chosen)
                            continue
                        if kind in ("slash", "arg"):
                            # If user already typed exact command + args, submit as-is; otherwise accept highlighted item
                            if chosen.submit_on_enter:
                                apply_item(chosen)
                                clear_render()
                                out.write(prompt_prefix + buf + "\n")
                                out.flush()
                                self.add_history(buf)
                                return buf
                            apply_item(chosen)
                            continue

                    clear_render()
                    out.write(prompt_prefix + buf + "\n")
                    out.flush()
                    if buf.strip():
                        self.add_history(buf)
                    return buf

                if key == "\t":  # Tab
                    if items:
                        apply_item(items[sel_idx])
                    continue

                if key == "UP":
                    if items:
                        sel_idx = (sel_idx - 1) % len(items)
                    elif self.history and hist_idx > 0:
                        if hist_idx == len(self.history):
                            hist_saved = buf
                        hist_idx -= 1
                        buf = self.history[hist_idx]
                        cursor = len(buf)
                        popup_dismissed = True
                    continue

                if key == "DOWN":
                    if items:
                        sel_idx = (sel_idx + 1) % len(items)
                    elif hist_idx < len(self.history):
                        hist_idx += 1
                        buf = hist_saved if hist_idx == len(self.history) else self.history[hist_idx]
                        cursor = len(buf)
                        popup_dismissed = True
                    continue

                if key == "LEFT":
                    if cursor > 0:
                        cursor -= 1
                    continue

                if key == "RIGHT":
                    if cursor < len(buf):
                        cursor += 1
                    continue

                if key in ("HOME", "\x01"):  # Home / Ctrl-A
                    cursor = 0
                    continue

                if key in ("END", "\x05"):  # End / Ctrl-E
                    cursor = len(buf)
                    continue

                if key == "\x15":  # Ctrl-U: clear before cursor
                    buf = buf[cursor:]
                    cursor = 0
                    popup_dismissed = False
                    continue

                if key == "\x0b":  # Ctrl-K: clear after cursor
                    buf = buf[:cursor]
                    popup_dismissed = False
                    continue

                if key == "\x17":  # Ctrl-W: delete previous word
                    j = cursor
                    while j > 0 and buf[j - 1].isspace():
                        j -= 1
                    while j > 0 and not buf[j - 1].isspace():
                        j -= 1
                    buf = buf[:j] + buf[cursor:]
                    cursor = j
                    popup_dismissed = False
                    continue

                if key in ("\x7f", "\x08"):  # Backspace
                    if cursor > 0:
                        buf = buf[: cursor - 1] + buf[cursor:]
                        cursor -= 1
                        popup_dismissed = False
                    continue

                if key == "DELETE":
                    if cursor < len(buf):
                        buf = buf[:cursor] + buf[cursor + 1 :]
                        popup_dismissed = False
                    continue

                if len(key) == 1 and ord(key) >= 32:
                    buf = buf[:cursor] + key + buf[cursor:]
                    cursor += 1
                    popup_dismissed = False
                    sel_idx = 0
                    continue
        except KeyboardInterrupt:
            clear_render()
            out.flush()
            raise
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_attr)
            except Exception:
                pass
