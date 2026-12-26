"""Persistent configuration and project instructions loader for Fermion Collider (stdlib only)."""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PROJECT_INSTRUCTION_FILES = ("COLLIDER.md", "AGENTS.md", "CLAUDE.md")
DEFAULT_MAX_INSTRUCTION_BYTES = 12 * 1024
_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SAFE_CMD_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")

KNOWN_CONFIG_KEYS = frozenset(
    {
        "base_url",
        "api_key",
        "model",
        "kv",
        "ctx",
        "no_spec",
        "low_vram",
        "no_autostart",
        "unload_on_exit",
        "strata_profile",
        "effort",
        "temp",
        "top_p",
        "max_tokens",
        "max_steps",
        "show_thinking",
        "show_diff",
        "raw_output",
        "auto_compact_pct",
        "bell_after_s",
        "theme",
        "search_url",
        "test_cmd",
        "all_tools",
        "approval",
        "allow_outside_workspace",
        "tool_modules",
        "mcp_config",
        "project_instructions",
        "profiles",
        "default_profile",
    }
)

PROFILE_KEYS = frozenset(
    {
        "base_url",
        "api_key",
        "model",
        "kv",
        "ctx",
        "no_spec",
        "low_vram",
        "no_autostart",
        "unload_on_exit",
        "strata_profile",
        "effort",
        "temp",
        "top_p",
        "max_tokens",
        "max_steps",
        "show_thinking",
        "show_diff",
        "raw_output",
        "auto_compact_pct",
        "bell_after_s",
        "theme",
        "search_url",
        "test_cmd",
        "all_tools",
        "approval",
        "allow_outside_workspace",
    }
)


def _expand_env_str(value: str) -> str:
    return _ENV_PLACEHOLDER_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)


@dataclass(frozen=True)
class CustomCommand:
    """User- or project-defined `/command` backed by a Markdown prompt template."""

    name: str  # without leading slash, e.g. "review"
    description: str
    template: str
    source: str  # "user" or "project"
    path: str

    def render(self, arguments: str = "") -> str:
        arg_str = (arguments or "").strip()
        if "$ARGUMENTS" in self.template:
            return self.template.replace("$ARGUMENTS", arg_str).strip()
        if arg_str:
            return f"{self.template.strip()}\n\n{arg_str}"
        return self.template.strip()


def user_config_path() -> Path:
    """Path to the user-level config file (`$COLLIDER_CONFIG` or `~/.config/collider/config.json`)."""
    override = os.environ.get("COLLIDER_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "collider" / "config.json"


def find_repo_root(start_dir: str | Path) -> Optional[Path]:
    """Walk upward from `start_dir` looking for `.git`; returns repo root or None."""
    cur = Path(start_dir).expanduser().resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        if (cand / ".git").exists():
            return cand
    return None


def project_config_path(cwd: str | Path) -> Optional[Path]:
    """Locate `.collider.json` in `cwd` or the enclosing git repo root."""
    cur = Path(cwd).expanduser().resolve()
    local = cur / ".collider.json"
    if local.is_file():
        return local
    root = find_repo_root(cur)
    if root is not None and root != cur:
        cand = root / ".collider.json"
        if cand.is_file():
            return cand
    return None


def _default_warn(msg: str) -> None:
    print(f"✗ {msg}", file=sys.stderr, flush=True)


def _read_config_file(path: Path, warn: Callable[[str], None]) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        warn(f"Config {path} is not valid JSON ({exc}); ignoring it")
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        warn(f"Could not read config {path} ({exc}); ignoring it")
        return {}
    if not isinstance(raw, dict):
        warn(f"Config {path} must be a JSON object; ignoring it")
        return {}

    out: Dict[str, Any] = {}
    cfg_dir = path.parent
    for k, v in raw.items():
        if k not in KNOWN_CONFIG_KEYS:
            continue
        if k == "api_key" and isinstance(v, str):
            out[k] = _expand_env_str(v)
        elif k == "profiles" and isinstance(v, dict):
            cleaned_profiles: Dict[str, Dict[str, Any]] = {}
            for pname, pval in v.items():
                if not isinstance(pname, str) or not pname.strip() or not isinstance(pval, dict):
                    continue
                pdict: Dict[str, Any] = {}
                for pk, pv in pval.items():
                    if pk not in PROFILE_KEYS:
                        continue
                    pdict[pk] = _expand_env_str(pv) if pk == "api_key" and isinstance(pv, str) else pv
                if pdict:
                    cleaned_profiles[pname.strip()] = pdict
            out[k] = cleaned_profiles
        elif k == "mcp_config" and isinstance(v, str) and v.strip():
            p = Path(os.path.expanduser(v.strip()))
            out[k] = str(p if p.is_absolute() else (cfg_dir / p).resolve())
        elif k == "tool_modules" and isinstance(v, list):
            resolved: List[str] = []
            for item in v:
                if not isinstance(item, str) or not item.strip():
                    continue
                s = item.strip()
                if s.endswith(".py") or "/" in s or os.sep in s:
                    p = Path(os.path.expanduser(s))
                    resolved.append(str(p if p.is_absolute() else (cfg_dir / p).resolve()))
                else:
                    resolved.append(s)
            out[k] = resolved
        else:
            out[k] = v
    return out


def load_config(
    cwd: Optional[str | Path] = None,
    *,
    warn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Load merged user + project configuration (project overrides user)."""
    w = warn or _default_warn
    merged = _read_config_file(user_config_path(), w)
    work = Path(cwd or os.getcwd()).expanduser().resolve()
    proj_path = project_config_path(work)
    if proj_path is not None and proj_path.resolve() != user_config_path().resolve():
        proj = _read_config_file(proj_path, w)
        if "tool_modules" in merged and "tool_modules" in proj:
            # Combine unique tool modules preserving order: user first, then project.
            combined = list(merged["tool_modules"])
            for m in proj["tool_modules"]:
                if m not in combined:
                    combined.append(m)
            proj = dict(proj, tool_modules=combined)
        if "profiles" in merged and "profiles" in proj:
            merged_profiles = dict(merged["profiles"])
            for pname, pval in proj["profiles"].items():
                base_p = dict(merged_profiles.get(pname) or {})
                base_p.update(pval)
                merged_profiles[pname] = base_p
            proj = dict(proj, profiles=merged_profiles)
        merged.update(proj)
    return merged


def load_profiles(
    cwd: Optional[str | Path] = None,
    *,
    warn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return merged named backend profiles from user and project config files."""
    cfg = load_config(cwd, warn=warn)
    profs = cfg.get("profiles")
    return dict(profs) if isinstance(profs, dict) else {}


def _parse_command_template(path: Path) -> Tuple[str, str]:
    """Parse optional YAML-ish frontmatter (`description: ...`) or leading `# Heading` from a `.md` template."""
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return "", ""
    desc = ""
    body = raw
    if raw.startswith("---"):
        lines = raw.splitlines()
        end_idx = None
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                end_idx = idx
                break
        if end_idx is not None:
            for fline in lines[1:end_idx]:
                if ":" in fline:
                    fk, fv = fline.split(":", 1)
                    if fk.strip().lower() == "description":
                        desc = fv.strip().strip("\"'")
            body = "\n".join(lines[end_idx + 1 :]).strip()
    if not desc:
        for ln in body.splitlines():
            s = ln.strip()
            if s:
                desc = s.lstrip("#").strip()[:72]
                break
    return desc or f"Run custom template {path.name}", body


def load_custom_commands(cwd: Optional[str | Path] = None) -> Dict[str, CustomCommand]:
    """Discover custom `/command` Markdown templates from user and project `commands/` folders.

    Search order (later overrides earlier):
      1. `~/.config/collider/commands/*.md` (or `$XDG_CONFIG_HOME/collider/commands/*.md`)
      2. `<git-root>/.collider/commands/*.md`
      3. `<cwd>/.collider/commands/*.md`
    """
    user_dir = user_config_path().parent / "commands"
    work = Path(cwd or os.getcwd()).expanduser().resolve()
    root = find_repo_root(work)

    dirs: List[Tuple[str, Path]] = [("user", user_dir)]
    if root is not None and root != work:
        dirs.append(("project", root / ".collider" / "commands"))
    dirs.append(("project", work / ".collider" / "commands"))

    out: Dict[str, CustomCommand] = {}
    for source, d in dirs:
        if not d.is_dir():
            continue
        try:
            entries = sorted(d.glob("*.md"), key=lambda p: p.name.lower())
        except OSError:
            continue
        for md in entries:
            if not md.is_file():
                continue
            stem = md.stem.strip().lower()
            if not _SAFE_CMD_NAME_RE.match(stem):
                continue
            try:
                desc, body = _parse_command_template(md)
            except OSError:
                continue
            if not body:
                continue
            out[stem] = CustomCommand(
                name=stem,
                description=desc,
                template=body,
                source=source,
                path=str(md.resolve()),
            )
    return out


def load_project_instructions(
    cwd: Optional[str | Path] = None,
    *,
    max_bytes: int = DEFAULT_MAX_INSTRUCTION_BYTES,
) -> Tuple[str, List[str]]:
    """Discover project instruction markdown files (`COLLIDER.md`, `AGENTS.md`, `CLAUDE.md`).

    Checks the enclosing git repo root (if inside a git repo) and `cwd`, loading at most one
    matching file per directory in priority order. Returns `(combined_text, loaded_paths)`.
    """
    work = Path(cwd or os.getcwd()).expanduser().resolve()
    root = find_repo_root(work)
    search_dirs: List[Path] = []
    if root is not None and root != work:
        search_dirs.append(root)
    search_dirs.append(work)

    seen_real: set[str] = set()
    sections: List[str] = []
    loaded: List[str] = []
    budget = max(512, int(max_bytes))
    used = 0

    for d in search_dirs:
        picked: Optional[Path] = None
        for fname in PROJECT_INSTRUCTION_FILES:
            cand = d / fname
            if cand.is_file():
                picked = cand
                break
        if picked is None:
            continue
        real = str(picked.resolve())
        if real in seen_real:
            continue
        seen_real.add(real)
        try:
            text = picked.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        try:
            label = os.path.relpath(picked, work)
            if label.startswith(".."):
                label = str(picked)
        except ValueError:
            label = str(picked)
        remaining = budget - used
        if remaining <= 0:
            break
        encoded = text.encode("utf-8")
        if len(encoded) > remaining:
            text = encoded[:remaining].decode("utf-8", errors="ignore").rstrip()
            text += "\n[... truncated to fit project instruction budget ...]"
            used = budget
        else:
            used += len(encoded)
        sections.append(f"## Project instructions ({label})\n{text}")
        loaded.append(label)

    return "\n\n".join(sections), loaded


def save_user_config_updates(updates: Dict[str, Any]) -> Path:
    """Merge `updates` into the user's `config.json` atomically while preserving existing settings."""
    import tempfile

    cfg_path = user_config_path()
    existing: Dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                existing = raw
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            existing = {}
    for k, v in updates.items():
        if k in KNOWN_CONFIG_KEYS:
            existing[k] = v
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(existing, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=str(cfg_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, cfg_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return cfg_path
