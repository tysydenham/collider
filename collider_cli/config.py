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
        "orochi_model",
        "orochi_vram_cap_mb",
        "orochi_vram_reserve",
        "ninfer_model",
        "ninfer_args",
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
        "orochi_model",
        "orochi_vram_cap_mb",
        "orochi_vram_reserve",
        "ninfer_model",
        "ninfer_args",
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


# Keys a repository's own `.collider.json` may set without the user trusting that repository. Everything
# else (endpoints, keys, models, tool plugins, MCP servers, approval policy, test commands, profiles, ...)
# can run code or send data somewhere, so it is only applied after an explicit trust step.
REPO_SAFE_KEYS = frozenset(
    {
        "kv",
        "ctx",
        "no_spec",
        "low_vram",
        "no_autostart",
        "unload_on_exit",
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
        "project_instructions",
    }
)
REPO_TRUST_KEYS = KNOWN_CONFIG_KEYS - REPO_SAFE_KEYS
TRUST_STORE_NAME = "trusted_repos.json"

# Per-process trust decisions: repo dir -> trusted? (set by resolve_repo_trust / --trust-repo-config)
_SESSION_TRUST: Dict[str, bool] = {}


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


def _read_config_file(path: Path, warn: Callable[[str], None], *, repo: bool = False) -> Dict[str, Any]:
    """Read one config file. `repo=True` marks a repository-supplied file: no `${ENV}` substitution."""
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
            out[k] = v if repo else _expand_env_str(v)
        elif k == "profiles" and isinstance(v, dict):
            cleaned_profiles: Dict[str, Dict[str, Any]] = {}
            for pname, pval in v.items():
                if not isinstance(pname, str) or not pname.strip() or not isinstance(pval, dict):
                    continue
                pdict: Dict[str, Any] = {}
                for pk, pv in pval.items():
                    if pk not in PROFILE_KEYS:
                        continue
                    pdict[pk] = _expand_env_str(pv) if (pk == "api_key" and isinstance(pv, str) and not repo) else pv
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
    trusted: Optional[bool] = None,
) -> Dict[str, Any]:
    """Load merged user + project configuration (project overrides user).

    A repository's `.collider.json` only contributes `REPO_SAFE_KEYS` unless the repository is trusted
    (`trusted=None` looks the decision up with `is_repo_trusted`). Keys that came from the repository file
    are listed under `_repo_keys` in the result.
    """
    w = warn or _default_warn
    merged = _read_config_file(user_config_path(), w)
    work = Path(cwd or os.getcwd()).expanduser().resolve()
    proj_path = project_config_path(work)
    repo_keys: List[str] = []
    if proj_path is not None and proj_path.resolve() != user_config_path().resolve():
        proj = _read_config_file(proj_path, w, repo=True)
        is_trusted = is_repo_trusted(work) if trusted is None else bool(trusted)
        if not is_trusted:
            proj = {k: v for k, v in proj.items() if k in REPO_SAFE_KEYS}
        repo_keys = sorted(proj)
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
    if repo_keys:
        merged["_repo_keys"] = repo_keys
    return merged


# ---------------------------------------------------------------------------
# Repository config trust
# ---------------------------------------------------------------------------


def trust_store_path() -> Path:
    """Where trusted repository configs are recorded (`~/.config/collider/trusted_repos.json`, mode 0600)."""
    return user_config_path().parent / TRUST_STORE_NAME


def repo_trust_root(cwd: Optional[str | Path] = None) -> Path:
    """The directory a trust decision is keyed by: the enclosing git root, else the working directory."""
    work = Path(cwd or os.getcwd()).expanduser().resolve()
    return find_repo_root(work) or work


def _repo_hook_files(work: Path) -> List[Path]:
    root = find_repo_root(work)
    user_hooks = (user_config_path().parent / "hooks.json").resolve()
    cands: List[Path] = []
    if root is not None and root != work:
        cands.append(root / ".collider" / "hooks.json")
    cands.append(work / ".collider" / "hooks.json")
    out: List[Path] = []
    for c in cands:
        if c.is_file() and c.resolve() != user_hooks and c.resolve() not in [o.resolve() for o in out]:
            out.append(c)
    return out


def repo_sensitive_config(cwd: Optional[str | Path] = None) -> Dict[str, Any]:
    """What the repository's own files ask for that needs trust.

    Returns `{"config_path", "keys": {key: value}, "hook_files": [...], "hooks": [...], "extra_files": [...]}`,
    or an empty dict when the repository asks for nothing that needs trust.
    """
    work = Path(cwd or os.getcwd()).expanduser().resolve()
    keys: Dict[str, Any] = {}
    cfg_path = project_config_path(work)
    extra_files: List[Path] = []
    if cfg_path is not None and cfg_path.resolve() != user_config_path().resolve():
        proj = _read_config_file(cfg_path, lambda _m: None, repo=True)
        keys = {k: v for k, v in proj.items() if k in REPO_TRUST_KEYS}
        if isinstance(keys.get("mcp_config"), str):
            extra_files.append(Path(keys["mcp_config"]))
        for mod in keys.get("tool_modules") or []:
            if isinstance(mod, str) and (mod.endswith(".py") or os.sep in mod or "/" in mod):
                extra_files.append(Path(mod))
    hook_files = _repo_hook_files(work)
    hooks: List[str] = []
    for hf in hook_files:
        try:
            raw = json.loads(hf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(raw, dict):
            for event in ("pre_tool", "post_tool"):
                for item in raw.get(event) or []:
                    if isinstance(item, dict) and str(item.get("command") or "").strip():
                        hooks.append(f"{event} [{item.get('match') or '*'}]: {str(item.get('command')).strip()}")
    if not keys and not hook_files:
        return {}
    return {
        "config_path": str(cfg_path) if cfg_path is not None and keys else None,
        "keys": keys,
        "hook_files": [str(h) for h in hook_files],
        "hooks": hooks,
        "extra_files": [str(p) for p in extra_files],
    }


def repo_config_fingerprint(cwd: Optional[str | Path] = None) -> Optional[str]:
    """SHA-256 over everything trust covers: the trust-gated config values, hook files, and the MCP config
    and tool-module files they point to. Cosmetic edits to `.collider.json` do not change it."""
    import hashlib

    info = repo_sensitive_config(cwd)
    if not info:
        return None
    h = hashlib.sha256()
    h.update(b"keys\0" + json.dumps(info["keys"], sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for f in [*info["hook_files"], *info["extra_files"]]:
        h.update(b"\0file\0" + f.encode("utf-8") + b"\0")
        try:
            h.update(Path(f).read_bytes())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()


def _read_trust_store() -> Dict[str, Any]:
    p = trust_store_path()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    repos = raw.get("repos") if isinstance(raw, dict) else None
    return repos if isinstance(repos, dict) else {}


def _write_trust_store(repos: Dict[str, Any]) -> Path:
    import tempfile

    p = trust_store_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p.parent, 0o700)
    except OSError:
        pass
    text = json.dumps({"version": 1, "repos": repos}, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".trusted_repos.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return p


def record_repo_trust(cwd: Optional[str | Path] = None) -> Optional[Path]:
    """Persist trust for the repository's current trust-gated config (path + content hash)."""
    fp = repo_config_fingerprint(cwd)
    if fp is None:
        return None
    import datetime

    repos = _read_trust_store()
    repos[str(repo_trust_root(cwd))] = {
        "sha256": fp,
        "trusted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    return _write_trust_store(repos)


def set_session_repo_trust(cwd: Optional[str | Path], trusted: bool) -> None:
    """Record a trust decision for this process only."""
    _SESSION_TRUST[str(repo_trust_root(cwd))] = bool(trusted)


def clear_session_repo_trust() -> None:
    """Forget this process's trust decisions (tests, or a long-lived host process)."""
    _SESSION_TRUST.clear()


def is_repo_trusted(cwd: Optional[str | Path] = None) -> bool:
    """True when the repository's trust-gated config may be applied (nothing to trust counts as trusted)."""
    key = str(repo_trust_root(cwd))
    if key in _SESSION_TRUST:
        return _SESSION_TRUST[key]
    fp = repo_config_fingerprint(cwd)
    if fp is None:
        return True
    entry = _read_trust_store().get(key)
    return isinstance(entry, dict) and entry.get("sha256") == fp


def describe_repo_request(info: Dict[str, Any]) -> List[str]:
    """Human-readable lines for the trust prompt (API keys masked)."""
    lines: List[str] = []
    for k, v in sorted((info.get("keys") or {}).items()):
        if k == "api_key":
            shown = "<set>"
        elif k == "profiles" and isinstance(v, dict):
            shown = ", ".join(
                f"{n} -> {p.get('base_url', '(default url)')}" for n, p in v.items() if isinstance(p, dict)
            ) or "{}"
        else:
            shown = json.dumps(v, ensure_ascii=False)
        if len(shown) > 160:
            shown = shown[:157] + "..."
        lines.append(f"{k} = {shown}")
    for hk in info.get("hooks") or []:
        lines.append(f"hook {hk[:180]}")
    return lines


def resolve_repo_trust(
    cwd: Optional[str | Path] = None,
    *,
    trust_flag: bool = False,
    interactive: bool = False,
    ask: Optional[Callable[[str], str]] = None,
    warn: Optional[Callable[[str], None]] = None,
) -> bool:
    """Decide (once per process) whether this repository's trust-gated config and hooks apply.

    `--trust-repo-config` trusts for this run. Otherwise a stored trust entry whose content hash matches
    applies; else an interactive run asks once (a yes is stored), and a non-interactive run ignores the
    gated settings with a one-line warning.
    """
    w = warn or _default_warn
    info = repo_sensitive_config(cwd)
    if not info:
        return True
    if trust_flag:
        set_session_repo_trust(cwd, True)
        return True
    if is_repo_trusted(cwd):
        set_session_repo_trust(cwd, True)
        return True
    root = repo_trust_root(cwd)
    wanted = sorted(info["keys"]) + (["hooks"] if info["hook_files"] else [])
    if interactive and ask is not None:
        lines = describe_repo_request(info)
        question = (
            f"This repository ({root}) has Collider settings that can run commands or send data elsewhere:\n"
            + "".join(f"    {ln}\n" for ln in lines)
            + "Trust and apply them for this repository? [y/N] "
        )
        try:
            ans = (ask(question) or "").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = ""
        if ans in ("y", "yes"):
            try:
                record_repo_trust(cwd)
            except OSError as exc:
                w(f"Could not save repository trust ({exc}); trusting for this run only")
            set_session_repo_trust(cwd, True)
            return True
    set_session_repo_trust(cwd, False)
    hint = (
        "pass --trust-repo-config to apply them for one run"
        if interactive and ask is not None
        else "rerun interactively to review them, or pass --trust-repo-config"
    )
    w(f"Ignoring untrusted repository settings ({', '.join(wanted)}) from {root}; {hint}")
    return False


def load_profiles(
    cwd: Optional[str | Path] = None,
    *,
    warn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return merged named backend profiles from user and project config files."""
    cfg = load_config(cwd, warn=warn)
    profs = cfg.get("profiles")
    return dict(profs) if isinstance(profs, dict) else {}


def _parse_frontmatter(raw: str) -> Tuple[Dict[str, str], str]:
    """Parse lightweight YAML frontmatter (`name`, `description`, including multi-line `>`/`|`)."""
    meta: Dict[str, str] = {}
    body = raw
    if not raw.startswith("---"):
        return meta, body
    lines = raw.splitlines()
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return meta, body

    cur_key: Optional[str] = None
    cur_vals: List[str] = []

    def _flush() -> None:
        nonlocal cur_key, cur_vals
        if cur_key is not None:
            joined = " ".join(v.strip() for v in cur_vals if v.strip()).strip()
            if joined:
                meta[cur_key] = joined
        cur_key = None
        cur_vals = []

    for fline in lines[1:end_idx]:
        if cur_key is not None and (fline.startswith(" ") or fline.startswith("\t") or not fline.strip()):
            if fline.strip():
                cur_vals.append(fline.strip())
            continue
        _flush()
        if ":" not in fline:
            continue
        fk, fv = fline.split(":", 1)
        key = fk.strip().lower()
        val = fv.strip()
        if val in (">", "|", ">-", "|-"):
            cur_key = key
            cur_vals = []
        else:
            val = val.strip("\"'")
            if val:
                meta[key] = val
    _flush()
    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _parse_command_template(path: Path) -> Tuple[str, str]:
    """Parse optional YAML frontmatter (`description: ...`) or leading `# Heading` from a `.md` template."""
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return "", ""
    meta, body = _parse_frontmatter(raw)
    desc = " ".join(meta.get("description", "").split())
    if len(desc) > 96:
        desc = desc[:93].rstrip() + "..."
    if not desc:
        for ln in body.splitlines():
            s = ln.strip()
            if s:
                desc = s.lstrip("#").strip()[:72]
                break
    return desc or f"Run custom template {path.name}", body


_SKILL_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv"})


def _discover_skill_files(base_dir: Path, max_depth: int = 3) -> List[Path]:
    """Find `SKILL.md` files under `base_dir` up to `max_depth` levels deep.

    Supports both flat layouts (`skills/<name>/SKILL.md`) and cloned GitHub skill
    repositories (`skills/<repo>/skills/<name>/SKILL.md`).
    """
    if not base_dir.is_dir():
        return []
    found: List[Path] = []

    def _walk(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for entry in entries:
            if entry.is_file() and entry.name == "SKILL.md" and depth >= 1:
                found.append(entry)
            elif entry.is_dir() and not entry.name.startswith(".") and entry.name not in _SKILL_SKIP_DIRS:
                _walk(entry, depth + 1)

    _walk(base_dir, 0)
    return found


def _skill_command_name(skill_path: Path, meta: Dict[str, str]) -> Optional[str]:
    for cand in (meta.get("name", ""), skill_path.parent.name):
        cleaned = re.sub(r"[\s.]+", "-", cand.strip().lower()).strip("-")
        if cleaned and _SAFE_CMD_NAME_RE.match(cleaned):
            return cleaned
    return None


def load_custom_commands(cwd: Optional[str | Path] = None) -> Dict[str, CustomCommand]:
    """Discover custom `/command` Markdown templates and `SKILL.md` skills from user and project folders.

    Search order (later overrides earlier):
      1. `~/.config/collider/skills/**/SKILL.md`
      2. `~/.config/collider/commands/*.md`
      3. `<git-root>/.collider/skills/**/SKILL.md`
      4. `<git-root>/.collider/commands/*.md`
      5. `<cwd>/.collider/skills/**/SKILL.md` and `<cwd>/.collider/commands/*.md`
    """
    cfg_root = user_config_path().parent
    work = Path(cwd or os.getcwd()).expanduser().resolve()
    root = find_repo_root(work)

    scopes: List[Tuple[str, Path, Path]] = [
        ("user", cfg_root / "skills", cfg_root / "commands"),
    ]
    if root is not None and root != work:
        scopes.append(("project", root / ".collider" / "skills", root / ".collider" / "commands"))
    scopes.append(("project", work / ".collider" / "skills", work / ".collider" / "commands"))

    out: Dict[str, CustomCommand] = {}
    for scope, skills_dir, cmds_dir in scopes:
        skill_source = "skill" if scope == "user" else "project skill"
        for smd in _discover_skill_files(skills_dir):
            try:
                raw = smd.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if not raw:
                continue
            meta, body = _parse_frontmatter(raw)
            if not body:
                continue
            name = _skill_command_name(smd, meta)
            if not name:
                continue
            desc = " ".join(meta.get("description", "").split())
            if len(desc) > 96:
                desc = desc[:93].rstrip() + "..."
            if not desc:
                for ln in body.splitlines():
                    s = ln.strip()
                    if s:
                        desc = s.lstrip("#").strip()[:72]
                        break
            out[name] = CustomCommand(
                name=name,
                description=desc or f"Run skill {name}",
                template=body,
                source=skill_source,
                path=str(smd.resolve()),
            )

        if not cmds_dir.is_dir():
            continue
        try:
            entries = sorted(cmds_dir.glob("*.md"), key=lambda p: p.name.lower())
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
                source=scope,
                path=str(md.resolve()),
            )
    return out


def load_project_instructions(
    cwd: Optional[str | Path] = None,
    *,
    max_bytes: int = DEFAULT_MAX_INSTRUCTION_BYTES,
) -> Tuple[str, List[str]]:
    """Discover global (`~/.config/collider/COLLIDER.md`) and project (`COLLIDER.md`, `AGENTS.md`, `CLAUDE.md`) rules.

    Checks user global `COLLIDER.md`, enclosing git repo root (if inside a git repo), and `cwd`,
    loading at most one matching file per project directory in priority order. Returns `(combined_text, loaded_paths)`.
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

    def _add_file(picked: Path, *, is_global: bool = False) -> None:
        nonlocal used
        real = str(picked.resolve())
        if real in seen_real:
            return
        seen_real.add(real)
        try:
            text = picked.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return
        if not text:
            return
        if is_global:
            try:
                rel_home = picked.resolve().relative_to(Path.home().resolve())
                label = f"~/{rel_home.as_posix()}"
            except ValueError:
                label = str(picked)
        else:
            try:
                label = os.path.relpath(picked, work)
                if label.startswith(".."):
                    label = str(picked)
            except ValueError:
                label = str(picked)
        remaining = budget - used
        if remaining <= 0:
            return
        encoded = text.encode("utf-8")
        if len(encoded) > remaining:
            text = encoded[:remaining].decode("utf-8", errors="ignore").rstrip()
            text += "\n[... truncated to fit project instruction budget ...]"
            used = budget
        else:
            used += len(encoded)
        heading = "Global instructions" if is_global else "Project instructions"
        sections.append(f"## {heading} ({label})\n{text}")
        loaded.append(label)

    global_inst = user_config_path().parent / "COLLIDER.md"
    if global_inst.is_file():
        _add_file(global_inst, is_global=True)

    for d in search_dirs:
        picked: Optional[Path] = None
        for fname in PROJECT_INSTRUCTION_FILES:
            cand = d / fname
            if cand.is_file():
                picked = cand
                break
        if picked is not None:
            _add_file(picked, is_global=False)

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
