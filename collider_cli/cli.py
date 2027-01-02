"""Fermion Collider command line (`collider`), the open-source agent interface for Neutrino-2.

Connects to any OpenAI-compatible local server (default: http://127.0.0.1:8000/v1)
or auto-spawns `fermion serve neutrino-2` from `pip install fermion-research`.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from typing import List, Optional

from . import __version__
from .agent import APPROVAL_CHOICES, EFFORT_CHOICES, run_agent_session
from .client import (
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    KV_PUBLIC_CHOICES,
    ColliderClient,
    _is_loopback,
    ensure_local_server,
    find_fermion_command,
    find_local_fermion_pid,
    kv_display_label,
    local_cache_label,
    stop_local_server,
    unload_other_local_profiles,
)
from .config import load_config, load_custom_commands, load_profiles, load_project_instructions, resolve_repo_trust
from .hooks import load_hooks
from .mcp import MCPServerBridge, load_mcp_servers_from_config
from .sessions import latest_session, load_session
from .theme import THEME_CHOICES
from .tools import ToolRegistry, get_background_manager, register_builtin_tools

_KNOWN_SUBCMDS = {"cli", "agent", "voice", "chat", "tools", "status", "doctor", "stop"}


class _VersionAction(argparse.Action):
    """`--version`: the version, plus one line when PyPI has a newer release (checked at most once a day;
    FERMION_NO_UPDATE_CHECK=1 or HF_HUB_OFFLINE=1 turn the check off)."""

    def __call__(self, parser, namespace, values, option_string=None):
        print(f"Fermion Collider {__version__}")
        from .update import newer_note

        note = newer_note()
        if note:
            print(note)
        parser.exit()


def _build_registry(
    *,
    no_tools: bool,
    all_tools: bool,
    tool_modules: List[str],
    mcp_config: Optional[str],
    mcp_expand_env: bool = True,
) -> tuple[Optional[ToolRegistry], List[MCPServerBridge]]:
    bridges: List[MCPServerBridge] = []
    if no_tools and not tool_modules and not mcp_config:
        return None, bridges
    reg = ToolRegistry()
    if not no_tools:
        register_builtin_tools(reg, include_extra=all_tools)
    for mod in tool_modules:
        reg.load_plugin_module(mod)
    if mcp_config:
        bridges.extend(load_mcp_servers_from_config(mcp_config, reg, expand_env=mcp_expand_env))
    return reg, bridges


def _add_shared_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--base-url",
        default=os.environ.get("COLLIDER_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
        help=f"OpenAI-compatible API base URL (default: {DEFAULT_BASE_URL})",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("COLLIDER_API_KEY") or os.environ.get("OPENAI_API_KEY") or DEFAULT_API_KEY,
        help="Bearer API key (default: fermion-local)",
    )
    p.add_argument(
        "--model",
        default=os.environ.get("COLLIDER_MODEL") or DEFAULT_MODEL,
        help=f"Model ID to request (default: {DEFAULT_MODEL})",
    )
    p.add_argument(
        "--kv",
        default="auto",
        choices=list(KV_PUBLIC_CHOICES),
        help=(
            "KV cache mode when auto-starting `fermion serve`: "
            "auto (default; Apple silicon: Balanced for 32K/65K, Compact at 131K; NVIDIA: BF16 or 4-bit), "
            "compact, balanced, fp16 (standard uncompressed BF16/FP16), fkv5 (opt-in, NVIDIA Ampere or newer: "
            "Fermion-KV v5, 17%% smaller than the 4-bit cache)"
        ),
    )
    p.add_argument(
        "--ctx",
        default=None,
        help="Context window when auto-starting `fermion serve` (e.g. 32k, 65k, 131k)",
    )
    p.add_argument(
        "--no-spec",
        action="store_true",
        help="Disable speculative decoding (the draft head) when auto-starting `fermion serve`; output is the same either way",
    )
    p.add_argument(
        "--low-vram",
        action="store_true",
        help="Optimize auto-started `fermion serve` for 8 GB GPUs (--parallel 1, --no-spec, --kv compact, capped prefill attention chunks, 32K default ctx)",
    )
    p.add_argument(
        "--no-autostart",
        action="store_true",
        help="Do not auto-spawn `fermion serve`; require an already-running server",
    )
    p.add_argument(
        "--unload-on-exit",
        action="store_true",
        help="Unload model / stop local server on exit even if it was already running before Collider started",
    )
    p.add_argument("--effort", default="medium", choices=list(EFFORT_CHOICES), help="Reasoning effort: none, low, medium, high, xhigh (default: medium)")
    p.add_argument("--temp", type=float, default=0.4, help="Sampling temperature (default: 0.4)")
    p.add_argument("--max-tokens", type=int, default=16384, help="Max completion tokens (default: 16384)")
    p.add_argument("--max-steps", type=int, default=50,
                   help="Most tool steps in one turn before Collider asks the model to wrap up (default: 50)")
    p.add_argument("--hide-thinking", dest="show_thinking", action="store_false",
                   help="Do not show the model's thinking (shown dimmed by default; /think toggles it)")
    p.add_argument("--show-thinking", dest="show_thinking", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(show_thinking=True)
    p.add_argument("--system", default=None, help="Custom system prompt")
    p.add_argument("--no-tools", action="store_true", help="Disable the built-in local tools (chat only)")
    p.add_argument("--all-tools", action="store_true", help="Enable extra tools (glob_files, web_fetch, delete_file, move_file)")
    p.add_argument("--no-diff", dest="show_diff", action="store_false",
                   help="Do not print colored unified diffs on file edits (/diff toggles it)")
    p.set_defaults(show_diff=True)
    p.add_argument("--raw", dest="raw_output", action="store_true",
                   help="Disable ANSI Markdown formatting in interactive output")
    p.add_argument(
        "--theme",
        default="default",
        choices=list(THEME_CHOICES),
        help="Color theme for interactive output: default, cyberpunk, neon, ocean, mono",
    )
    p.add_argument("--no-bell", dest="bell_after_s", action="store_const", const=0.0,
                   help="Disable terminal bell notification after long turns")
    p.set_defaults(bell_after_s=15.0)
    p.add_argument(
        "--approval",
        default="workspace",
        choices=list(APPROVAL_CHOICES),
        help=(
            "Approval policy for mutating actions: workspace (default: prompt only for writes outside the workspace), "
            "edits (auto-approve in-workspace file edits, prompt on risky/mutating shell commands), "
            "ask (prompt before every file write/edit and shell command)"
        ),
    )
    p.add_argument("--allow-outside-workspace", action="store_true",
                   help="Let tools change files outside the current directory without asking")
    p.add_argument(
        "--tool-module",
        action="append",
        default=[],
        metavar="PATH_OR_MODULE",
        help="Load custom Python tool plugin (repeatable; module defines register_tools(registry))",
    )
    p.add_argument(
        "--mcp-config",
        default=None,
        metavar="JSON_PATH",
        help="Attach stdio MCP servers defined in an mcpServers JSON config file",
    )
    p.add_argument(
        "--continue",
        dest="continue_session",
        action="store_true",
        help="Resume the most recent saved session for the current directory",
    )
    p.add_argument(
        "--resume",
        default=None,
        metavar="SESSION",
        help="Resume a saved session by ID, prefix, or name",
    )
    p.add_argument(
        "--profile",
        default=None,
        metavar="NAME",
        help="Use a named backend profile from ~/.config/collider/config.json or .collider.json",
    )
    p.add_argument(
        "--no-config",
        action="store_true",
        help="Ignore user (~/.config/collider/config.json) and project (.collider.json) config files",
    )
    p.add_argument(
        "--no-project-instructions",
        action="store_true",
        help="Do not auto-load COLLIDER.md, AGENTS.md, or CLAUDE.md into the system prompt",
    )
    p.add_argument(
        "--no-hooks",
        action="store_true",
        help="Do not load pre/post-tool shell hooks from hooks.json",
    )
    p.add_argument(
        "--trust-repo-config",
        action="store_true",
        help=(
            "Apply this repository's .collider.json endpoint/tool/approval settings and .collider/hooks.json "
            "for this run without asking (by default they need a one-time interactive trust)"
        ),
    )
    p.add_argument(
        "--search-url",
        default=None,
        metavar="URL",
        help="Search endpoint for the web_search tool (SearXNG-style JSON API; default DuckDuckGo Lite)",
    )
    p.add_argument(
        "--use-session-cwd",
        action="store_true",
        help="With --resume/--continue, switch the workspace to the folder the session was saved in",
    )
    p.add_argument(
        "--voice",
        action="store_true",
        help="Start in full-duplex hands-free voice mode (PipeWire AEC3 + Silero-VAD + Phonon-2.5-en + Kokoro)",
    )
    p.add_argument(
        "--voice-name",
        default="af_heart",
        metavar="VOICE",
        help="Kokoro TTS voice name (default: af_heart; use `/voice list` in session)",
    )
    p.add_argument(
        "--voice-speed",
        type=float,
        default=1.05,
        metavar="SPEED",
        help="Kokoro TTS speaking speed (default: 1.05)",
    )
    p.add_argument(
        "--voice-ptt",
        action="store_true",
        help="Use manual Push-to-Talk instead of hands-free full-duplex barge-in",
    )
    p.add_argument(
        "--no-aec",
        action="store_true",
        help="Disable PipeWire WebRTC acoustic echo cancellation in voice mode",
    )
    p.add_argument(
        "--voice-wake",
        default="aria",
        metavar="WORD",
        help="Wake word in hands-free voice mode (default: aria; pass 'off' to disable)",
    )
    p.add_argument(
        "--voice-wake-window",
        type=float,
        default=20.0,
        metavar="SECS",
        help="Seconds after Aria speaks to accept follow-ups without repeating wake word (0 = strict)",
    )
    p.add_argument(
        "--voice-stt",
        choices=["parakeet", "whisper", "phonon"],
        default="parakeet",
        help="Speech-to-text engine (default: parakeet NVIDIA Parakeet TDT 0.6B v2)",
    )
    p.add_argument(
        "--voice-stt-model",
        default="distil-large-v3",
        metavar="MODEL",
        help="Whisper model when --voice-stt=whisper (default: distil-large-v3; also large-v3-turbo, small.en)",
    )


def build_parser() -> argparse.ArgumentParser:
    class _P(argparse.ArgumentParser):  # options by full name only (no prefix matching), subcommands included
        def __init__(self, *a, **k):
            k.setdefault("allow_abbrev", False)
            super().__init__(*a, **k)

    ap = _P(
        prog="collider",
        description=(
            f"Fermion Collider v{__version__} (Apache-2.0): the open-source agent interface for Neutrino-2, "
            "also for OpenAI-compatible servers (http://127.0.0.1:8000/v1), with extensible Python tools and MCP support."
        ),
    )
    ap.add_argument("--version", action=_VersionAction, nargs=0, help="show the version (and whether a newer release exists) and exit")
    sub = ap.add_subparsers(dest="cmd", metavar="{cli,voice,chat,tools,status,doctor,stop}")

    p_cli = sub.add_parser("cli", help="Interactive or one-shot local agent session with tools")
    _add_shared_args(p_cli)
    p_cli.add_argument("prompt", nargs="*", help="Optional one-shot prompt (omit for interactive REPL)")

    # Backward-compatible hidden alias `agent` -> `cli`
    p_ag = sub.add_parser("agent")
    _add_shared_args(p_ag)
    p_ag.add_argument("prompt", nargs="*", help="Optional one-shot prompt")

    p_voice = sub.add_parser("voice", help="Full-duplex hands-free voice agent session (Phonon-2.5-en + Kokoro + tools)")
    _add_shared_args(p_voice)
    p_voice.set_defaults(voice=True)
    p_voice.add_argument("prompt", nargs="*", help="Optional initial prompt")

    p_chat = sub.add_parser("chat", help="Plain streaming terminal chat without local tools")
    _add_shared_args(p_chat)
    p_chat.set_defaults(no_tools=True)
    p_chat.add_argument("prompt", nargs="*", help="Optional one-shot message")

    p_tools = sub.add_parser("tools", help="List built-in, plugin, and MCP tools (with optional JSON schemas)")
    p_tools.add_argument("--all-tools", action="store_true", help="Include optional extra tools")
    p_tools.add_argument("--tool-module", action="append", default=[], metavar="PATH_OR_MODULE")
    p_tools.add_argument("--mcp-config", default=None, metavar="JSON_PATH")
    p_tools.add_argument("--json", action="store_true", help="Print OpenAI function tool schemas as JSON")

    p_stat = sub.add_parser("status", help="Check live status of the local OpenAI server")
    p_stat.add_argument(
        "--base-url",
        default=os.environ.get("COLLIDER_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
    )
    p_stat.add_argument("--api-key", default=os.environ.get("COLLIDER_API_KEY") or DEFAULT_API_KEY)
    p_stat.add_argument("--model", default=os.environ.get("COLLIDER_MODEL") or DEFAULT_MODEL)
    p_stat.add_argument("--json", action="store_true")

    p_doc = sub.add_parser("doctor", help="Check Python environment, `fermion` runtime availability, and local server")
    p_doc.add_argument(
        "--base-url",
        default=os.environ.get("COLLIDER_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
    )
    p_doc.add_argument("--api-key", default=os.environ.get("COLLIDER_API_KEY") or DEFAULT_API_KEY)
    p_doc.add_argument("--model", default=os.environ.get("COLLIDER_MODEL") or DEFAULT_MODEL)
    p_doc.add_argument("--json", action="store_true")

    p_stop = sub.add_parser("stop", help="Stop a running local fermion serve or unload Ollama models from GPU")
    p_stop.add_argument(
        "--base-url",
        default=os.environ.get("COLLIDER_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
    )
    p_stop.add_argument("--api-key", default=os.environ.get("COLLIDER_API_KEY") or DEFAULT_API_KEY)
    p_stop.add_argument("--model", default=os.environ.get("COLLIDER_MODEL") or DEFAULT_MODEL)
    p_stop.add_argument("--profile", default=None, metavar="NAME", help="Use a named backend profile from config")
    p_stop.add_argument("--no-config", action="store_true", help="Ignore config files")
    p_stop.add_argument("--trust-repo-config", action="store_true",
                        help="Apply this repository's .collider.json backend settings without asking")
    p_stop.add_argument("--json", action="store_true")

    return ap


def _cmd_tools(args) -> int:
    try:
        reg, bridges = _build_registry(
            no_tools=False,
            all_tools=bool(args.all_tools),
            tool_modules=list(args.tool_module or []),
            mcp_config=args.mcp_config,
        )
    except RuntimeError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 1
    try:
        if args.json:
            print(json.dumps(reg.openai_schemas() if reg else [], indent=2))
            return 0
        print(f"\nRegistered Collider Tools ({len(reg.list_tools()) if reg else 0}):")
        if reg:
            for spec in reg.list_tools():
                print(f"  - {spec.name:20s} [{spec.source:12s}] {spec.description}")
        print()
        return 0
    finally:
        for b in bridges:
            b.close()


def _cmd_status(args) -> int:
    client = ColliderClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
    st = client.status(timeout=1.5)
    if args.json:
        print(json.dumps(st if st else {"status": "stopped", "base_url": client.base_url}, indent=2))
        return 0 if st else 1
    if not st:
        print(f"● STOPPED  No server responding at {client.base_url}")
        print("  Start locally: fermion serve neutrino-2")
        return 1
    print(f"● RUNNING  {client.base_url} (model={st.get('model', client.model)})")
    if st.get("kv_label"):
        print(f"  KV Cache : {st.get('kv_label')} · {st.get('max_seq', '?')} ctx")
    if st.get("phys_footprint_gb") is not None:
        print(f"  RAM      : {float(st['phys_footprint_gb']):.2f} GB physical")
    return 0


def _neutrino2_engine_check(fermion_cmd: Optional[List[str]], timeout: float = 120.0) -> tuple[Optional[bool], str]:
    """Ask `fermion doctor --json` whether Neutrino-2 can run on this machine.

    Returns (True, detail) when it can, (False, reason) when it cannot, (None, detail) when unknown.
    """
    if not fermion_cmd:
        return None, "fermion-research is not installed"
    try:
        proc = subprocess.run(
            [*fermion_cmd, "doctor", "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, "`fermion doctor` did not finish"
    except OSError as exc:
        return None, f"could not run `fermion doctor`: {exc}"
    out = proc.stdout or ""
    try:
        rep = json.loads(out[out.find("{"):]) if "{" in out else None
    except json.JSONDecodeError:
        rep = None
    if not isinstance(rep, dict):
        return None, "`fermion doctor` gave no report"
    checks = {c.get("check"): c for c in rep.get("checks") or [] if isinstance(c, dict)}
    for name in ("neutrino2_runtime", "neutrino2_dylib"):
        c = checks.get(name)
        if c is None:
            continue
        detail = str(c.get("detail") or "")
        if c.get("status") == "unavailable" or not c.get("ok"):
            reason = detail
            if reason.lower().startswith("not available:"):
                reason = reason.split(":", 1)[1].strip()
            reason = reason.replace(" (speech models still work)", "")
            return False, reason or "the Neutrino-2 engine is not available"
        return True, detail
    return None, "`fermion doctor` did not report the Neutrino-2 engine"


def _cmd_doctor(args) -> int:
    client = ColliderClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
    fermion_cmd = find_fermion_command()
    st = client.status(timeout=1.0)
    checks = [{"check": "python", "ok": sys.version_info >= (3, 10), "detail": f"Python {sys.version.split()[0]}"}]

    if st:
        checks.append({
            "check": "local_api",
            "ok": True,
            "detail": f"reachable at {client.base_url} ({st.get('kv_label', st.get('model', 'ok'))})",
        })
    else:
        checks.append({
            "check": "local_api",
            "ok": True,
            "status": "idle",
            "detail": f"no server at {client.base_url} yet (Collider starts `fermion serve {client.model}` when needed)",
        })

    if fermion_cmd:
        where = fermion_cmd[0] if len(fermion_cmd) == 1 else f"{fermion_cmd[0]} (Python module)"
        checks.append({"check": "fermion_runtime", "ok": True, "detail": f"found: {where}"})
    else:
        checks.append({
            "check": "fermion_runtime",
            "ok": bool(st),
            "detail": "not installed (install with `pip install -U fermion-research`)"
            + (", but a server is already running" if st else ""),
        })

    if not st:
        eng_ok, eng_detail = _neutrino2_engine_check(fermion_cmd)
        if eng_ok is True:
            checks.append({"check": "neutrino2_engine", "ok": True, "detail": eng_detail})
        elif eng_ok is False:
            checks.append({
                "check": "neutrino2_engine",
                "ok": False,
                "detail": f"Neutrino-2 cannot run on this machine: {eng_detail}. "
                          "Use --base-url to point Collider at an OpenAI-compatible server elsewhere.",
            })
        elif fermion_cmd:
            checks.append({"check": "neutrino2_engine", "ok": False, "detail": eng_detail})

    checks.append({
        "check": "kv_modes",
        "ok": True,
        "detail": (
            ", ".join(f"{k}={kv_display_label(k)}" for k in KV_PUBLIC_CHOICES)
            if not local_cache_label("fp16").startswith("BF16")
            else "NVIDIA GPU: auto = BF16 or Fermion-KV 4-bit, whichever fits the context and more conversations at once; "
                 "compact/balanced = Fermion-KV 4-bit; fp16 = BF16"
        ),
    })
    all_ok = all(c["ok"] for c in checks)
    if args.json:
        print(json.dumps({"ok": all_ok, "version": __version__, "checks": checks}, indent=2))
        return 0 if all_ok else 1
    print(f"\nFermion Collider Doctor v{__version__}")
    for c in checks:
        mark = "-" if c.get("status") == "idle" else ("✓" if c["ok"] else "✗")
        print(f"  {mark} {c['check']:16s} {c['detail']}")
    print()
    return 0 if all_ok else 1


def _stdin_is_interactive() -> bool:
    try:
        return bool(sys.stdin and sys.stdin.isatty() and sys.stderr and sys.stderr.isatty())
    except (AttributeError, ValueError):
        return False


def _ask_on_tty(question: str) -> str:
    sys.stderr.write(question)
    sys.stderr.flush()
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line


def _explicit_cli_dests(parser: argparse.ArgumentParser, raw: List[str], cmd: str) -> set[str]:
    """Return destination names for CLI flags explicitly passed in `raw`."""
    sub = None
    for act in parser._actions:
        if isinstance(act, argparse._SubParsersAction):
            sub = act.choices.get(cmd)
            break
    if sub is None:
        return set()
    opt_to_dest: dict[str, str] = {}
    for act in sub._actions:
        for opt in act.option_strings:
            opt_to_dest[opt] = act.dest
    explicit: set[str] = set()
    for tok in raw:
        if tok == "--":
            break
        if not tok.startswith("-"):
            continue
        opt = tok.split("=", 1)[0]
        if opt in opt_to_dest:
            explicit.add(opt_to_dest[opt])
    return explicit


def _apply_config(
    parser: argparse.ArgumentParser,
    raw: List[str],
    args: argparse.Namespace,
    cwd: Optional[str] = None,
) -> None:
    """Apply user/project config values with precedence: CLI > env > project config > user config > defaults."""
    if getattr(args, "search_url", None):
        os.environ["COLLIDER_SEARCH_URL"] = str(args.search_url).strip()
    if getattr(args, "no_config", False):
        if getattr(args, "profile", None):
            raise RuntimeError(f"Cannot use --profile {args.profile!r} together with --no-config.")
        return
    work = cwd or os.getcwd()
    resolve_repo_trust(
        work,
        trust_flag=bool(getattr(args, "trust_repo_config", False)),
        interactive=_stdin_is_interactive(),
        ask=_ask_on_tty,
    )
    cfg = load_config(work)
    repo_keys = set(cfg.pop("_repo_keys", []) or [])
    selected_profile = getattr(args, "profile", None) or cfg.get("default_profile")
    profs = cfg.get("profiles") if isinstance(cfg.get("profiles"), dict) else {}
    if selected_profile:
        if selected_profile not in profs:
            avail = ", ".join(sorted(profs)) or "none"
            raise RuntimeError(f"Unknown profile {selected_profile!r}. Available profiles: {avail}")
        merged_cfg = dict(cfg)
        merged_cfg.update(profs[selected_profile])
        cfg = merged_cfg
        args.profile = selected_profile
    if not cfg:
        return
    explicit = _explicit_cli_dests(parser, raw, str(args.cmd or ""))

    def can_set(dest: str, env_vars: tuple[str, ...] = ()) -> bool:
        if dest in explicit:
            return False
        if any(os.environ.get(v) for v in env_vars):
            return False
        return True

    if "base_url" in cfg and isinstance(cfg["base_url"], str) and can_set("base_url", ("COLLIDER_BASE_URL", "OPENAI_BASE_URL")):
        args.base_url = cfg["base_url"]
    if "api_key" in cfg and isinstance(cfg["api_key"], str) and can_set("api_key", ("COLLIDER_API_KEY", "OPENAI_API_KEY")):
        args.api_key = cfg["api_key"]
    if "model" in cfg and isinstance(cfg["model"], str) and can_set("model", ("COLLIDER_MODEL",)):
        args.model = cfg["model"]
    if "kv" in cfg and cfg["kv"] in KV_PUBLIC_CHOICES and can_set("kv"):
        args.kv = cfg["kv"]
    if "ctx" in cfg and cfg["ctx"] is not None and can_set("ctx"):
        args.ctx = str(cfg["ctx"])
    if "no_spec" in cfg and isinstance(cfg["no_spec"], bool) and can_set("no_spec"):
        args.no_spec = cfg["no_spec"]
    if "low_vram" in cfg and isinstance(cfg["low_vram"], bool) and can_set("low_vram"):
        args.low_vram = cfg["low_vram"]
    if "no_autostart" in cfg and isinstance(cfg["no_autostart"], bool) and can_set("no_autostart"):
        args.no_autostart = cfg["no_autostart"]
    if "unload_on_exit" in cfg and isinstance(cfg["unload_on_exit"], bool) and can_set("unload_on_exit"):
        args.unload_on_exit = cfg["unload_on_exit"]
    if "strata_profile" in cfg and isinstance(cfg["strata_profile"], str) and cfg["strata_profile"].strip():
        args.strata_profile = cfg["strata_profile"].strip()
    if "orochi_model" in cfg and isinstance(cfg["orochi_model"], str) and cfg["orochi_model"].strip():
        args.orochi_model = cfg["orochi_model"].strip()
    if "orochi_vram_cap_mb" in cfg and isinstance(cfg["orochi_vram_cap_mb"], (int, float)) and cfg["orochi_vram_cap_mb"] > 0:
        args.orochi_vram_cap_mb = int(cfg["orochi_vram_cap_mb"])
    if "orochi_vram_reserve" in cfg and isinstance(cfg["orochi_vram_reserve"], (int, float)) and cfg["orochi_vram_reserve"] > 0:
        args.orochi_vram_reserve = float(cfg["orochi_vram_reserve"])
    if "ninfer_model" in cfg and isinstance(cfg["ninfer_model"], str) and cfg["ninfer_model"].strip():
        args.ninfer_model = cfg["ninfer_model"].strip()
    if "ninfer_args" in cfg and isinstance(cfg["ninfer_args"], list):
        args.ninfer_args = [str(x) for x in cfg["ninfer_args"] if str(x).strip()]
    if "effort" in cfg and cfg["effort"] in EFFORT_CHOICES and can_set("effort"):
        args.effort = cfg["effort"]
    if "temp" in cfg and isinstance(cfg["temp"], (int, float)) and can_set("temp"):
        args.temp = float(cfg["temp"])
    if "top_p" in cfg and isinstance(cfg["top_p"], (int, float)):
        args.top_p = float(cfg["top_p"])
    if "max_tokens" in cfg and isinstance(cfg["max_tokens"], int) and cfg["max_tokens"] > 0 and can_set("max_tokens"):
        args.max_tokens = cfg["max_tokens"]
    if "max_steps" in cfg and isinstance(cfg["max_steps"], int) and cfg["max_steps"] > 0 and can_set("max_steps"):
        args.max_steps = cfg["max_steps"]
    if "show_thinking" in cfg and isinstance(cfg["show_thinking"], bool) and can_set("show_thinking"):
        args.show_thinking = cfg["show_thinking"]
    if "show_diff" in cfg and isinstance(cfg["show_diff"], bool) and can_set("show_diff"):
        args.show_diff = cfg["show_diff"]
    if "raw_output" in cfg and isinstance(cfg["raw_output"], bool) and can_set("raw_output"):
        args.raw_output = cfg["raw_output"]
    if "theme" in cfg and cfg["theme"] in THEME_CHOICES and can_set("theme"):
        args.theme = str(cfg["theme"])
    if "search_url" in cfg and isinstance(cfg["search_url"], str) and cfg["search_url"].strip():
        if not os.environ.get("COLLIDER_SEARCH_URL"):
            os.environ["COLLIDER_SEARCH_URL"] = cfg["search_url"].strip()
    if "test_cmd" in cfg and isinstance(cfg["test_cmd"], str) and cfg["test_cmd"].strip():
        args.test_cmd = cfg["test_cmd"].strip()
    if "bell_after_s" in cfg and isinstance(cfg["bell_after_s"], (int, float)) and cfg["bell_after_s"] >= 0 and can_set("bell_after_s"):
        args.bell_after_s = float(cfg["bell_after_s"])
    if "auto_compact_pct" in cfg and isinstance(cfg["auto_compact_pct"], (int, float)):
        v_acp = float(cfg["auto_compact_pct"])
        args.auto_compact_pct = v_acp if 50.0 <= v_acp <= 98.0 else None
    if "all_tools" in cfg and isinstance(cfg["all_tools"], bool) and can_set("all_tools"):
        args.all_tools = cfg["all_tools"]
    if "approval" in cfg and cfg["approval"] in APPROVAL_CHOICES and can_set("approval"):
        args.approval = cfg["approval"]
    if "allow_outside_workspace" in cfg and isinstance(cfg["allow_outside_workspace"], bool) and can_set("allow_outside_workspace"):
        args.allow_outside_workspace = cfg["allow_outside_workspace"]
    if "mcp_config" in cfg and isinstance(cfg["mcp_config"], str) and can_set("mcp_config"):
        args.mcp_config = cfg["mcp_config"]
        # repository-supplied MCP configs never get `${ENV_VAR}` filled in
        args.mcp_config_from_repo = "mcp_config" in repo_keys
    if "project_instructions" in cfg and isinstance(cfg["project_instructions"], bool) and can_set("no_project_instructions"):
        args.no_project_instructions = not cfg["project_instructions"]
    if "tool_modules" in cfg and isinstance(cfg["tool_modules"], list):
        merged_mods = list(cfg["tool_modules"])
        for m in list(getattr(args, "tool_module", None) or []):
            if m not in merged_mods:
                merged_mods.append(m)
        args.tool_module = merged_mods


def _cmd_stop(args) -> int:
    client = ColliderClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
    try:
        res = stop_local_server(client, strata_profile=getattr(args, "strata_profile", None))
    finally:
        client.close()
    if getattr(args, "json", False):
        print(json.dumps(res, indent=2))
        return 0 if res.get("stopped") else 1
    mark = "✓" if res.get("stopped") else "•"
    print(f"{mark} {res.get('message', '')}")
    return 0 if res.get("stopped") else 1


def _cmd_run(args) -> int:
    client = ColliderClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
    prompt_text = " ".join(args.prompt).strip() if getattr(args, "prompt", None) else None
    managed = None
    bridges: List[MCPServerBridge] = []

    def _on_term(signum, _frame):
        raise SystemExit(128 + int(signum))

    for _sig in ("SIGTERM", "SIGHUP", "SIGQUIT"):
        if hasattr(signal, _sig):
            try:
                signal.signal(getattr(signal, _sig), _on_term)
            except (ValueError, OSError):
                pass
    try:
        resumed = None
        if getattr(args, "resume", None):
            resumed = load_session(args.resume, cwd=os.getcwd())
        elif getattr(args, "continue_session", False):
            resumed = latest_session(cwd=os.getcwd())
            if resumed is None:
                raise RuntimeError(f"No saved session found for {os.getcwd()}.")

        # The workspace (the folder tools may change without asking) is the folder Collider was started in.
        # A session saved in another folder only moves it there with --use-session-cwd.
        workspace_cwd = os.getcwd()
        if resumed and resumed.get("cwd"):
            rec_cwd = str(resumed["cwd"]).strip()
            if rec_cwd and os.path.realpath(rec_cwd) != os.path.realpath(workspace_cwd):
                if getattr(args, "use_session_cwd", False) and os.path.isdir(rec_cwd):
                    workspace_cwd = os.path.realpath(rec_cwd)
                    print(f"[collider] Workspace switched to the session's folder: {workspace_cwd}", file=sys.stderr)
                    if not getattr(args, "no_config", False):
                        resolve_repo_trust(
                            workspace_cwd,
                            trust_flag=bool(getattr(args, "trust_repo_config", False)),
                            interactive=_stdin_is_interactive(),
                            ask=_ask_on_tty,
                        )
                else:
                    print(
                        f"[collider] Note: this session was saved in {rec_cwd}; the workspace stays {workspace_cwd} "
                        "(pass --use-session-cwd to switch).",
                        file=sys.stderr,
                    )

        proj_text = None
        proj_sources: List[str] = []
        if args.system is None and not getattr(args, "no_project_instructions", False):
            proj_text, proj_sources = load_project_instructions(workspace_cwd)

        profiles = {} if getattr(args, "no_config", False) else load_profiles(workspace_cwd)
        custom_cmds = load_custom_commands(workspace_cwd)
        hooks = None if (getattr(args, "no_hooks", False) or getattr(args, "no_config", False)) else load_hooks(workspace_cwd)

        reg, bridges = _build_registry(
            no_tools=bool(args.no_tools),
            all_tools=bool(args.all_tools),
            tool_modules=list(args.tool_module or []),
            mcp_config=args.mcp_config,
            mcp_expand_env=not bool(getattr(args, "mcp_config_from_repo", False)),
        )
        initial_strata = getattr(args, "strata_profile", None)
        initial_orochi_model = getattr(args, "orochi_model", None)
        initial_orochi_cap = getattr(args, "orochi_vram_cap_mb", None)
        initial_orochi_res = getattr(args, "orochi_vram_reserve", None)
        initial_ninfer_model = getattr(args, "ninfer_model", None)
        initial_ninfer_args = getattr(args, "ninfer_args", None)
        if (
            bool(getattr(args, "low_vram", False))
            and not args.no_autostart
            and _is_loopback(client.host)
            and client.status(timeout=1.0) is None
        ):
            unload_other_local_profiles(profiles, client.base_url, quiet=bool(prompt_text))

        managed_box: dict = {
            "server": ensure_local_server(
                client,
                autostart=(not args.no_autostart),
                kv=args.kv,
                ctx=args.ctx,
                no_spec=bool(args.no_spec),
                low_vram=bool(getattr(args, "low_vram", False)),
                effort=args.effort,
                strata_profile=initial_strata,
                orochi_model=initial_orochi_model,
                orochi_vram_cap_mb=initial_orochi_cap,
                orochi_vram_reserve=initial_orochi_res,
                ninfer_model=initial_ninfer_model,
                ninfer_args=initial_ninfer_args,
                quiet=bool(prompt_text),
            )
        }
        managed = managed_box["server"]
        active_box: dict = {"client": client, "strata_profile": initial_strata}

        def _on_profile_change(new_client: ColliderClient, new_strata: Optional[str]) -> None:
            active_box["client"] = new_client
            active_box["strata_profile"] = new_strata

        def _on_unload(active_client: ColliderClient) -> str:
            cur_m = managed_box.get("server")
            if (
                cur_m is not None
                and (cur_m.process is not None or cur_m.strata_started)
                and active_client.base_url == client.base_url
            ):
                if cur_m.stop():
                    return "Stopped local server started by Collider; GPU memory freed."
            sp = active_box.get("strata_profile") if active_client.base_url == active_box["client"].base_url else initial_strata
            res = stop_local_server(active_client, strata_profile=sp)
            return str(res.get("message") or "Done.")

        def _on_ensure_primary(active_client: ColliderClient) -> Optional[dict]:
            if args.no_autostart or active_client.base_url != client.base_url:
                return active_client.status(timeout=1.5)
            new_m = ensure_local_server(
                active_client,
                autostart=True,
                kv=args.kv,
                ctx=args.ctx,
                no_spec=bool(args.no_spec),
                low_vram=bool(getattr(args, "low_vram", False)),
                effort=args.effort,
                strata_profile=initial_strata,
                orochi_model=initial_orochi_model,
                orochi_vram_cap_mb=initial_orochi_cap,
                orochi_vram_reserve=initial_orochi_res,
                ninfer_model=initial_ninfer_model,
                ninfer_args=initial_ninfer_args,
                quiet=bool(prompt_text),
            )
            managed_box["server"] = new_m
            return new_m.status

        return run_agent_session(
            client,
            reg,
            cwd=workspace_cwd,
            server_status=managed.status,
            one_shot_prompt=prompt_text,
            effort=args.effort,
            temperature=float(args.temp),
            top_p=getattr(args, "top_p", None),
            max_tokens=int(args.max_tokens),
            show_thinking=bool(args.show_thinking),
            system_prompt=args.system,
            project_instructions=proj_text or None,
            instruction_sources=proj_sources or None,
            resumed_session=resumed,
            profiles=profiles,
            active_profile=getattr(args, "profile", None),
            custom_commands=custom_cmds,
            autosave=(prompt_text is None),
            allow_outside_workspace=bool(getattr(args, "allow_outside_workspace", False)),
            approval=str(getattr(args, "approval", "workspace") or "workspace"),
            show_diff=bool(getattr(args, "show_diff", True)),
            raw_output=bool(getattr(args, "raw_output", False)),
            theme=str(getattr(args, "theme", "default") or "default"),
            hook_runner=hooks,
            on_unload=_on_unload,
            on_ensure_primary=_on_ensure_primary,
            on_profile_change=_on_profile_change,
            strata_profile=initial_strata,
            low_vram=bool(getattr(args, "low_vram", False)),
            test_cmd=getattr(args, "test_cmd", None),
            bell_after_s=float(getattr(args, "bell_after_s", 15.0)),
            auto_compact_pct=getattr(args, "auto_compact_pct", None),
            max_steps=max(1, int(getattr(args, "max_steps", 50) or 50)),
            voice_enabled=bool(getattr(args, "voice", False)),
            voice_name=str(getattr(args, "voice_name", "af_heart") or "af_heart"),
            voice_speed=float(getattr(args, "voice_speed", 1.05) or 1.05),
            voice_ptt=bool(getattr(args, "voice_ptt", False)),
            voice_aec=not bool(getattr(args, "no_aec", False)),
            voice_wake=str(getattr(args, "voice_wake", "aria") or ""),
            voice_wake_window=float(getattr(args, "voice_wake_window", 20.0)),
            voice_stt=str(getattr(args, "voice_stt", "parakeet") or "parakeet"),
            voice_stt_model=str(getattr(args, "voice_stt_model", "distil-large-v3") or "distil-large-v3"),
        )
    except RuntimeError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    finally:
        # Guard every cleanup step individually so an error or stray Ctrl-C in one step can
        # never skip stopping the auto-started local GPU server.
        try:
            get_background_manager().stop_all()
        except BaseException:
            pass
        for b in bridges:
            try:
                b.close()
            except BaseException:
                pass
        stopped_managed = False
        cur_managed = managed_box.get("server") if "managed_box" in locals() else managed
        exit_client = active_box["client"] if "active_box" in locals() else client
        exit_strata = active_box["strata_profile"] if "active_box" in locals() else getattr(args, "strata_profile", None)
        try:
            if cur_managed is not None and (cur_managed.process is not None or cur_managed.strata_started):
                stopped_managed = bool(cur_managed.stop())
                if stopped_managed and prompt_text is None and sys.stderr.isatty():
                    print("[collider] Stopped local server (GPU memory freed).", file=sys.stderr, flush=True)
            if getattr(args, "unload_on_exit", False) and (not stopped_managed or exit_client.base_url != client.base_url):
                res = stop_local_server(exit_client, strata_profile=exit_strata)
                if res.get("stopped") and prompt_text is None and sys.stderr.isatty():
                    print(f"[collider] {res.get('message')}", file=sys.stderr, flush=True)
            elif (
                not stopped_managed
                and not getattr(args, "unload_on_exit", False)
                and prompt_text is None
                and sys.stderr.isatty()
                and cur_managed is not None
                and cur_managed.process is None
                and _is_loopback(client.host)
                and find_local_fermion_pid(client.port) is not None
            ):
                print(
                    f"[collider] Note: {client.base_url} was already running before Collider started "
                    "(run `collider stop` or use `--unload-on-exit` to unload from GPU).",
                    file=sys.stderr,
                    flush=True,
                )
        except BaseException:
            pass
        if exit_client is not client:
            try:
                exit_client.close()
            except BaseException:
                pass
        try:
            client.close()
        except BaseException:
            pass


def main(argv: Optional[List[str]] = None) -> int:
    for _stream in (sys.stdout, sys.stderr):
        try:
            if _stream is not None and (getattr(_stream, "encoding", "") or "").lower().replace("-", "") != "utf8":
                _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except Exception:
            pass
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw == ["update"]:
        # exactly `collider update`: upgrade this install (a prompt such as `collider "update my notes"` goes to the model)
        from .update import run_update

        return run_update()
    if not raw:
        raw = ["cli"]
    elif raw[0] in ("-h", "--help", "--version"):
        pass
    elif raw[0] not in _KNOWN_SUBCMDS:
        # Allow `collider "Inspect this repo"` or `collider --kv fp16 "Explain 391"`
        raw = ["cli", *raw]

    parser = build_parser()
    args = parser.parse_args(raw)
    try:
        if args.cmd == "tools":
            return _cmd_tools(args)
        if args.cmd == "status":
            return _cmd_status(args)
        if args.cmd == "doctor":
            return _cmd_doctor(args)
        if args.cmd == "stop":
            try:
                _apply_config(parser, raw, args)
            except RuntimeError as exc:
                print(f"✗ {exc}", file=sys.stderr)
                return 1
            return _cmd_stop(args)
        if args.cmd in ("cli", "agent", "voice", "chat"):
            try:
                _apply_config(parser, raw, args)
            except RuntimeError as exc:
                print(f"✗ {exc}", file=sys.stderr)
                return 1
            return _cmd_run(args)
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
