"""Fermion Collider: the open-source agent interface for Neutrino-2."""
from __future__ import annotations

from .agent import AgentSession, approval_prefix_key, detect_test_command, run_agent_session
from .client import (
    ColliderClient,
    KV_AUTO_COMPACT_MIN_CTX,
    KV_PUBLIC_CHOICES,
    ensure_local_server,
    kv_display_label,
    parse_ctx_tokens,
    resolve_kv_alias,
    stop_local_server,
)
from .config import CustomCommand, load_config, load_custom_commands, load_profiles, load_project_instructions, save_user_config_updates
from .hooks import HookRunner, HookSpec, load_hooks
from .mcp import HTTPMCPServerBridge, MCPServerBridge, load_mcp_servers_from_config
from .sessions import export_session_markdown, latest_session, list_sessions, load_session, save_session, search_sessions
from .theme import THEME_CHOICES, Theme, get_theme, gradient_rule, gradient_text, shimmer_text
from .tools import ToolRegistry, ToolSpec, html_to_markdown, parse_ddg_lite_html, register_builtin_tools

__version__ = "1.0.15"

__all__ = [
    "__version__",
    "AgentSession",
    "ColliderClient",
    "CustomCommand",
    "HTTPMCPServerBridge",
    "HookRunner",
    "HookSpec",
    "KV_AUTO_COMPACT_MIN_CTX",
    "KV_PUBLIC_CHOICES",
    "MCPServerBridge",
    "THEME_CHOICES",
    "Theme",
    "ToolRegistry",
    "ToolSpec",
    "approval_prefix_key",
    "detect_test_command",
    "ensure_local_server",
    "export_session_markdown",
    "get_theme",
    "gradient_rule",
    "gradient_text",
    "html_to_markdown",
    "kv_display_label",
    "latest_session",
    "list_sessions",
    "load_config",
    "load_custom_commands",
    "load_hooks",
    "load_mcp_servers_from_config",
    "load_profiles",
    "load_project_instructions",
    "load_session",
    "parse_ctx_tokens",
    "parse_ddg_lite_html",
    "register_builtin_tools",
    "resolve_kv_alias",
    "run_agent_session",
    "save_session",
    "save_user_config_updates",
    "search_sessions",
    "shimmer_text",
    "stop_local_server",
]
