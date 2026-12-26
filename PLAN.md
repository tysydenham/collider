# Fermion Collider Improvement Plan

> Branch: `improvements` (branched from `main` @ `bc150b6`, `v1.0.13`)  
> Working install: `collider-dev` (editable install in `~/.local/opt/fermion-venv`, leaving packaged `collider` untouched)

---

## 1. Overview

### Current State
Fermion Collider (`collider_cli`) is a compact, well-engineered, zero-dependency Python CLI (~2,600 lines across 6 modules) that connects to Neutrino-2 (`fermion serve`) or any OpenAI-compatible local server.

| Module | Role |
|---|---|
| `collider_cli/cli.py` | CLI parser (`allow_abbrev=False`), subcommands (`cli`, `agent`, `chat`, `tools`, `status`, `doctor`, `update`), server/MCP lifecycle |
| `collider_cli/agent.py` | `AgentSession` tool loop, streaming output, workspace write guardrail, loop breaker, heuristic context compaction, REPL |
| `collider_cli/tools.py` | `ToolRegistry`, 6 core tools (`read_file`, `write_file`, `edit_file`, `list_dir`, `search_files`, `terminal`), 3 extra tools, plugin loader |
| `collider_cli/client.py` | Stdlib HTTP/SSE OpenAI client, `fermion serve` auto-spawner & process-group manager |
| `collider_cli/mcp.py` | Zero-dependency JSON-RPC 2.0 stdio MCP client & config loader |
| `collider_cli/update.py` | Self-updater (`pip` / `pipx` / `uv tool`) and cached daily PyPI version check |

**Baseline tests:** `python3 -m unittest discover -s tests` → **114 / 115 passing** (1 failure in `tests/test_mcp.py::TestMCPProcessLifecycle::test_close_stops_server_and_its_children` to investigate in Phase 1).

### Guiding Principles
1. **Zero third-party runtime dependencies:** Stay 100% Python stdlib (`requires-python >= 3.10`, `<50ms` CLI startup).
2. **Backward compatibility:** Preserve existing CLI flags, one-shot exit codes (`0` / `1` / `130`), small-file `read_file` output format, default 6-tool registry count (unless intentionally updated with tests), and clean `--help` output.
3. **KV-cache friendliness:** Keep static system prompt content and tool schemas stable at the front of the prompt so local `fermion serve` prefix caching stays hot (especially important on 8 GB GPUs at 32K context).
4. **Test-driven increments:** Every phase adds deterministic, mocked unit tests under `tests/` (no GPU or network required) and keeps the entire suite green.

---

## 2. Roadmap Summary

| Phase | Focus | Primary Files |
|---|---|---|
| **Phase 1** | Coding Tools, Diffs, Safety & Bug Fixes | `tools.py`, `agent.py`, `cli.py`, `client.py`, `mcp.py` |
| **Phase 2** | Sessions, Config, Project Instructions & Smart Context | `config.py` *(new)*, `sessions.py` *(new)*, `agent.py`, `cli.py` |
| **Phase 3** | Terminal & REPL UX | `prompt.py` *(new)*, `markdown.py` *(new)*, `agent.py` |
| **Phase 4** | MCP Transport Expansion & Client Resilience | `mcp.py`, `client.py`, `agent.py` |
| **Phase 5** | Live Prompt Power-Ups, Custom Commands & Multi-Backend Profiles | `prompt.py`, `config.py`, `agent.py`, `cli.py` |
| **Phase 6** | Streaming Shell Output, Git Workflows & Session Export | `tools.py`, `agent.py`, `sessions.py` |
| **Phase 7** | Cyberpunk & TrueColor Gradient Themeing | `theme.py` *(new)*, `prompt.py`, `markdown.py`, `agent.py`, `cli.py`, `config.py` |
| **Phase 8** | Multimodal Vision, Wayland Clipboard & Clean Web Fetch | `agent.py`, `prompt.py`, `tools.py`, `sessions.py` |
| **Phase 9** | Pre-Apply Diff Approval, Background Processes & Shimmer Polish | `tools.py`, `agent.py`, `prompt.py`, `config.py` |
| **Phase 10** | Plan Mode, Checklists, `/rewind` & `/fork`, and Subagent Delegation | `tools.py`, `agent.py`, `prompt.py` |
| **Phase 11** | Lifecycle Hooks, Zero-Key `web_search` & `/stats` Telemetry | `hooks.py` *(new)*, `tools.py`, `agent.py`, `prompt.py` |

---

## 3. Detailed Phase Breakdown

### Phase 1 — Coding Tools, Diffs, Safety & Bug Fixes

**Goal:** Make code exploration and editing faster, transparent, and safer to run on real repositories.

#### Deliverables
1. **Colored Unified Diffs on File Edits (`agent.py` / `tools.py`)**
   - Capture before/after snapshots for `edit_file` and `write_file` and print a concise, colored unified diff (`difflib.unified_diff`) in interactive sessions.
   - Truncate very large diffs with a summary line (`+N / -M lines`) and add `--no-diff` / `/diff [on|off]` toggle.
2. **Multi-Hunk Atomic `edit_file` (`tools.py`)**
   - Extend `edit_file` to accept an optional `edits: [{old_text, new_text}]` array in addition to single `old_text` / `new_text` (fully backward compatible).
   - Validate all hunks against the original file before writing; if any fails, leave the file untouched and report every failing hunk.
   - Preserve existing line-ending style (`\r\n` vs `\n`) and UTF-8 BOM when editing.
3. **File Discovery Tool (`glob_files` in `tools.py`)**
   - Add a `glob_files(pattern, path=".", max_results=200)` tool using pure-Python `os.walk` + `fnmatch` / `Path.match` (pruning `.git`, `node_modules`, `.venv`, `__pycache__`, and never following symlink loops).
   - Register under `--all-tools` initially (or promote to core if desired, updating `test_collider_oss.py`).
4. **Parallel Read-Only Tool Execution (`agent.py`)**
   - When the model emits multiple tool calls in a single turn and all/subsets are read-only (`read_file`, `list_dir`, `search_files`, `glob_files`), execute read-only batches concurrently via `concurrent.futures.ThreadPoolExecutor`.
   - Append tool results to `self.messages` in the exact original `tool_calls` order so history stays deterministic.
5. **Approval Modes & File Checkpoints (`agent.py`, `cli.py`)**
   - Add `--approval` flag with three modes:
     - `workspace` *(default — matches current behavior: prompts only for writes outside the workspace)*
     - `edits` *(auto-approves file edits inside workspace, prompts before running mutating/destructive shell commands)*
     - `ask` *(prompts before every file write/edit and shell command)*
   - Improve shell risk detection (`rm`, `git reset`, `git clean`, `chmod`, `python -c`, `bash -c`, subshells).
   - Maintain an in-session file backup stack so `/undo` can cleanly revert the last agent file modification (or turn's file edits).
6. **Baseline Bug Fixes (`client.py`, `mcp.py`)**
   - Wire up the unused `quiet` parameter in `ensure_local_server()` (`client.py`) so one-shot commands can stay clean on stderr.
   - Investigate and resolve the baseline failure in `tests/test_mcp.py::TestMCPProcessLifecycle::test_close_stops_server_and_its_children`.

#### Verification
- Unit tests for atomic multi-hunk edits, diff formatting, `glob_files` symlink/prune safety, parallel tool ordering, approval prompts, `/undo` restoration, and `quiet=True`.

---

### Phase 2 — Sessions, Config, Project Instructions & Smart Context

**Goal:** Eliminate repetitive CLI flags, persist work across terminal restarts, and make 32K-context sessions last much longer without losing important state.

#### Deliverables
1. **Persistent Configuration (`collider_cli/config.py`, `cli.py`)**
   - Load user config from `~/.config/collider/config.json` (respecting `XDG_CONFIG_HOME`) and optional project override `.collider.json` in the workspace root.
   - Precedence: `CLI flags > environment variables > project .collider.json > user config.json > built-in defaults`.
   - Configurable keys: `base_url`, `model`, `kv`, `ctx`, `effort`, `temp`, `max_tokens`, `max_steps`, `all_tools`, `approval`, `show_thinking`, `show_diff`, `mcp_config`, `tool_modules`.
2. **Automatic Project Instructions (`agent.py`)**
   - Auto-discover `COLLIDER.md`, `AGENTS.md`, or `CLAUDE.md` from workspace root (and current directory if nested), bounded to a sensible size cap (e.g., 12 KB) with `--no-project-instructions` opt-out.
   - Place cleanly inside the system prompt so it stays cached across turns.
3. **Session Persistence (`collider_cli/sessions.py`, `agent.py`, `cli.py`)**
   - Store sessions as JSON under `~/.fermion/sessions/<id>.json` with metadata (`id`, `name`, `cwd`, `model`, `created_at`, `updated_at`, `messages`).
   - REPL commands: `/save [name]`, `/resume [id|name]`, `/sessions` (list recent sessions for current or all directories).
   - CLI flags: `--continue` (resume most recent session for current `cwd`) and `--resume <id|name>`.
4. **Persistent REPL History (`agent.py`)**
   - Load and save `readline` history to `~/.fermion/collider_history` (capped to e.g. 2,000 entries, ignoring empty/duplicate lines).
5. **Context Usage Meter & LLM-Assisted Compaction (`agent.py`)**
   - Add `/context` command displaying estimated prompt tokens, last measured `prompt_tokens`, `context_window` capacity bar, % used, and last KV cache hit ratio.
   - Add `/compact [focus]` command that asks the model to produce a concise structured summary of earlier turns (goals, decisions, modified files, open items), resets history to `[system, summary, recent_turns]`, and calls `client.reset_cache()` only when needed.
   - Keep the existing heuristic `_compact()` as an automatic zero-extra-call fallback if context overflows mid-turn.

#### Verification
- Unit tests for config precedence & malformed config handling, project instruction discovery & size capping, session save/load round-trips, `--continue` matching by `cwd`, `/context` telemetry, and `/compact` history rewriting.

---

### Phase 3 — Terminal & REPL UX

**Goal:** Make interactive terminal sessions feel crisp, responsive, and pleasant without pulling in external TUI libraries.

#### Deliverables
1. **Prefill Spinner & Elapsed Timer (`agent.py`)**
   - Show a lightweight animated spinner with live elapsed seconds (`⠋ thinking... 3.2s`) on TTY streams while waiting for first token (TTFT) or during long-running tool calls.
   - Erase the spinner cleanly (`\r\033[2K`) as soon as the first thinking/content chunk arrives; disable automatically when non-TTY or `NO_COLOR` is set.
2. **Tab Completion (`agent.py`)**
   - Register a `readline` completer supporting:
     - Slash commands (`/help`, `/clear`, `/tools`, `/effort`, `/think`, `/diff`, `/undo`, `/context`, `/compact`, `/save`, `/resume`, `/sessions`, `/status`, `/exit`) and their arguments (e.g., `/effort <tab>` → `none|low|medium|high|xhigh`).
     - Workspace file paths when typing `@path/to/...`.
3. **`@file` Mention Expansion (`agent.py`)**
   - Detect `@path/to/file` and `@path/to/file:10-40` tokens in user messages (ignoring emails or escaped `\@`).
   - Inline referenced text cleanly as tagged context blocks before sending to the model (respecting binary checks and size limits, with clear warnings for missing files).
4. **Lightweight Streaming ANSI Markdown Renderer (`collider_cli/markdown.py`)**
   - Pure-stdlib incremental line/block renderer for headings, `**bold**`, `` `inline code` ``, bullet lists, and fenced code blocks (dimmed border + language label).
   - Flushes line-by-line during streaming without breaking word flow; automatically disabled when piped / non-TTY or `--raw`.
5. **Explicit Multiline Input (`agent.py`)**
   - Keep existing `read_pasted_lines()` burst detection, and add explicit `"""` delimiter and trailing `\` line-continuation support so typing multiline prompts intentionally works reliably across Linux, macOS, and Windows.

#### Verification
- Unit tests for `@file` parsing (valid files, line ranges, binary files, email false-positives), incremental Markdown rendering edge cases (split tokens across chunks, unclosed fences, `NO_COLOR`), tab-completion candidates, and multiline continuation.

---

### Phase 4 — MCP Expansion & Client Reliability

**Goal:** Support modern remote/local HTTP MCP servers and make client/server communication resilient to hiccups.

#### Deliverables
1. **Streamable HTTP & SSE MCP Transport (`collider_cli/mcp.py`)**
   - Support MCP server entries configured with `"url"` (and optional `"headers"`, `"transport": "http"|"sse"`) in `mcpServers` JSON alongside existing stdio `"command"` entries.
   - Implement JSON-RPC 2.0 over stdlib `http.client` (handling both JSON responses and `text/event-stream` responses, plus `Mcp-Session-Id` header tracking).
2. **Dynamic Tool Refresh & MCP Resources (`collider_cli/mcp.py`, `agent.py`)**
   - Handle `notifications/tools/list_changed` from stdio/HTTP MCP servers to refresh `ToolRegistry` entries on the fly.
   - Optionally expose MCP `resources/list` and `resources/read` when advertised in server capabilities.
3. **Structured Non-Text MCP Content Handling (`collider_cli/mcp.py`)**
   - Format `resource` and `image` content blocks concisely (e.g., metadata + byte size instead of dumping huge base64 strings into the context window).
4. **Client Connection Resilience (`collider_cli/client.py`)**
   - Add bounded retry with exponential backoff for transient pre-stream connection/5xx errors (never retrying once output has started streaming).
   - Reuse persistent HTTP keep-alive connections where safe, with clean reconnect on stale socket errors.

#### Verification
- Mocked local HTTP MCP server tests (Streamable HTTP JSON + SSE responses, session ID propagation, timeouts, auth headers, `tools/list_changed`), non-text content formatting tests, and transient-error retry tests.

---

### Phase 5 — Live Prompt Power-Ups, Custom Commands & Multi-Backend Profiles

**Goal:** Make interactive navigation effortless (live session/model/profile pickers, `Ctrl-R`, word jumping, multiline editing, custom `/commands`) and let users switch seamlessly between Neutrino-2, Ollama, `llama-server`, and remote OpenAI-compatible servers mid-session.

#### Deliverables
1. **Live Dynamic Argument Pickers (`prompt.py`, `agent.py`)**
   - `/resume <prefix>`: live dropdown populated from `list_sessions()` showing session ID/name, turn count, and first-message preview.
   - `/model <prefix>`: live dropdown populated from the active server's `/v1/models` endpoint (cached briefly so typing stays instantaneous).
   - `/profile <prefix>`: live dropdown populated from configured profiles in `config.json` / `.collider.json`.
2. **Power-User Line Editing (`prompt.py`)**
   - **`Ctrl-R`** reverse incremental history search across persistent prompt history (`~/.fermion/collider_history`), highlighting matches with `Enter` to accept or `Esc`/`Ctrl-G` to cancel.
   - **`Ctrl-Left` / `Ctrl-Right`** (and `Alt-B` / `Alt-F`) word-by-word cursor navigation.
   - **`Alt-Enter`** (or `Ctrl-J`) to insert a real editable newline directly inside the prompt buffer (with accurate multi-line wrapping & cursor navigation).
3. **Custom Slash Commands / Prompt Templates (`config.py`, `prompt.py`, `agent.py`)**
   - Auto-discover `.md` prompt templates from `~/.config/collider/commands/*.md` (user) and `.collider/commands/*.md` (project, overriding user).
   - File stem becomes `/<name>` (e.g., `review.md` → `/review`), optional first-line description (`# ...` or frontmatter `description:`), optional `$ARGUMENTS` placeholder substitution.
   - Surface custom commands directly inside the live `/` popup menu and `/help`.
4. **Multi-Backend Named Profiles & Live Switching (`config.py`, `agent.py`, `cli.py`)**
   - Support a `"profiles"` map in `config.json` / `.collider.json` (e.g., `neutrino`, `ollama`, `llama`, remote OpenAI-compatible endpoints) defining `base_url`, `model`, optional `api_key` (supporting `${ENV_VAR}`), `effort`, `temp`, `ctx`, `kv`.
   - CLI `--profile <name>` flag to launch directly into a named profile.
   - REPL `/profile [name]` (switches live `ColliderClient` target, updates `context_window` from `/health` or `/api/status`, resets cache, and prints active backend) and `/model [id]` (switches model ID on the active server or lists available models from `/v1/models`).

#### Verification
- Unit tests for dynamic completions (`/resume`, `/profile`, `/model`, custom commands), `Ctrl-R` history search matching, word-jump cursor math, multiline buffer layout, custom `.md` command discovery + `$ARGUMENTS` expansion, and `--profile` / `/profile` / `/model` switching against mocked servers.

---

### Phase 6 — Streaming Shell Output, Git Workflows & Session Export

**Goal:** Add live visibility into long-running shell commands, built-in git-aware review/status ergonomics, turn completion notifications, and clean Markdown transcript exports.

#### Deliverables
1. **Live Rolling Shell Output Preview (`tools.py`, `agent.py`)**
   - Pass an optional `on_output(line)` callback into `run_shell_command()` so interactive TTY sessions display a compact dimmed rolling tail (last 3–4 lines) under `⚙ terminal(...)` while a command runs, collapsing cleanly on exit.
2. **Turn Completion Bell (`agent.py`, `config.py`)**
   - Emit an optional terminal bell (`\a`) when an interactive turn exceeds a configurable duration threshold (e.g., `bell_after_s: 15`, toggleable via config or `--no-bell`).
3. **Git-Aware Context & `/review` (`agent.py`)**
   - Show current git branch and dirty file count in the interactive startup banner (fast non-blocking check, skipped outside git repos).
   - Built-in `/review [ref]` command (unless overridden by a custom `.collider/commands/review.md`) that gathers `git diff` (staged or unstaged, bounded to a safe char cap) and asks the model for a concise, actionable code review.
4. **Markdown Session Export (`sessions.py`, `agent.py`)**
   - `/export [path.md]` command that writes the current session (metadata, turns, tool summaries, assistant answers) to a clean Markdown file.

#### Verification
- Unit tests for `run_shell_command` live output callbacks, git branch/dirty summary helper, `/review` diff capture & size capping, and `/export` Markdown generation.

---

### Phase 7 — Cyberpunk & TrueColor Gradient Themeing

**Goal:** Add selectable 24-bit TrueColor terminal themes (including a `cyberpunk` theme with teal→violet→magenta gradient prompt bars, animated rainbow shimmer sweeps across working status lines, and a live context/model footer bar), 100% pure Python stdlib with graceful `NO_COLOR`/fallback support.

#### Deliverables
1. **Theme Engine (`collider_cli/theme.py`)**
   - Built-in palettes: `default`, `cyberpunk` (neon cyan / electric violet / hot magenta / acid amber), `neon`, `ocean`, and `mono`.
   - 24-bit TrueColor (`\033[38;2;R;G;Bm`) gradient bar renderer (`gradient_rule(width, stops)`) for sleek horizontal borders above & below the prompt.
   - Animated shimmer/rainbow wave text renderer (`shimmer_text(text, phase, stops)`) sweeping smoothly back and forth across active status text (`Thinking…`, `Running command…`) while waiting.
2. **Framed Prompt & Status Footer (`prompt.py`, `agent.py`)**
   - Optional gradient separator bars framing the `❯ ` prompt line and a compact footer showing live `ctx XX%`, active model/profile, effort, and approval mode.
   - Theme-aware coloring across startup banner, Markdown headings/code fences, diffs, tool calls, and popup selection highlight.
3. **Theme Selection & Persistence (`cli.py`, `config.py`, `agent.py`)**
   - `--theme <name>` CLI flag, `"theme"` config key in `config.json` / `.collider.json`, and live `/theme <name>` slash command (with live dropdown picker in `/theme `).

#### Verification
- Unit tests for TrueColor gradient interpolation, shimmer sweep frames, palette switching, `NO_COLOR` fallback, `--theme` / config precedence, and `/theme` REPL switching.

---

### Phase 8 — Multimodal Vision, Wayland Clipboard & Clean Web Fetch

**Goal:** Enable vision workflows for local multimodal models (`gemma-4-26b-a4b`, `inkling-2-mini`, Ollama vision), seamless Linux/Wayland clipboard integration, and token-efficient web fetching.

#### Deliverables
1. **Multimodal Vision Attachments (`agent.py`, `sessions.py`)**
   - Extend `@file` mention handling so image files (`.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, up to 10 MB) attach as OpenAI multi-part `image_url` (`data:image/...;base64,...`) blocks instead of being skipped.
   - Add `/paste-image [prompt]` to capture screenshots directly from the system clipboard (`wl-paste`, `xclip`, `pbcopy`/macOS `pngpaste`) and attach them to the next or immediate prompt.
   - Handle multi-part `content` lists cleanly in token estimation, `/compact`, session preview, and `/export`.
2. **Clipboard Copy (`/copy [code]` in `agent.py`, `prompt.py`)**
   - `/copy` copies the last assistant response to the system clipboard (`wl-copy`, `xclip`, `xsel`, `pbcopy`, `clip`).
   - `/copy code` extracts and copies just the last fenced code block without triple backticks.
3. **HTML-to-Markdown in `web_fetch` (`tools.py`)**
   - Pure-stdlib `html.parser` converter stripping `<script>`, `<style>`, `<noscript>`, and `<svg>` while preserving headings, links, lists, and code blocks (`raw: true` opt-out).

#### Verification
- Unit tests for `@image.png` multi-part payload encoding, `/paste-image` queuing & immediate turns, `/copy` & `/copy code` extraction, multi-part session export/compaction, and HTML-to-Markdown `web_fetch` conversion.

---

### Phase 9 — Pre-Apply Diff Approval, Background Processes & TUI Polish

**Goal:** Turn approval mode into a pre-write code-review gate, support managed background dev servers, shimmer active running tools, and add `/commit` & `/config` persistence.

#### Deliverables
1. **Pre-Apply Diff Preview in Approval Prompts (`agent.py`)**
   - When `--approval ask` prompts before `edit_file` or `write_file`, compute and render the colored unified diff preview *before* asking `Allow? [y/N/a=always]` so users inspect every changed line before disk is touched.
2. **Managed Background Processes (`tools.py`, `agent.py`, `prompt.py`)**
   - Built-in process manager (`start_process`, `read_process`, `stop_process` under `--all-tools`) with process-group tracking, rolling log capture, automatic teardown on Collider exit, and interactive `/ps` + `/kill <id>` commands.
3. **Shimmering Active Tools, `/commit` & `/theme --save` (`agent.py`, `config.py`, `prompt.py`)**
   - Sweep the active theme's rainbow shimmer across running `⚙ terminal(...)` / tool lines while they execute.
   - Built-in `/commit` command (drafts a concise commit message from staged/unstaged `git diff`, shows it with `[y/N]`, and runs `git commit`).
   - `/theme <name> --save` and `/config` to persist theme, approval, effort, or default profile directly into `~/.config/collider/config.json`.

#### Verification
- Unit tests for pre-apply diff computation (single & multi-hunk `edit_file`, `write_file`), background process lifecycle & exit cleanup, `/commit` confirmation flow, and `/theme --save` / `/config` config-file persistence.

---

### Phase 10 — Plan Mode, Checklists, `/rewind` & `/fork`, and Subagent Delegation

**Goal:** Give local 32K-context models strong workflow structure (read-only planning, live task checklists, turn+file time-travel, session branching, and isolated read-only subagent research).

#### Deliverables
1. **Read-Only Plan Mode (`/plan`, `/go`) (`agent.py`, `prompt.py`)**
   - `/plan [on|off|prompt]` switches the session to read-only tools only (`spec.read_only`) with defense-in-depth enforcement and `[PLAN]` indicator in the framed footer; `/go [note]` exits Plan Mode and kicks off execution.
2. **In-Session Task Checklist (`update_tasks` tool + `/tasks`) (`tools.py`, `agent.py`, `prompt.py`)**
   - Lets the model maintain a live structured checklist rendered in the active theme (`✓`, `▸`, `○`, `–`) directly under tool calls and inspectable/clearable via `/tasks [clear]`.
3. **Time-Travel `/rewind [N]` & `/fork [name]` (`agent.py`, `prompt.py`)**
   - `/rewind [N]` rolls back both conversation history and all file edits made in the last `N` turns and resets server KV cache.
   - `/fork [name]` saves the current conversation under a brand-new session ID without mutating the original saved session.
4. **Isolated Read-Only Subagent (`delegate` tool) (`tools.py`, `agent.py`)**
   - Spawns a fresh read-only child `AgentSession` (no nested recursion) for deep codebase exploration/summarization and returns only the concise summary to the parent context window.

#### Verification
- Unit tests for Plan Mode tool filtering & write blocking, `/go` transition, `update_tasks` rendering & `/tasks`, `/rewind` multi-turn message + file rollback, `/fork` independent session IDs, and `delegate` isolated child execution against `ScriptedServer`.

---

### Phase 11 — Lifecycle Hooks, Zero-Key `web_search` & `/stats` Telemetry

**Goal:** Add extensible pre/post-tool automation hooks, zero-API-key web search, and cumulative session performance telemetry.

#### Deliverables
1. **Lifecycle Hooks (`collider_cli/hooks.py`, `agent.py`)**
   - Auto-load `~/.config/collider/hooks.json` and `.collider/hooks.json` supporting `pre_tool` (can inspect/block tool calls via non-zero exit code) and `post_tool` (e.g., auto-format/lint/test after `edit_file`/`write_file`) shell hooks with per-hook timeouts and tool-name matchers.
2. **Zero-Key `web_search` Tool (`tools.py`, `config.py`)**
   - Pure-stdlib `web_search(query, max_results=5)` querying DuckDuckGo Lite HTML (or optional `"search_url"` SearXNG endpoint in `config.json`) under `--all-tools`, returning clean titles, URLs, and snippets.
3. **Session Telemetry (`/stats`) (`agent.py`, `prompt.py`)**
   - Track cumulative prompt/completion tokens, cached token ratio, average `tok/s`, session duration, and tool-call counts by tool name, rendered cleanly via `/stats`.

#### Verification
- Unit tests for `pre_tool` allow/block hooks, `post_tool` output feedback, HTML result parsing in `web_search` (against mocked local HTTP server), and `/stats` aggregation.

---

### Phase 12 — Live-Tested Polish: Tool Steering, Scoped Approvals, Smart Trimming & `/retry`

**Goal:** Eliminate friction observed in real-world 8 GB GPU sessions: steer models toward native file tools, allow per-command-prefix session approvals without disabling all safety prompts, keep head+tail summaries when trimming old tool outputs, and add `/retry [effort]`.

#### Deliverables
1. **Native Tool Steering (`agent.py`)**
   - Concise, static system-prompt guidance preferring `read_file`/`edit_file`/`write_file`/`glob_files`/`search_files` over shell `cat`/`sed`/`python` file-editing one-liners for cleaner diffs and `/undo` checkpointing.
2. **Per-Prefix Session Approval Allowlist (`agent.py`)**
   - Upgrade `[y/N/a=always]` to `[y/N/p=always '<prefix>'/a=all]` for single (unchained) commands and write tools so users can allow safe repeated prefixes (e.g., `git add`, `npm test`) for the session while still gating `git reset`/`rm`.
3. **Head+Tail Smart Tool Output Trimming (`agent.py`)**
   - Preserve tool/target identity plus both head and tail snippets when trimming older tool outputs so test `PASS`/`FAIL` summaries and file paths survive context compaction.
4. **Clean Turn Retry (`/retry [effort]`) (`agent.py`, `prompt.py`)**
   - Rewind the last turn (messages + file edits), optionally switch reasoning effort, and immediately re-run the prompt cleanly.

#### Verification
- Unit tests for prefix-scoped approval allowlists (allowing matching commands, still prompting on chained or different commands), head+tail trimmed tool outputs with tool identity headers, and `/retry [effort]` rollback + re-execution.

---

### Phase 13 — Project Test Loop, Cross-Profile Second Opinions & Session Search

**Goal:** Add one-keystroke test-and-fix loops, zero-context-switch second opinions across configured profiles, staged-only code reviews, checkpoint inspection, and full-text saved-session search.

#### Deliverables
1. **Project Test Loop (`/test [cmd]` & `"test_cmd"` config) (`config.py`, `cli.py`, `agent.py`, `prompt.py`)**
   - Auto-detects `npm test`, `pytest`, `unittest`, `cargo test`, `go test`, or `make test` (overridable via `"test_cmd"` in `.collider.json` / `config.json`).
   - Runs with live rolling output preview; on failure, offers `[Send failure output to model to fix? y/N]`.
2. **Cross-Profile Second Opinion (`/ask <profile> [question]`) & `/review --staged` (`agent.py`, `prompt.py`)**
   - Queries another configured backend profile (with live profile dropdown) against the last assistant reply (or staged diff) without altering the active session.
   - Extends `/review` to support `/review --staged` (`git diff --cached`).
3. **Checkpoint Inspection (`/undo --list`) & Session Search (`/sessions search <query>`) (`sessions.py`, `agent.py`, `prompt.py`)**
   - `/undo --list` previews revertible file checkpoints without mutating disk.
   - `/sessions search <query>` searches saved session names and message text with matched snippets.

#### Verification
- Unit tests for `detect_test_command`, `/test` pass + failure-to-fix loop, `/ask <profile>` against a secondary mocked server, `/review --staged`, `/undo --list`, and `search_sessions` / `/sessions search`.

---

### Phase 14 — Closed `/ask` Loop, Enhanced `@file` Mentions, `/gpu` Telemetry & Per-Profile Sampling

**Goal:** Close the loop between second-opinion reviews and the primary model, surface live GPU/RAM telemetry for single-GPU multi-model workflows, and honor per-profile sampling settings.

#### Deliverables
1. **Closed `/ask` Loop (`/feed-ask [note]`, Live Progress & Clean `Ctrl-C`) (`agent.py`, `prompt.py`)**
   - Cache the latest `/ask` second opinion and feed it directly into the primary model via `/feed-ask [instruction]`.
   - Stream a live elapsed timer and estimated thinking token count during `/ask`, print `[in · TTFT · out @ tok/s]` stats afterward, and let `Ctrl-C` cancel only the review while still unloading the swapped GPU model.
   - Expand `@file` / `@file:start-end` mentions inside `/ask` questions.
2. **Upgraded `@file` / `@dir` Inline Mentions (`agent.py`, `prompt.py`)**
   - Support GitHub-style `@file#L10-L20`, count ranges `@file:10+50`, reversed-range normalization, and `@dir/` directory listing attachments.
3. **`/gpu` Command & Bottom-Bar VRAM Pill (`client.py`, `agent.py`, `prompt.py`)**
   - Add `read_gpu_ram_snapshot()` (cached `nvidia-smi` + Linux `/proc/meminfo`) and `probe_local_profiles()` for `/gpu`, plus a compact `vram X.X/8G` (or `vram idle`) pill in the bottom status bar.
4. **Per-Profile `top_p` / `/ask` `max_tokens` & 85% Context Heads-Up (`config.py`, `client.py`, `cli.py`, `agent.py`)**
   - Support `top_p` in config/profiles and honor per-profile `temp`/`top_p`/`max_tokens` in both primary sessions and `/ask`.
   - Warn when interactive context crosses 85% so users can run `/compact` before older reads are trimmed.

#### Verification
- Unit tests in `tests/test_phase14.py` covering `#L` / `+count` / `@dir/` mentions, `/ask` mention expansion + `top_p` + stats + `/feed-ask`, `Ctrl-C` GPU unload recovery, `/gpu` telemetry rendering, and config registration.

---

### Phase 15 — Multi-Profile `/bench` Shootout & Optional Auto-Compact *(Queued)*

**Goal:** Turn ad-hoc local model comparisons into a built-in, reproducible single-GPU shootout command and add opt-in proactive compaction.

#### Deliverables
1. **Built-In Model Shootout (`/bench <p1> <p2> [...] [-- prompt]`) (`agent.py`, `prompt.py`)**
   - Sequentially runs 2+ configured profiles against the same prompt (or the current `/ask` handoff packet / `@file` slice), hot-swapping single-GPU VRAM automatically between profiles (`fermion`, `strata`, `llama-server`, `ollama`).
   - Captures per-profile `TTFT`, `decode tok/s`, total time, prompt/completion tokens, peak VRAM, and available RAM, printing a side-by-side comparison table and optionally saving raw responses to a Markdown/JSON report (`--out <path>`).
   - Clean `Ctrl-C` stops the benchmark cleanly and unloads whichever model was active.
2. **Opt-In Proactive Auto-Compact (`auto_compact_pct` config) (`config.py`, `agent.py`)**
   - Optional threshold (e.g., `85%`) that runs `/compact` automatically between turns instead of only warning.

#### Verification
- Unit tests for `/bench` sequential hot-swap orchestration, table formatting, `--out` export, `Ctrl-C` cleanup, and opt-in `auto_compact_pct`.

---

## 4. Progress Tracking

- [x] **Phase 1:** Coding Tools, Diffs, Safety & Bug Fixes
- [x] **Phase 2:** Sessions, Config, Project Instructions & Smart Context
- [x] **Phase 3:** Terminal & REPL UX
- [x] **Phase 4:** MCP Expansion & Client Reliability
- [x] **Phase 5:** Live Prompt Power-Ups, Custom Commands & Multi-Backend Profiles
- [x] **Phase 6:** Streaming Shell Output, Git Workflows & Session Export
- [x] **Phase 7:** Cyberpunk & TrueColor Gradient Themeing
- [x] **Phase 8:** Multimodal Vision, Wayland Clipboard & Clean Web Fetch
- [x] **Phase 9:** Pre-Apply Diff Approval, Background Processes & TUI Polish
- [x] **Phase 10:** Plan Mode, Checklists, `/rewind` & `/fork`, and Subagent Delegation
- [x] **Phase 11:** Lifecycle Hooks, Zero-Key `web_search` & `/stats` Telemetry
- [x] **Phase 12:** Live-Tested Polish: Tool Steering, Scoped Approvals, Smart Trimming & `/retry`
- [x] **Phase 13:** Project Test Loop, Cross-Profile Second Opinions & Session Search
- [x] **Phase 14:** Closed `/ask` Loop, Enhanced `@file` Mentions, `/gpu` Telemetry & Per-Profile Sampling
- [ ] **Phase 15:** Multi-Profile `/bench` Shootout & Optional Auto-Compact *(Queued)*
