# Fermion Collider

**The open-source agent interface for Neutrino-2 (Apache-2.0, zero dependencies). It also works with any OpenAI-compatible local server (`http://127.0.0.1:8000/v1`).**

Inspect every line, fork freely, register custom Python tools in 10 lines, or attach stdio and Streamable HTTP/SSE MCP servers.

---

## Install

Collider ships with the Neutrino-2 runtime. One command installs both:

```bash
pip install -U fermion-research
```

That gives you `fermion` (chat, Studio UI and the OpenAI-compatible server) and `collider`. Neutrino-2 runs on Apple silicon Macs and on Linux x86_64 with an NVIDIA GPU.

To upgrade later, run `collider update` (or `fermion update`). It uses the tool you installed with (pip, pipx or `uv tool`); `collider --version` says when a newer release exists.

What changed in each version: [CHANGELOG.md](CHANGELOG.md).

## Quickstart

```bash
# Interactive agent session (starts `fermion serve neutrino-2` for you if no server is running)
collider

# One-shot task
collider "Inspect this directory and run the unit tests"

# Chat without tools
collider chat

# Check the setup
collider doctor

# Use a server you already started
fermion serve neutrino-2
collider --no-autostart

# Enable extra tools (glob_files, web_search, web_fetch, background processes, update_tasks, delegate, etc.) and shell approval
collider --all-tools --approval edits

# Resume your previous session in this directory (or a named one)
collider --continue
collider --resume my-session

# Resume a session saved in another folder and work in that folder (by default the current folder stays the workspace)
collider --resume my-session --use-session-cwd

# Apply this repository's .collider.json tool and endpoint settings and its hooks for this run only, without the trust prompt
collider --trust-repo-config

# Send web_search to your own SearXNG-style JSON endpoint instead of DuckDuckGo Lite
collider --all-tools --search-url http://127.0.0.1:8888/search

# Launch directly into a configured backend profile (Ollama, llama.cpp, remote API, etc.)
collider --profile ollama

# Launch with the Cyberpunk TrueColor gradient & rainbow shimmer theme
collider --theme cyberpunk

# Context length and cache mode for the server Collider starts
collider --kv auto --ctx 32k          # Fermion-KV (Balanced), default
collider --kv compact --ctx 131k      # Fermion-KV (Compact), lowest memory at 131K
collider --kv fp16                    # FP16 (Standard) cache
collider --kv fkv5                    # NVIDIA Ampere or newer, opt-in: Fermion-KV v5
```

In an interactive session:
- Type **`/`** for a live filterable slash-command popup (`↑`/`↓`, `Tab`, `Enter`, `Esc`), including `/plan`, `/go`, `/tasks`, `/rewind`, `/retry [effort]`, `/fork`, `/test`, `/ask <profile>`, `/stats`, `/context`, `/compact`, `/save`, `/resume` (with live session picker), `/sessions [all|search q]`, `/profile` (live profile picker), `/model` (live `/v1/models` picker), `/theme` (`cyberpunk`, `neon`, `ocean`, `default`, `mono` — add `--save` to persist), `/config`, `/review [--staged|ref]`, `/commit`, `/ps`, `/kill`, `/copy [code]`, `/paste-image`, `/export`, `/undo [--list]`, `/diff`, `/approval`, `/effort`, `/think`, `/tools`, `/clear`, `/status`, `/unload`, `/exit`, plus any custom `.md` commands.
- Type **`@`** for a live workspace file picker and inline `@path`, `@path:10-40`, or multimodal vision `@image.png` attachments (plus `/paste-image` for Wayland/X11/macOS clipboard screenshots).
- Power-user line editing: **`Ctrl-R`** reverse history search, **`Ctrl-Left` / `Ctrl-Right`** (or `Alt-B`/`Alt-F`) word jumping, **`Alt-Enter`** for editable in-prompt newlines, plus `"""..."""`, trailing `\`, and paste detection. Output renders streaming ANSI Markdown (`--raw` disables it) with rainbow-shimmering waiting/tool indicators, and framed themes (`cyberpunk`, `neon`, `ocean`) draw TrueColor gradient bars + a live `ctx XX%` footer around your prompt.
- Ctrl-C stops the current answer or tool and returns to the prompt. Ctrl-C twice, Ctrl-D or `/exit` quits and automatically stops any auto-started `fermion serve` (guarded by `PR_SET_PDEATHSIG` on Linux so GPU VRAM is freed even if the terminal closes abruptly). Use `collider stop`, `/unload`, or `--unload-on-exit` (`"unload_on_exit": true`) to stop an already-running local `fermion serve`, unload Ollama models (`keep_alive: 0`), or unload `llama-server` router models (`POST /models/unload`). On 8 GB NVIDIA GPUs, pass `--low-vram` (`"low_vram": true`, optionally with `--ctx 32k` or `24k`) to minimize prefill VRAM overhead, auto-compact+retry on GPU prefill OOM, and automatically hot-swap VRAM during `/ask <profile>` and `/profile <name>`.

One-shot mode exits with 0 when the task finished, 1 on an error (no server, a bad `--tool-module`), and 130 on Ctrl-C.

## Coding Tools, Diffs & Safety

- **Colored unified diffs & `/undo`:** Interactive `edit_file` and `write_file` calls print concise colored unified diffs (`--no-diff` or `/diff off` hides them). Every turn's file changes are snapshotted in memory so `/undo` reverts them cleanly and informs the model.
- **Atomic multi-hunk `edit_file`:** Pass `old_text`/`new_text` for a single change or `edits=[{old_text, new_text}]` for atomic multi-hunk edits (validated before writing; preserves CRLF line endings and UTF-8 BOM).
- **Parallel read-only tools & `glob_files`:** Consecutive read-only calls (`read_file`, `list_dir`, `search_files`, `glob_files`, and `@registry.tool(read_only=True)` plugins) execute concurrently while preserving deterministic result order.
- **Live shell preview, background processes, web search & completion bell:** Long `terminal` commands shimmer while running, show a compact dimmed rolling tail (last 4 lines), and collapse cleanly on exit. Extra tools (`--all-tools`) include managed background processes (`start_process`, `read_process`, `stop_process` — cleaned up automatically on exit, manageable via `/ps` and `/kill <id|all>`), zero-key `web_search` (DuckDuckGo Lite, or a SearXNG-style endpoint you set with `--search-url` or `"search_url"` in your user config; the model cannot pick the endpoint), HTML-to-Markdown `web_fetch`, live task checklists (`update_tasks` + `/tasks`), and isolated read-only subagent research (`delegate`). Turns taking longer than 15s ring a terminal bell (`--no-bell` or `"bell_after_s": 0` disables).
- **Plan Mode, time-travel, test loop & second opinions:** `/plan [prompt]` switches the session to read-only tools only (`[PLAN]` footer badge) so the model explores and proposes a plan before `/go` unlocks editing. `/rewind [N]` rolls back both conversation turns and file edits cleanly, `/retry [effort]` rewinds and re-runs the last turn, `/undo --list` previews file checkpoints, `/fork [name]` branches into a new saved session, `/test [cmd]` runs your project's test suite (`"test_cmd"` or auto-detected) and offers to send failures straight to the model to fix, and `/ask <profile> [question]` gets a quick second opinion from another configured model without switching sessions.
- **Lifecycle hooks (`hooks.json`), `/stats` & smart 8 GB compaction:** Place `pre_tool` / `post_tool` shell hooks in `~/.config/collider/hooks.json` or `.collider/hooks.json` (`--no-hooks` disables) to guard or auto-lint/format around tool calls. Run `/stats` anytime to view cumulative tokens, KV cache hit rate, average `tok/s`, and per-tool call counts. Context trimming preserves tool/file identity plus both head & tail snippets (keeping test `PASS`/`FAIL` summaries intact).
- **Git awareness, clipboard & exports:** The startup banner shows your current git branch and dirty file counts; `/review [--staged|ref]` feeds working-tree, staged-only, or branch `git diff` straight to the model for code review, `/commit [msg]` drafts and confirms a commit message from your diff, `/copy [code]` copies the last reply or code block to your clipboard, `/sessions search <query>` searches past saved sessions, and `/export [path.md]` saves the full session transcript as Markdown.
- **Approval modes (`--approval`) with scoped prefix allowlists:**
  - `workspace` *(default)*: prompts only before writes outside the current directory (`--allow-outside-workspace` skips it).
  - `edits`: auto-approves in-workspace file edits, prompts before risky/mutating shell commands (`rm`, `git reset`, `python -c`, `sudo`, package installs, background processes, etc.), `delete_file`, `web_search` and `web_fetch`. Answer `p` to allow a single safe command prefix (e.g. `git add` or `npm test`) for the rest of the session without disabling safety prompts for other commands.
  - `ask`: shows a pre-apply colored unified diff preview and prompts before every file modification and shell command.

## Configuration, Project Instructions & Sessions

- **Config files & multi-backend profiles:** User defaults load from `~/.config/collider/config.json` (respecting `XDG_CONFIG_HOME` / `COLLIDER_CONFIG`), with optional per-repo overrides in `.collider.json`. Precedence: `CLI flags > env vars > selected profile > .collider.json > config.json > defaults` (`--no-config` disables). Define named `"profiles"` (supporting `${ENV_VAR}` in `api_key`) to switch between Neutrino-2, Ollama, `llama-server`, or remote endpoints via `--profile <name>` or live `/profile <name>` + `/model <id>`:
  ```json
  {
    "all_tools": true,
    "approval": "edits",
    "profiles": {
      "neutrino": { "base_url": "http://127.0.0.1:8000/v1", "model": "neutrino-2", "effort": "medium" },
      "ollama":   { "base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5-coder:14b", "effort": "none", "no_autostart": true },
      "llama":    { "base_url": "http://127.0.0.1:8080/v1", "model": "local", "effort": "none", "no_autostart": true }
    }
  }
  ```
- **Repo config trust:** On its own, a repository's `.collider.json` can only change display and generation settings such as `theme`, `effort`, `ctx`, `kv` and `temp`. Settings that can run code or send data elsewhere (`tool_modules`, `mcp_config`, `base_url`, `api_key`, `model`, `approval`, `allow_outside_workspace`, `profiles`, `test_cmd`, `search_url` and similar) and the repository's `.collider/hooks.json` apply only after you trust that repository. The first interactive run lists what the repository asks for and asks once. A yes is saved in `~/.config/collider/trusted_repos.json` (file mode 0600) and holds until those settings, the hook files or the files they point to change, which asks again. Runs without a terminal skip these settings with a one-line warning. `--trust-repo-config` trusts the repository for one run and saves nothing. `${ENV_VAR}` placeholders in repository files are never filled in.
- **Custom slash commands:** Drop `.md` prompt templates into `~/.config/collider/commands/` (user) or `.collider/commands/` (project) to register `/<filename>` directly in the live `/` popup (supports optional frontmatter `description:` and `$ARGUMENTS` substitution).
- **Project instructions:** Automatically loads `COLLIDER.md`, `AGENTS.md`, or `CLAUDE.md` from the git repo root and current directory (capped at 12 KB, placed before the working directory to keep KV prefix caching hot; `--no-project-instructions` opts out).
- **Sessions & history:** Interactive sessions auto-save under `~/.fermion/sessions/` and prompt history persists in `~/.fermion/collider_history`. Use `/save [name]`, `/resume <id|name>`, `/sessions [all]`, or CLI `--continue` / `--resume <session>`. Resuming a session saved in another folder keeps the current folder as the workspace and prints a note; pass `--use-session-cwd` (or `/resume <ref> --cd`) to switch to the session's folder.
- **Context management:** `/context` displays token usage, context-window fill bar, and KV cache hit rate. `/compact [focus]` summarizes older turns via the model while keeping recent turns intact (falling back to heuristic trimming if unavailable).

## Longer tasks

- **Workspace.** Tools change files only inside the directory Collider runs in. A write outside it (including through a symlink, or a shell command that writes there) asks first in an interactive session and is refused in one-shot mode. `--allow-outside-workspace` turns the question off. Reading outside the workspace, and writing to the system temp directory, never ask.
- **Shell commands** run with no stdin and no terminal, so a command that waits for input gets end-of-file instead of hanging. Each command has a timeout (120 s by default, up to 600 s) and Ctrl-C stops it with everything it started. Colour codes and progress bars are cleaned up, and long output is cut to its start and end with a note saying how much was left out.
- **Big files.** `read_file` returns the first part of a large file with its line count and reads any line range of a file of any size. Binary files are named (PNG, PDF, ZIP, ELF and more) instead of being dumped.
- **Context window.** When the conversation gets close to the server's context window, Collider shortens older tool output first, then drops the oldest exchanges, so a long session keeps going instead of failing. `/compact` summarizes older turns with the model; `/clear` starts over.
- **Loops and limits.** If the model makes the same tool call and gets the same result again and again, Collider tells it so and then asks for an answer. A turn can take up to 50 tool steps (`--max-steps`); at the limit the model summarizes what it did and what is left.
- **Client resilience.** Transient pre-stream HTTP/connection errors (`429`/`502`/`503`/`504`) retry automatically with backoff, and status/API probes reuse HTTP/1.1 keep-alive connections.

## Working on Collider itself

This repository is the source of the `collider` that fermion-research installs. To change it, install your checkout in editable mode. It installs as `collider-dev`, so it never replaces the `collider` that comes with fermion-research:

```bash
git clone https://github.com/fermionresearch/collider
cd collider
pip install -e .
collider-dev --version        # your checkout
python -m collider_cli        # the same, without the script
python3 -m unittest discover -s tests
```

`collider-dev` needs no other packages. It connects to any OpenAI-compatible server with `--base-url`, and auto-starts `fermion serve neutrino-2` when fermion-research is installed.

---

## KV Cache Modes (`--kv`)

These apply on Apple silicon. The NVIDIA engine always uses a BF16 cache.

| Flag | Display Name | When to Use |
|---|---|---|
| `--kv auto` *(default)* | Fermion-KV (Balanced / Compact) | Context-aware: Balanced for 32K/65K, automatically Compact at 131K (`>= 98,304` tokens) |
| `--kv compact` | Fermion-KV (Compact) | Ultra-low RAM at any context length |
| `--kv fp16` | FP16 (Standard) | Uncompressed FP16 KV cache for A/B testing or plain baselines |

---

## Adding Custom Python Tools

Create a Python file defining `register_tools(registry)` (see `examples/custom_tool.py`):

```python
from collider_cli.tools import ToolRegistry

def register_tools(registry: ToolRegistry) -> None:
    @registry.tool(description="Count lines, words, and characters in text.")
    def word_stats(text: str) -> dict:
        return {"lines": len(text.splitlines()), "words": len(text.split()), "chars": len(text)}
```

Load it at runtime:

```bash
collider tools --tool-module examples/custom_tool.py
collider --tool-module examples/custom_tool.py "Run word_stats on README.md"
```

---

## Connecting MCP Servers

Point Collider at any standard `mcpServers` JSON file supporting both **stdio** (`command`) and **Streamable HTTP / SSE** (`url`) servers (see `examples/mcp_servers.example.json`):

```json
{
  "mcpServers": {
    "demo": {
      "command": "python3",
      "args": ["mcp_tool_example.py"]
    },
    "remote": {
      "url": "http://127.0.0.1:8080/mcp",
      "headers": {
        "Authorization": "Bearer ${MY_MCP_TOKEN}"
      }
    }
  }
}
```

```bash
collider tools --mcp-config examples/mcp_servers.example.json
collider --mcp-config examples/mcp_servers.example.json "Use mcp_add to sum 17 and 23"
```

Relative paths in `command`, `args` and `cwd` are resolved against the config file's directory, so a config works from any directory. HTTP/SSE headers expand `${ENV_VAR}` placeholders, track `Mcp-Session-Id` across requests, and send `DELETE` on exit.

Each server can also set `timeout` (seconds per tool call, default 120), `startupTimeout` (seconds to start and list tools, default 30), `prefix` (register tools as `server__tool`), `resources` (auto-expose `<server>__list_resources` / `<server>__read_resource` when advertised, default true), and `disabled`. `COLLIDER_MCP_TIMEOUT` and `COLLIDER_MCP_STARTUP_TIMEOUT` change the defaults for all servers.

Collider handles server-initiated `notifications/tools/list_changed` live between steps and formats non-text MCP content (images, audio, binary resources) concisely without dumping raw base64 blobs into context. If a server fails to start, hangs or answers with malformed JSON-RPC, Collider prints one line naming the server and the reason, skips it and keeps the other servers. A tool call that times out comes back to the model as a tool error. MCP servers run in their own process group, so Ctrl-C in the terminal does not kill them mid-session, and Collider stops every MCP server and its child processes when it exits.

---

## License

Apache License 2.0. See `LICENSE`.

Fermion Collider builds on [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research (MIT License). See `NOTICE` and `THIRD_PARTY_LICENSES.md`.
