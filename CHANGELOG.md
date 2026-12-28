# Changelog - Fermion Collider

## 1.0.15

Most of this release is the work of [@tysydenham](https://github.com/tysydenham) (#3, merged in #6). Thank you.

### New

- Colored diffs for every `edit_file` and `write_file` change, and `/undo` to revert the last turn's file changes (`/undo --list` shows the checkpoints). `--no-diff` or `/diff off` hides the diffs.
- `edit_file` takes several edits at once (`edits=[{old_text, new_text}, ...]`). All of them are checked before anything is written, and CRLF line endings and a UTF-8 BOM are kept.
- New `glob_files` tool (with `--all-tools`). Read-only tool calls in a row (`read_file`, `list_dir`, `search_files`, `glob_files`) run in parallel, and their results come back in order.
- Approval modes with `--approval workspace|edits|ask` (or `/approval`). `workspace` is the default and asks only before writes outside the current folder. `edits` approves file edits in the workspace and asks before risky shell commands. `ask` shows the diff and asks before every change and command.
- Config files: `~/.config/collider/config.json` for your defaults and `.collider.json` in a repository, with named profiles (`--profile`, `/profile`, `/model`) for Neutrino-2, Ollama, llama-server or any OpenAI-compatible server.
- Sessions save on their own. Resume them with `--continue`, `--resume <session>` or `/resume`, and list or search them with `/sessions`. `/compact` summarizes older turns with the model.
- A live prompt: `/` opens a filterable command list, `@` a file picker, `Ctrl-R` searches history, and the footer shows how full the context is. Themes with `--theme` or `/theme`.
- MCP servers over Streamable HTTP and SSE, as well as stdio.
- Hooks: `pre_tool` and `post_tool` shell commands in `~/.config/collider/hooks.json` or `.collider/hooks.json`. `--no-hooks` turns them off.
- With `--all-tools`: `web_search`, `web_fetch`, `delegate` (a read-only subagent for research), background processes (`start_process`, `read_process`, `stop_process`, with `/ps` and `/kill`) and `update_tasks`.
- `view_image` (with `--all-tools`) lets the model look at an image file in the workspace.
- A profile can name a `strata_profile`, which Collider starts with `strata runtime start` when it needs the server and stops when you switch away.
- `--kv fkv5` (opt-in, NVIDIA Ampere or newer) and `--kv auto` choosing the compact cache at 131K only on Apple silicon, as the Collider in fermion-research already does.

### Security

- A repository's `.collider.json` can change only display and generation settings (`theme`, `effort`, `ctx`, `kv`, `temp` and similar) on its own. Settings that can run code or send data elsewhere (`tool_modules`, `mcp_config`, `base_url`, `api_key`, `model`, `approval`, `allow_outside_workspace`, `profiles`, `test_cmd`, `search_url` and similar) and the repository's `.collider/hooks.json` apply only after you trust that repository. The first interactive run lists what the repository asks for and asks once. The answer is saved in `~/.config/collider/trusted_repos.json` and Collider asks again when those settings or files change. Runs without a terminal skip these settings with a warning. `${ENV_VAR}` placeholders in repository files are never filled in.
- `start_process` goes through the same outside-workspace check as `terminal`.
- `web_search` sends queries only to DuckDuckGo Lite or to an endpoint you set with `--search-url`, `COLLIDER_SEARCH_URL` or `"search_url"` in your user config. The model cannot choose it, and a repository can set it only after you trust that repository. `web_search` and `web_fetch` ask for approval in `edits` and `ask` modes and are not available in plan mode or to `delegate`.
- Resuming a session saved in another folder keeps the current folder as the workspace and says so.

### New flags

- `--trust-repo-config`: apply this repository's `.collider.json` settings and hooks for this run without the trust prompt. Nothing is saved.
- `--search-url URL`: send `web_search` to your own SearXNG-style JSON endpoint instead of DuckDuckGo Lite.
- `--use-session-cwd`: when resuming, switch to the folder the session was saved in. In a session, `/resume <ref> --cd` does the same.

### Tested

The unit tests pass (`pytest tests`), and the release was run end to end with Neutrino-2 in a real terminal: approval modes, sessions and resume across folders, `/compact`, hooks with and without trust, MCP, and a repository that tries to run code through `.collider.json` and `.collider/hooks.json` (it runs nothing until trusted).

## 1.0.14 and earlier

See the commit history.
