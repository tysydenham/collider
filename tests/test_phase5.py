"""Phase 5 tests: named backend profiles, /profile & /model switching, custom /commands, live pickers, Ctrl-R, word jump, Alt-Enter."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from collider_cli.agent import run_agent_session
from collider_cli.cli import _apply_config, build_parser, main
from collider_cli.client import ColliderClient
from collider_cli.config import clear_session_repo_trust, load_custom_commands, load_profiles, set_session_repo_trust
from collider_cli.prompt import (
    SlashCommandSpec,
    _layout_input,
    _search_history,
    _word_left_pos,
    _word_right_pos,
    get_completions,
)

from test_agent_cli import ScriptedServer, _registry


class TestProfiles(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.xdg = self.tmp / "xdg"
        self.xdg.mkdir()
        self.env = mock.patch.dict(
            os.environ,
            {
                "XDG_CONFIG_HOME": str(self.xdg),
                "COLLIDER_CONFIG": "",
                "COLLIDER_BASE_URL": "",
                "OPENAI_BASE_URL": "",
                "COLLIDER_API_KEY": "",
                "OPENAI_API_KEY": "",
                "COLLIDER_MODEL": "",
                "TEST_PROFILE_KEY": "secret-prof-key",
            },
        )
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self._tmp.cleanup()

    def test_load_profiles_merges_and_expands_env_key(self):
        udir = self.xdg / "collider"
        udir.mkdir(parents=True)
        (udir / "config.json").write_text(
            json.dumps(
                {
                    "profiles": {
                        "ollama": {
                            "base_url": "http://127.0.0.1:11434/v1",
                            "model": "qwen2.5-coder:14b",
                            "api_key": "${TEST_PROFILE_KEY}",
                            "effort": "none",
                            "no_autostart": True,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        repo = self.tmp / "repo"
        (repo / ".git").mkdir(parents=True)
        (repo / ".collider.json").write_text(
            json.dumps({"profiles": {"ollama": {"model": "llama3.3:8b"}, "llama": {"base_url": "http://127.0.0.1:8080/v1", "model": "local"}}}),
            encoding="utf-8",
        )
        # untrusted repository: its profiles are ignored, the user's profile (with ${ENV} key) still loads
        untrusted = load_profiles(repo)
        self.assertEqual(untrusted["ollama"]["model"], "qwen2.5-coder:14b")
        self.assertEqual(untrusted["ollama"]["api_key"], "secret-prof-key")
        self.assertNotIn("llama", untrusted)
        set_session_repo_trust(repo, True)
        try:
            profs = load_profiles(repo)
        finally:
            clear_session_repo_trust()
        self.assertEqual(profs["ollama"]["model"], "llama3.3:8b")
        self.assertEqual(profs["ollama"]["api_key"], "secret-prof-key")
        self.assertIn("llama", profs)

    def test_cli_profile_flag_precedence_and_unknown_error(self):
        udir = self.xdg / "collider"
        udir.mkdir(parents=True)
        (udir / "config.json").write_text(
            json.dumps(
                {
                    "effort": "medium",
                    "profiles": {
                        "ollama": {
                            "base_url": "http://127.0.0.1:11434/v1",
                            "model": "qwen2.5-coder:14b",
                            "effort": "low",
                            "no_autostart": True,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        parser = build_parser()
        raw = ["cli", "--profile", "ollama", "--effort", "high"]
        args = parser.parse_args(raw)
        _apply_config(parser, raw, args, cwd=str(self.tmp))
        self.assertEqual(args.base_url, "http://127.0.0.1:11434/v1")
        self.assertEqual(args.model, "qwen2.5-coder:14b")
        self.assertTrue(args.no_autostart)
        self.assertEqual(args.effort, "high")  # explicit CLI beats profile

        err = io.StringIO()
        with mock.patch("sys.stderr", err):
            rc = main(["cli", "--profile", "does-not-exist", "hi"])
        self.assertEqual(rc, 1)
        self.assertIn("Unknown profile 'does-not-exist'", err.getvalue())

    def test_repl_live_profile_and_model_switching(self):
        with ScriptedServer([{"content": "from server A"}]) as srv_a, \
             ScriptedServer([{"content": "from server B"}]) as srv_b:
            profiles = {
                "second": {
                    "base_url": srv_b.base_url,
                    "model": "qwen-local",
                    "effort": "low",
                }
            }
            inputs = iter([
                "hello A",
                "/profile",
                "/profile second",
                "/model",
                "/model custom-model-2",
                "hello B",
                "/exit",
            ])
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = run_agent_session(
                    ColliderClient(base_url=srv_a.base_url, model="neutrino-2"),
                    _registry(),
                    interactive=True,
                    profiles=profiles,
                    input_fn=lambda _p="": next(inputs),
                )
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("Switched to profile second", out)
            self.assertIn("Model set to custom-model-2", out)
            self.assertEqual(len(srv_a.chat_bodies()), 1)
            self.assertEqual(len(srv_b.chat_bodies()), 1)
            self.assertEqual(srv_b.chat_bodies()[0]["model"], "custom-model-2")
            self.assertEqual(srv_b.chat_bodies()[0]["reasoning_effort"], "low")


class TestCustomCommands(unittest.TestCase):
    def test_discovers_user_and_project_templates_and_runs_in_repl(self):
        with tempfile.TemporaryDirectory() as td:
            xdg = Path(td, "xdg")
            ucmds = xdg / "collider" / "commands"
            ucmds.mkdir(parents=True)
            (ucmds / "review.md").write_text(
                "---\ndescription: Review code changes\n---\nPlease review: $ARGUMENTS\n",
                encoding="utf-8",
            )
            (ucmds / "notes.md").write_text("# Quick notes\nSummarize key notes.", encoding="utf-8")

            repo = Path(td, "repo")
            (repo / ".git").mkdir(parents=True)
            pcmds = repo / ".collider" / "commands"
            pcmds.mkdir(parents=True)
            (pcmds / "review.md").write_text("# Project review\nStrict review of $ARGUMENTS", encoding="utf-8")

            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg), "COLLIDER_CONFIG": ""}):
                cmds = load_custom_commands(repo)

            self.assertEqual(sorted(cmds.keys()), ["notes", "review"])
            self.assertEqual(cmds["review"].source, "project")
            self.assertEqual(cmds["review"].description, "Project review")
            self.assertEqual(cmds["review"].render("auth.py"), "# Project review\nStrict review of auth.py")
            self.assertEqual(cmds["notes"].source, "user")
            self.assertEqual(cmds["notes"].render("extra"), "# Quick notes\nSummarize key notes.\n\nextra")

            # Execute custom command inside REPL
            with ScriptedServer([{"content": "Reviewed auth.py."}]) as srv:
                inputs = iter(["/review auth.py", "/exit"])
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = run_agent_session(
                        ColliderClient(base_url=srv.base_url),
                        _registry(),
                        interactive=True,
                        custom_commands=cmds,
                        input_fn=lambda _p="": next(inputs),
                    )
                sent = srv.chat_bodies()[0]["messages"][-1]["content"]
            self.assertEqual(rc, 0)
            self.assertIn("Strict review of auth.py", sent)
            self.assertIn("[template /review (project)]", buf.getvalue())

    def test_discovers_skill_md_flat_and_cloned_repos_with_precedence(self):
        with tempfile.TemporaryDirectory() as td:
            xdg = Path(td, "xdg")
            # Flat user skill with folded multi-line YAML description
            flat_skill = xdg / "collider" / "skills" / "verify-gate"
            flat_skill.mkdir(parents=True)
            (flat_skill / "SKILL.md").write_text(
                "---\nname: verification-before-completion\ndescription: >\n  Require fresh test evidence\n  before claiming done.\n---\nRun full tests first.\n",
                encoding="utf-8",
            )
            # Cloned GitHub repo layout: skills/<repo>/skills/<skill>/SKILL.md
            nested_skill = xdg / "collider" / "skills" / "superpowers" / "skills" / "systematic-debugging"
            nested_skill.mkdir(parents=True)
            (nested_skill / "SKILL.md").write_text(
                "---\ndescription: Four-phase root-cause debugging\n---\nReproduce before fixing.\n",
                encoding="utf-8",
            )
            # Explicit command overrides same-named user skill
            ucmds = xdg / "collider" / "commands"
            ucmds.mkdir(parents=True)
            (ucmds / "systematic-debugging.md").write_text("# Custom debug\nMy custom debug override.", encoding="utf-8")

            # Project skill overrides user skill
            repo = Path(td, "repo")
            (repo / ".git").mkdir(parents=True)
            pskill = repo / ".collider" / "skills" / "verification-before-completion"
            pskill.mkdir(parents=True)
            (pskill / "SKILL.md").write_text(
                "---\ndescription: Repo-specific verify gate\n---\nRun npm test -- --browser.\n",
                encoding="utf-8",
            )

            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg), "COLLIDER_CONFIG": ""}):
                cmds = load_custom_commands(repo)

            self.assertIn("verification-before-completion", cmds)
            self.assertEqual(cmds["verification-before-completion"].source, "project skill")
            self.assertEqual(cmds["verification-before-completion"].description, "Repo-specific verify gate")
            self.assertIn("npm test -- --browser", cmds["verification-before-completion"].template)

            self.assertIn("systematic-debugging", cmds)
            self.assertEqual(cmds["systematic-debugging"].source, "user")
            self.assertIn("My custom debug override", cmds["systematic-debugging"].template)

            # Without project override, user skill loads with folded multi-line description
            empty_ws = Path(td, "other")
            empty_ws.mkdir()
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg), "COLLIDER_CONFIG": ""}):
                cmds2 = load_custom_commands(empty_ws)
            self.assertEqual(cmds2["verification-before-completion"].source, "skill")
            self.assertEqual(
                cmds2["verification-before-completion"].description,
                "Require fresh test evidence before claiming done.",
            )


class TestPromptPhase5(unittest.TestCase):
    def test_dynamic_arg_providers_and_custom_commands_in_completions(self):
        custom = [SlashCommandSpec("/review", "[args]", "[project] Strict review", takes_arg=True)]
        providers = {
            "/resume": lambda p: [(k, "3 turns") for k in ("alpha", "beta") if k.startswith(p)],
            "/profile": lambda p: [(k, "ollama @ 11434") for k in ("ollama", "neutrino") if k.startswith(p)],
            "/model": lambda p: [(k, "active") for k in ("neutrino-2", "qwen2.5") if p in k],
        }
        kind, items = get_completions("/rev", 4, ".", custom_commands=custom, arg_providers=providers)
        self.assertEqual(kind, "slash")
        self.assertEqual([i.insert for i in items], ["/review "])

        kind_r, items_r = get_completions("/resume a", 9, ".", arg_providers=providers)
        self.assertEqual(kind_r, "arg")
        self.assertEqual([i.insert for i in items_r], ["alpha"])

        kind_p, items_p = get_completions("/profile ol", 11, ".", arg_providers=providers)
        self.assertEqual(kind_p, "arg")
        self.assertEqual([i.insert for i in items_p], ["ollama"])

        kind_m, items_m = get_completions("/model qw", 9, ".", arg_providers=providers)
        self.assertEqual(kind_m, "arg")
        self.assertEqual([i.insert for i in items_m], ["qwen2.5"])

    def test_word_jump_history_search_and_multiline_layout(self):
        s = "hello world  foo"
        self.assertEqual(_word_left_pos(s, len(s)), 13)
        self.assertEqual(_word_left_pos(s, 13), 6)
        self.assertEqual(_word_left_pos(s, 6), 0)
        self.assertEqual(_word_right_pos(s, 0), 5)
        self.assertEqual(_word_right_pos(s, 5), 11)
        self.assertEqual(_word_right_pos(s, 11), 16)

        hist = ["git status", "pytest tests/test_phase1.py", "git diff main", "pytest tests/test_phase5.py"]
        self.assertEqual(_search_history(hist, "pytest", skip=0), (3, "pytest tests/test_phase5.py"))
        self.assertEqual(_search_history(hist, "pytest", skip=1), (1, "pytest tests/test_phase1.py"))
        self.assertIsNone(_search_history(hist, "pytest", skip=2))

        rows, end_row, crow, ccol = _layout_input(2, "line1\nline2\nend", 8, 40)
        self.assertEqual(rows, ["line1", "line2", "end"])
        self.assertEqual((end_row, crow, ccol), (2, 1, 2))


if __name__ == "__main__":
    unittest.main()
