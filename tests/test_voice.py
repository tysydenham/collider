"""Unit tests for Collider full-duplex voice mode (collider_cli/voice.py, cli, agent, prompt)."""
from __future__ import annotations

import io
import unittest

from collider_cli.agent import AgentSession
from collider_cli.cli import build_parser
from collider_cli.prompt import SLASH_COMMANDS, _SUBCOMMAND_ARGS
from collider_cli.voice import SentenceChunker, VoiceController, WakeWordGate, sanitize_for_speech


class _FakeVoice(VoiceController):
    """In-memory stub for testing AgentSession streaming & barge-in without audio hardware."""

    def __init__(self, *, interrupt_after_chunks: int = 0) -> None:
        super().__init__(voice="af_heart", speed=1.05, aec_enabled=False)
        self.active = True
        self.aec_active = True
        self.spoken: list[str] = []
        self.flushed = 0
        self._chunks_seen = 0
        self._interrupt_after = interrupt_after_chunks

    def feed_text(self, chunk: str) -> None:
        self._chunks_seen += 1
        for sent in self._chunker.feed(chunk):
            self.spoken.append(sent)
        if self._interrupt_after and self._chunks_seen >= self._interrupt_after:
            self.interrupted_ev.set()

    def flush_text(self) -> None:
        for sent in self._chunker.flush():
            self.spoken.append(sent)
        self.flushed += 1

    def stop_speaking(self) -> None:
        self._chunker.reset()

    def stop(self) -> None:
        self.active = False


class _FakeClient:
    def __init__(self, chunks: list[str]) -> None:
        self.base_url = "http://127.0.0.1:8000/v1"
        self.model = "qwen4-35b-a3b"
        self._chunks = chunks
        self.last_messages = None

    def stream_chat_completion(self, messages, *, tools=None, on_thinking=None, on_content=None, **kwargs):
        self.last_messages = list(messages)
        buf = []
        for ch in self._chunks:
            buf.append(ch)
            if on_content:
                on_content(ch)
        return {"content": "".join(buf), "tool_calls": [], "finish_reason": "stop"}


class TestVoiceModule(unittest.TestCase):
    def test_sanitize_for_speech(self) -> None:
        raw = "## Status\n**Ready**! Check `foo.py` and [docs](https://example.com).\n```python\nprint(1)\n```"
        cleaned = sanitize_for_speech(raw)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("```", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertIn("Ready!", cleaned)
        self.assertIn("foo.py", cleaned)
        self.assertIn("docs", cleaned)
        self.assertIn("printed the code on screen", cleaned)

    def test_sentence_chunker_streams_and_flushes(self) -> None:
        ch = SentenceChunker(min_chars=15, max_chars=120)
        out = []
        for tok in ["Hello Tyson, ", "the system is online. ", "Second sentence ", "right here!"]:
            out.extend(ch.feed(tok))
        out.extend(ch.flush())
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0], "Hello Tyson, the system is online.")
        self.assertEqual(out[1], "Second sentence right here!")

    def test_cli_parser_voice_subcommand_and_flags(self) -> None:
        parser = build_parser()
        args_sub = parser.parse_args(["voice", "--voice-name", "af_bella", "--voice-speed", "1.15", "--no-aec"])
        self.assertEqual(args_sub.cmd, "voice")
        self.assertTrue(args_sub.voice)
        self.assertEqual(args_sub.voice_name, "af_bella")
        self.assertAlmostEqual(args_sub.voice_speed, 1.15)
        self.assertTrue(args_sub.no_aec)

        args_cli = parser.parse_args(["cli", "--voice", "--voice-ptt"])
        self.assertEqual(args_cli.cmd, "cli")
        self.assertTrue(args_cli.voice)
        self.assertTrue(args_cli.voice_ptt)

    def test_prompt_registers_voice_slash_command(self) -> None:
        names = {s.name for s in SLASH_COMMANDS}
        self.assertIn("/voice", names)
        self.assertIn("/voice", _SUBCOMMAND_ARGS)
        self.assertIn("af_heart", _SUBCOMMAND_ARGS["/voice"])

    def test_slash_command_controls(self) -> None:
        vc = VoiceController(voice="af_heart", speed=1.05, aec_enabled=False)
        vc.voices = ["af_heart", "af_bella", "am_michael"]
        self.assertIn("af_bella", vc.handle_slash_command("af_bella"))
        self.assertEqual(vc.voice, "af_bella")
        self.assertIn("1.20x", vc.handle_slash_command("speed 1.2"))
        self.assertAlmostEqual(vc.speed, 1.2)
        self.assertIn("muted", vc.handle_slash_command("mute").lower())
        self.assertTrue(vc.muted)
        self.assertIn("Push-to-Talk", vc.handle_slash_command("ptt"))
        self.assertTrue(vc.ptt)
        self.assertIn("OFF", vc.handle_slash_command("status"))

    def test_agent_session_streams_to_voice_and_injects_style(self) -> None:
        voice = _FakeVoice()
        client = _FakeClient(["All systems are green, Tyson. ", "Ready for the next task."])
        sess = AgentSession(client, registry=None, cwd="/tmp", voice=voice, show_thinking=False)
        buf = io.StringIO()
        sess.run_turn("Status?", interactive=False, out_stream=buf, err_stream=io.StringIO())
        self.assertEqual(
            voice.spoken,
            ["All systems are green, Tyson.", "Ready for the next task."],
        )
        self.assertEqual(voice.flushed, 1)
        sys_msgs = [m["content"] for m in (client.last_messages or []) if m.get("role") == "system"]
        self.assertTrue(any("[VOICE MODE ACTIVE]" in s for s in sys_msgs))

    def test_agent_session_barge_in_interrupts_cleanly(self) -> None:
        voice = _FakeVoice(interrupt_after_chunks=1)
        client = _FakeClient(["First sentence is long enough to emit. ", "Second chunk triggers abort."])
        sess = AgentSession(client, registry=None, cwd="/tmp", voice=voice, show_thinking=False)
        with self.assertRaises(KeyboardInterrupt):
            sess.run_turn("Talk long", interactive=False, out_stream=io.StringIO(), err_stream=io.StringIO())
        # Session history must remain intact and valid after barge-in abort
        self.assertEqual(sess.messages[0]["role"], "system")

    def test_wake_word_gate_filters_room_chatter_and_allows_followups(self) -> None:
        gate = WakeWordGate(wake_word="aria", follow_window_s=15.0)
        # Room chatter ignored while asleep
        self.assertEqual(gate.check("Just two months ago."), (False, "", False))
        # Wake word accepted & stripped cleanly (including Phonon alias 'Area')
        ok, cleaned, woke = gate.check("Hey Aria, check my git status.")
        self.assertTrue(ok and woke)
        self.assertEqual(cleaned, "check my git status.")
        # Follow-up accepted inside 15s window without repeating wake word
        ok2, cleaned2, woke2 = gate.check("And push it.")
        self.assertTrue(ok2 and not woke2)
        self.assertEqual(cleaned2, "And push it.")
        # Saying standby closes the follow-up window immediately
        self.assertEqual(gate.check("standby."), (False, "", False))
        self.assertEqual(gate.check("random chatter again"), (False, "", False))
        # Alias works too
        ok3, cleaned3, woke3 = gate.check("Area, list models")
        self.assertTrue(ok3 and woke3)
        self.assertEqual(cleaned3, "list models")


if __name__ == "__main__":
    unittest.main()
