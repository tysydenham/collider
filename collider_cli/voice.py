"""Full-duplex local voice controller for Fermion Collider (0 MiB GPU VRAM).

Uses:
  - PipeWire WebRTC AEC3 (`module-echo-cancel`) for speaker echo cancellation
  - FermionResearch/Phonon-2.5-English (in-process CPU STT)
  - Silero-VAD v5 + Kokoro-82M ONNX (CPU worker subprocess in voice-bridge-venv)

Zero extra pip dependencies are required inside Collider's environment; if the
local voice worker or Phonon model is absent, VoiceController fails cleanly with
an actionable hint while leaving normal Collider text mode unaffected.
"""
from __future__ import annotations

import json
import os
import queue
import re
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

VOICE_BRIDGE_PYTHON = os.environ.get(
    "COLLIDER_VOICE_PYTHON",
    "/home/tysydenham/.local/opt/voice-bridge-venv/bin/python",
)
KOKORO_VAD_WORKER = os.environ.get(
    "COLLIDER_VOICE_WORKER",
    "/home/tysydenham/.local/opt/voice-bridge/kokoro_vad_worker.py",
)
WHISPER_STT_WORKER = os.environ.get(
    "COLLIDER_WHISPER_WORKER",
    "/home/tysydenham/.local/opt/voice-bridge/whisper_worker.py",
)
PARAKEET_STT_WORKER = os.environ.get(
    "COLLIDER_PARAKEET_WORKER",
    "/home/tysydenham/.local/opt/voice-bridge/parakeet_worker.py",
)
DEFAULT_HOTWORDS = "AXIOM,FORGE,NEON VEIL,Aria,Tyson,Qwen,Neutrino,Kokoro,Phonon,Collider,Meta,Ray-Ban,Centauri,Neptune,Sovol,ArUco"
VOICE_STYLE_INSTRUCTION = (
    "[VOICE MODE ACTIVE] Your responses are spoken aloud in real time via TTS. "
    "Keep spoken replies clear, conversational, and concise (typically 1-4 sentences unless deep detail is requested). "
    "Avoid markdown tables, raw JSON dumps, or reading long file paths/URLs verbatim."
)


def sanitize_for_speech(text: str) -> str:
    """Strip markdown, code blocks, and URLs so TTS reads cleanly."""
    if not text:
        return ""
    # Strip ANSI escape codes if any slipped into content
    text = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", text)
    text = re.sub(r"```[\s\S]*?```", " I've printed the code on screen. ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "the link on screen", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"[*_~]+", "", text)
    text = re.sub(r"(?m)^\s*#{1,6}\s+", "", text)
    text = re.sub(r"(?m)^\s*>\s*", "", text)
    text = re.sub(r"(?m)^\s*[-•]\s+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class SentenceChunker:
    """Buffers streamed visible tokens and emits natural TTS-sized sentences."""

    _BOUNDARY = re.compile(r"([.!?]+(?:\s+|$)|\n+)")

    def __init__(self, min_chars: int = 20, max_chars: int = 200) -> None:
        self.buf = ""
        self.min_chars = min_chars
        self.max_chars = max_chars

    def reset(self) -> None:
        self.buf = ""

    def feed(self, delta: str) -> List[str]:
        if not delta:
            return []
        self.buf += delta
        emitted: List[str] = []
        # Hold back while inside an unclosed fenced code block
        if "```" in self.buf and len(self.buf.split("```")) % 2 == 0:
            return emitted

        while True:
            m = self._BOUNDARY.search(self.buf)
            if m and m.end() >= self.min_chars:
                candidate = self.buf[: m.end()].strip()
                self.buf = self.buf[m.end() :]
                cleaned = sanitize_for_speech(candidate)
                if cleaned:
                    emitted.append(cleaned)
                continue
            if len(self.buf) >= self.max_chars:
                cut = max(
                    self.buf.rfind(", ", 0, self.max_chars),
                    self.buf.rfind("; ", 0, self.max_chars),
                    self.buf.rfind(" ", 0, self.max_chars),
                )
                if cut > 20:
                    candidate = self.buf[: cut + 1].strip()
                    self.buf = self.buf[cut + 1 :]
                    cleaned = sanitize_for_speech(candidate)
                    if cleaned:
                        emitted.append(cleaned)
                    continue
            break
        return emitted

    def flush(self) -> List[str]:
        if not self.buf.strip():
            self.buf = ""
            return []
        cleaned = sanitize_for_speech(self.buf)
        self.buf = ""
        return [cleaned] if cleaned else []


class WakeWordGate:
    """Filters room chatter unless wake word ('Aria') is spoken or follow-up window is active."""

    _PREFIX = r"^(?:(?:hey|hi|ok|okay|yo|uh|um|well)\s+)*"
    _DEFAULT_ALIASES = ("aria", "arya", "area", "ariel", "ariak", "arias", "aria's", "ariyah", "ahria")

    def __init__(self, wake_word: str = "aria", follow_window_s: float = 20.0) -> None:
        self.wake_word = ""
        self.follow_window_s = max(0.0, float(follow_window_s))
        self._window_until = 0.0
        self._pattern: Optional[re.Pattern[str]] = None
        self.set_wake(wake_word)

    def set_wake(self, word: str) -> None:
        w = (word or "").strip().lower()
        if not w or w in ("off", "none", "false"):
            self.wake_word = ""
            self._pattern = None
            return
        self.wake_word = w
        variants = list(self._DEFAULT_ALIASES) if w == "aria" else [w]
        escaped = "|".join(re.escape(v) for v in variants)
        self._pattern = re.compile(rf"{self._PREFIX}(?:{escaped})(?:[\s,.:;!?-]+|$)", re.IGNORECASE)

    def extend_window(self) -> None:
        if self.follow_window_s > 0:
            self._window_until = time.monotonic() + self.follow_window_s

    def close_window(self) -> None:
        self._window_until = 0.0

    @property
    def enabled(self) -> bool:
        return self._pattern is not None

    @property
    def in_window(self) -> bool:
        return time.monotonic() < self._window_until

    def check(self, text: str) -> Tuple[bool, str, bool]:
        raw = text.strip()
        if not raw:
            return False, "", False
        if not self.enabled:
            return True, raw, False
        assert self._pattern is not None
        m = self._pattern.match(raw)
        if m:
            rest = raw[m.end() :].strip()
            self.extend_window()
            return True, rest, True
        if self.in_window:
            low = raw.lower().strip(" .,!?")
            if low in ("standby", "sleep", "stop listening", "go to sleep", "never mind", "nevermind"):
                self.close_window()
                return False, "", False
            self.extend_window()
            return True, raw, False
        return False, "", False


class BluetoothHeadsetGuard:
    """Switches connected Bluetooth glasses/headset to HFP wideband during voice mode
    and restores the previous A2DP profile on exit."""

    def __init__(self) -> None:
        self.card_name: Optional[str] = None
        self.prev_profile: Optional[str] = None
        self.bluez_source: Optional[str] = None
        self.bluez_sink: Optional[str] = None

    def activate_if_default_bluez(self) -> bool:
        if not shutil.which("pactl"):
            return False
        try:
            info = subprocess.check_output(["pactl", "info"], text=True, timeout=2)
            def_sink = ""
            def_src = ""
            for line in info.splitlines():
                if line.startswith("Default Sink:"):
                    def_sink = line.split(":", 1)[1].strip()
                elif line.startswith("Default Source:"):
                    def_src = line.split(":", 1)[1].strip()
            if "bluez" not in def_sink and "bluez" not in def_src:
                return False

            cards_txt = subprocess.check_output(["pactl", "list", "cards"], text=True, timeout=3)
            cur_card = None
            has_hfp = False
            active_prof = None
            for line in cards_txt.splitlines():
                s = line.strip()
                if s.startswith("Name: "):
                    if cur_card and has_hfp:
                        break
                    name = s[6:].strip()
                    cur_card = name if name.startswith("bluez_card.") else None
                    has_hfp = False
                    active_prof = None
                elif cur_card:
                    if s.startswith("headset-head-unit:") and "available: yes" in s:
                        has_hfp = True
                    elif s.startswith("Active Profile: "):
                        active_prof = s.split(":", 1)[1].strip()
            if not cur_card or not has_hfp:
                return False

            self.card_name = cur_card
            self.prev_profile = active_prof
            if active_prof != "headset-head-unit":
                subprocess.run(["pactl", "set-card-profile", cur_card, "headset-head-unit"], capture_output=True, timeout=5)
                time.sleep(0.6)

            for line in subprocess.check_output(["pactl", "list", "short", "sources"], text=True, timeout=2).splitlines():
                parts = line.split("\t")
                if len(parts) >= 2 and parts[1].startswith("bluez_input."):
                    self.bluez_source = parts[1].strip()
                    break
            for line in subprocess.check_output(["pactl", "list", "short", "sinks"], text=True, timeout=2).splitlines():
                parts = line.split("\t")
                if len(parts) >= 2 and parts[1].startswith("bluez_output."):
                    self.bluez_sink = parts[1].strip()
                    break
            if self.bluez_source:
                subprocess.run(["pactl", "set-default-source", self.bluez_source], capture_output=True, timeout=3)
                return True
        except Exception:
            pass
        return False

    def restore(self) -> None:
        if self.card_name and self.prev_profile and self.prev_profile != "headset-head-unit":
            try:
                subprocess.run(["pactl", "set-card-profile", self.card_name, self.prev_profile], capture_output=True, timeout=5)
            except Exception:
                pass
        self.card_name = None


def pick_live_mic_source() -> Optional[str]:
    """Return default PipeWire mic if live, else auto-fallback to a live non-monitor mic."""
    if not shutil.which("pactl") or not shutil.which("parecord"):
        return None
    default_src = ""
    try:
        for line in subprocess.check_output(["pactl", "info"], text=True, timeout=2).splitlines():
            if line.startswith("Default Source:"):
                default_src = line.split(":", 1)[1].strip()
                break
        raw_sources = subprocess.check_output(["pactl", "list", "short", "sources"], text=True, timeout=2).splitlines()
    except Exception:
        return None

    candidates: List[str] = []
    if default_src and ".monitor" not in default_src and "_aec_src" not in default_src:
        candidates.append(default_src)
    for line in raw_sources:
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        name = parts[1].strip()
        if ".monitor" in name or "_aec_src" in name or name in candidates:
            continue
        candidates.append(name)

    best_src: Optional[str] = None
    best_peak = 0
    for idx, src in enumerate(candidates):
        p = subprocess.Popen(
            ["parecord", "--raw", "--rate=16000", "--channels=1", "--format=s16le", f"--device={src}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        try:
            assert p.stdout is not None
            data = p.stdout.read(16000 * 2 // 3)
        finally:
            p.terminate()
            try:
                p.wait(timeout=1)
            except Exception:
                p.kill()
        if len(data) < 4:
            continue
        # Pure-stdlib peak check (little-endian int16)
        import array
        samples = array.array("h")
        samples.frombytes(data[: len(data) - (len(data) % 2)])
        peak = max((abs(v) for v in samples), default=0)
        if idx == 0 and peak >= 5:
            return src
        if peak > best_peak:
            best_peak = peak
            best_src = src
    return best_src if best_peak >= 5 else (default_src or None)


class PipeWireAEC:
    """On-demand PipeWire WebRTC AEC3 virtual mic source + playback sink."""

    SOURCE_NAME = "collider_aec_src"
    SINK_NAME = "collider_aec_sink"

    def __init__(self, enabled: bool = True, source_master: Optional[str] = None) -> None:
        self.enabled = enabled
        self.source_master = source_master
        self.module_id: Optional[str] = None
        self.source: Optional[str] = None
        self.sink: Optional[str] = None

    def start(self) -> bool:
        if not self.enabled or not shutil.which("pactl"):
            return False
        try:
            existing = subprocess.run(
                ["pactl", "list", "short", "modules"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            for line in existing.stdout.splitlines():
                if self.SOURCE_NAME in line or self.SINK_NAME in line:
                    mod_id = line.split()[0]
                    subprocess.run(["pactl", "unload-module", mod_id], capture_output=True, timeout=3)

            cmd = [
                "pactl",
                "load-module",
                "module-echo-cancel",
                "aec_method=webrtc",
                f"source_name={self.SOURCE_NAME}",
                f"sink_name={self.SINK_NAME}",
                "use_master_format=1",
            ]
            if self.source_master:
                cmd.append(f"source_master={self.source_master}")
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=5,
            )
            mod_id = res.stdout.strip()
            if res.returncode == 0 and mod_id.isdigit():
                self.module_id = mod_id
                self.source = self.SOURCE_NAME
                self.sink = self.SINK_NAME
                time.sleep(0.15)
                if self.source_master:
                    self._enforce_capture_source(self.source_master)
                return True
        except Exception:
            pass
        return False

    def _enforce_capture_source(self, target_source: str) -> None:
        """Override PipeWire module-stream-restore so Echo-Cancel Capture stays on target_source."""
        try:
            out = subprocess.check_output(["pactl", "list", "source-outputs"], text=True, timeout=3)
            cur_id = None
            for line in out.splitlines():
                s = line.strip()
                if s.startswith("Source Output #"):
                    cur_id = s.split("#", 1)[1].strip()
                elif cur_id and ('node.name = "echo-cancel-capture"' in s or 'media.name = "Echo-Cancel Capture"' in s):
                    subprocess.run(["pactl", "move-source-output", cur_id, target_source], capture_output=True, timeout=3)
                    cur_id = None
        except Exception:
            pass

    def stop(self) -> None:
        if self.module_id and shutil.which("pactl"):
            try:
                subprocess.run(["pactl", "unload-module", self.module_id], capture_output=True, timeout=3)
            except Exception:
                pass
        self.module_id = None
        self.source = None
        self.sink = None


class VoiceController:
    """Manages full-duplex Phonon-2.5-en + Kokoro-82M + Silero-VAD inside Collider."""

    def __init__(
        self,
        *,
        voice: str = "af_heart",
        speed: float = 1.05,
        ptt: bool = False,
        aec_enabled: bool = True,
        muted: bool = False,
        hotwords: str = DEFAULT_HOTWORDS,
        vad_threshold: float = 0.50,
        barge_in_threshold: float = 0.72,
        silence_s: float = 0.85,
        wake_word: str = "aria",
        wake_window_s: float = 20.0,
        stt_engine: str = "parakeet",
        stt_model: str = "distil-large-v3",
        worker_python: str = VOICE_BRIDGE_PYTHON,
        worker_script: str = KOKORO_VAD_WORKER,
        whisper_worker_script: str = WHISPER_STT_WORKER,
        parakeet_worker_script: str = PARAKEET_STT_WORKER,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.voice = voice
        self.speed = float(speed)
        self.ptt = bool(ptt)
        self.aec_enabled = bool(aec_enabled)
        self.muted = bool(muted)
        self.paused = False
        self.hotwords = hotwords
        self.vad_threshold = float(vad_threshold)
        self.barge_in_threshold = float(barge_in_threshold)
        self.silence_s = float(silence_s)
        self.wake_gate = WakeWordGate(wake_word=wake_word, follow_window_s=wake_window_s)
        self.stt_engine = stt_engine
        self.stt_model = stt_model
        self.worker_python = worker_python
        self.worker_script = worker_script
        self.whisper_worker_script = whisper_worker_script
        self.parakeet_worker_script = parakeet_worker_script
        self._on_status = on_status

        self.active = False
        self.aec_active = False
        self.bt_active = False
        self.voices: List[str] = []
        self._bt = BluetoothHeadsetGuard()
        self._aec = PipeWireAEC(enabled=aec_enabled)
        self._speech: Any = None
        self._whisper_proc: Optional[subprocess.Popen] = None
        self._speech_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._proc_lock = threading.Lock()
        self._reader_thread: Optional[threading.Thread] = None
        self._chunker = SentenceChunker()
        self.interrupted_ev = threading.Event()
        self.utterance_q: "queue.Queue[Tuple[str, float]]" = queue.Queue()
        self._tts_done_ev = threading.Event()
        self._tts_done_ev.set()

    def _emit_status(self, msg: str) -> None:
        if self._on_status is not None:
            self._on_status(msg)

    def _load_phonon(self) -> float:
        if self._speech is not None:
            return 0.0
        t0 = time.perf_counter()
        from fermion._speech import backends, fetch
        from fermion.transcribe import _resolve, apply_hotwords

        repo, key, pin, local_dir = _resolve("phonon-2.5-en")
        engine_kind = backends.resolve_for("collider-voice", pin)
        backends.require_engine_for(engine_kind, pin.get("backend", ""))
        model_dir = local_dir if local_dir is not None else fetch.ensure(repo, key, pin)
        speech = backends.load(
            engine_kind,
            model_dir,
            profile=key,
            backend=pin["backend"],
            quiet=True,
        )
        if self.hotwords.strip():
            hw_args = types.SimpleNamespace(
                hotwords=[self.hotwords],
                hotwords_file=None,
                hotword_lambda=2.0,
                hotword_strength=4.0,
            )
            try:
                apply_hotwords(speech, hw_args, engine_kind)
            except Exception:
                pass
        self._speech = speech
        return time.perf_counter() - t0

    def _load_external_stt_worker(self, engine: str) -> float:
        if self._whisper_proc is not None and self._whisper_proc.poll() is None:
            return 0.0
        script = self.parakeet_worker_script if engine == "parakeet" else self.whisper_worker_script
        if not Path(self.worker_python).is_file() or not Path(script).is_file():
            raise RuntimeError(f"{engine} worker script not found")
        t0 = time.perf_counter()
        cmd = [self.worker_python, script]
        if engine == "whisper":
            cmd += ["--model", self.stt_model]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        ready_line = proc.stdout.readline()
        if not ready_line:
            proc.kill()
            raise RuntimeError(f"{engine} STT worker failed to start")
        info = json.loads(ready_line)
        if not info.get("ready"):
            proc.kill()
            raise RuntimeError(f"{engine} STT worker error: {info}")
        self._whisper_proc = proc
        return time.perf_counter() - t0

    def _load_stt(self) -> float:
        if self.stt_engine in ("parakeet", "whisper"):
            try:
                return self._load_external_stt_worker(self.stt_engine)
            except Exception:
                self.stt_engine = "phonon"
        return self._load_phonon()

    def transcribe_wav(self, wav_path: str) -> Tuple[str, float, float]:
        with self._speech_lock:
            if self.stt_engine in ("parakeet", "whisper"):
                if self._whisper_proc is None or self._whisper_proc.poll() is not None:
                    self._load_external_stt_worker(self.stt_engine)
                assert self._whisper_proc is not None and self._whisper_proc.stdin is not None and self._whisper_proc.stdout is not None
                self._whisper_proc.stdin.write(json.dumps({"wav": wav_path}) + "\n")
                self._whisper_proc.stdin.flush()
                line = self._whisper_proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"{self.stt_engine} STT worker closed unexpectedly")
                resp = json.loads(line)
                if "error" in resp:
                    raise RuntimeError(resp["error"])
                return str(resp.get("text") or "").strip(), float(resp.get("decode_s") or 0.0), float(resp.get("duration_s") or 0.0)
            if self._speech is None:
                self._load_phonon()
            result = self._speech.transcribe_detailed(wav_path)
            text, decode_s, duration_s = result.triple()
            return text.strip(), float(decode_s), float(duration_s)

    def start(self) -> Dict[str, Any]:
        if self.active:
            return self.status_dict()
        if not Path(self.worker_python).is_file() or not Path(self.worker_script).is_file():
            raise RuntimeError(
                f"Voice worker not found ({self.worker_script} / {self.worker_python}). "
                "Install the voice-bridge venv and Kokoro/Silero-VAD weights first."
            )

        self._bt = BluetoothHeadsetGuard()
        self.bt_active = self._bt.activate_if_default_bluez()
        if self.bt_active and self._bt.bluez_source:
            self._aec = PipeWireAEC(enabled=False)
            self.aec_active = False
            mic_source = self._bt.bluez_source
            out_sink = self._bt.bluez_sink
        else:
            live_mic = pick_live_mic_source()
            self._aec = PipeWireAEC(enabled=self.aec_enabled, source_master=live_mic)
            self.aec_active = self._aec.start()
            mic_source = self._aec.source or live_mic
            out_sink = self._aec.sink

        stt_s = self._load_stt()

        cmd = [
            self.worker_python,
            self.worker_script,
            "--vad-threshold",
            str(self.vad_threshold),
            "--barge-in-threshold",
            str(self.barge_in_threshold),
            "--silence",
            str(self.silence_s),
        ]
        if mic_source:
            cmd += ["--source", mic_source]
        if out_sink:
            cmd += ["--sink", out_sink]
        if self.aec_active or self.bt_active:
            cmd.append("--aec-active")
        if self.muted:
            cmd.append("--muted")
        if not self.ptt and not self.paused:
            cmd.append("--listening")

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            self.stop()
            raise RuntimeError("Kokoro/Silero-VAD worker failed to start.")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            self.stop()
            raise RuntimeError(f"Kokoro/Silero-VAD worker error: {ready}")

        self.voices = list(ready.get("voices") or [])
        if self.voices and self.voice not in self.voices:
            self.voice = "af_heart" if "af_heart" in self.voices else self.voices[0]

        self.active = True
        self.interrupted_ev.clear()
        self._reader_thread = threading.Thread(target=self._event_loop, daemon=True)
        self._reader_thread.start()
        return {
            **self.status_dict(),
            "stt_load_s": round(stt_s, 2),
            "worker_load_s": ready.get("load_s", 0.0),
        }

    def _send(self, payload: Dict[str, Any]) -> None:
        with self._proc_lock:
            if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
                return
            try:
                self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass

    def _event_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            etype = ev.get("event")
            if etype == "barge_in":
                self.interrupted_ev.set()
                self._tts_done_ev.set()
                self._chunker.reset()
                self._emit_status("⚡ [voice barge-in]")
            elif etype == "speech_start":
                self._emit_status("● listening…")
            elif etype == "tts_done":
                self._tts_done_ev.set()
            elif etype == "utterance":
                wav = str(ev.get("wav") or "")
                if wav and Path(wav).is_file():
                    try:
                        text, decode_s, _dur = self.transcribe_wav(wav)
                    except Exception as exc:
                        self._emit_status(f"✗ STT error: {exc}")
                        text, decode_s = "", 0.0
                    finally:
                        try:
                            os.remove(wav)
                        except OSError:
                            pass
                    if text and len(re.sub(r"[^a-zA-Z0-9]", "", text)) >= 2:
                        if self.wake_gate.enabled and not self.ptt:
                            accepted, cleaned, woke_now = self.wake_gate.check(text)
                            if not accepted:
                                self._emit_status(f"  (ignored room speech: {text[:60]})")
                                continue
                            if woke_now and not cleaned:
                                self._emit_status(f"🎙 Awake ({self.wake_gate.follow_window_s:.0f}s window) — go ahead…")
                                continue
                            text = cleaned
                        self.utterance_q.put((text, decode_s))
            elif etype == "error":
                self._emit_status(f"✗ voice {ev.get('where')}: {ev.get('error')}")

    def stop(self) -> None:
        self.active = False
        self.interrupted_ev.clear()
        self._chunker.reset()
        self._tts_done_ev.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=2)
            except Exception:
                proc.kill()
        wproc = self._whisper_proc
        self._whisper_proc = None
        if wproc is not None:
            try:
                if wproc.poll() is None and wproc.stdin is not None:
                    wproc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    wproc.stdin.flush()
                    wproc.wait(timeout=2)
            except Exception:
                wproc.kill()
        self._aec.stop()
        self.aec_active = False
        self._bt.restore()
        self.bt_active = False

    def begin_turn(self) -> None:
        if not self.active:
            return
        self.interrupted_ev.clear()
        self._chunker.reset()
        self._send({"cmd": "set_busy", "busy": True})

    def end_turn(self, *, interrupted: bool = False) -> None:
        if not self.active:
            return
        if interrupted:
            self.stop_speaking()
        else:
            self.flush_text()
            if self.wake_gate.enabled:
                self.wake_gate.extend_window()
        self._send({"cmd": "set_busy", "busy": False})

    def is_interrupted(self) -> bool:
        return self.active and self.interrupted_ev.is_set()

    def feed_text(self, chunk: str) -> None:
        if not self.active or self.muted or self.interrupted_ev.is_set():
            return
        for sent in self._chunker.feed(chunk):
            self._tts_done_ev.clear()
            self._send({"cmd": "speak", "text": sent, "voice": self.voice, "speed": self.speed})

    def flush_text(self) -> None:
        if not self.active or self.muted or self.interrupted_ev.is_set():
            self._chunker.reset()
            return
        emitted = self._chunker.flush()
        for sent in emitted:
            self._tts_done_ev.clear()
            self._send({"cmd": "speak", "text": sent, "voice": self.voice, "speed": self.speed})
        self._send({"cmd": "flush"})

    def stop_speaking(self) -> None:
        self._chunker.reset()
        self._tts_done_ev.set()
        self._send({"cmd": "stop"})

    def set_paused(self, paused: bool) -> None:
        self.paused = bool(paused)
        self._send({"cmd": "set_listening", "enabled": (not self.paused and not self.ptt)})

    def set_muted(self, muted: bool) -> None:
        self.muted = bool(muted)
        self._send({"cmd": "set_muted", "muted": self.muted})

    def set_ptt(self, ptt: bool) -> None:
        self.ptt = bool(ptt)
        self._send({"cmd": "set_listening", "enabled": (not self.paused and not self.ptt)})

    def record_ptt_utterance(self) -> Tuple[str, float]:
        """Manual Enter-to-stop PTT recording for --voice-ptt mode."""
        if shutil.which("parecord"):
            cmd = ["parecord", "--raw", "--rate=16000", "--channels=1", "--format=s16le"]
            if self._aec.source:
                cmd.append(f"--device={self._aec.source}")
        elif shutil.which("pw-record"):
            cmd = ["pw-record", "--raw", "--rate", "16000", "--channels", "1", "--format", "s16", "-"]
        else:
            cmd = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1", "-"]

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        chunks: List[bytes] = []

        def _read() -> None:
            assert proc.stdout is not None
            while True:
                data = proc.stdout.read(3200)
                if not data:
                    break
                chunks.append(data)

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        try:
            input("● Recording (press Enter to stop)… ")
        except EOFError:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except Exception:
            proc.kill()
        t.join(timeout=2)

        raw = b"".join(chunks)
        if len(raw) < 16000 * 2 * 0.2:
            return "", 0.0
        with tempfile.NamedTemporaryFile(prefix="collider-ptt-", suffix=".wav", delete=False) as tf:
            wav_path = tf.name
        try:
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(raw)
            text, decode_s, _ = self.transcribe_wav(wav_path)
            return text, decode_s
        finally:
            try:
                os.remove(wav_path)
            except OSError:
                pass

    def poll_duplex_input(self) -> Tuple[str, str, float]:
        """Wait for EITHER a hands-free spoken utterance OR a typed keyboard line.

        Returns (kind, text, stt_decode_s) where kind in {'voice', 'text', 'eof'}.
        """
        stdin_fd = sys.stdin.fileno() if sys.stdin and sys.stdin.isatty() else None
        while True:
            try:
                text, decode_s = self.utterance_q.get_nowait()
                return "voice", text, decode_s
            except queue.Empty:
                pass
            if stdin_fd is not None:
                try:
                    r, _, _ = select.select([stdin_fd], [], [], 0.08)
                except (OSError, ValueError):
                    r = []
                if r:
                    line = sys.stdin.readline()
                    if not line:
                        return "eof", "", 0.0
                    stripped = line.strip()
                    if stripped:
                        return "text", stripped, 0.0
            else:
                try:
                    text, decode_s = self.utterance_q.get(timeout=0.1)
                    return "voice", text, decode_s
                except queue.Empty:
                    pass

    def status_dict(self) -> Dict[str, Any]:
        return {
            "active": self.active,
            "mode": "ptt" if self.ptt else ("paused" if self.paused else "duplex"),
            "aec": self.aec_active,
            "voice": self.voice,
            "speed": self.speed,
            "muted": self.muted,
            "wake": self.wake_gate.wake_word or "off",
            "wake_window_s": self.wake_gate.follow_window_s,
            "voice_count": len(self.voices),
        }

    def footer_tag(self) -> str:
        if not self.active:
            return ""
        if self.paused:
            return f"🔇 VOICE paused ({self.voice})"
        if self.ptt:
            return f"🎙 PTT ({self.voice})"
        aec_lbl = "AEC" if self.aec_active else "VAD"
        wake_lbl = f"·wake:{self.wake_gate.wake_word}" if self.wake_gate.enabled else ""
        return f"🎙 DUPLEX·{aec_lbl}{wake_lbl} ({self.voice})"

    def handle_slash_command(self, arg: str) -> str:
        """Process `/voice [arg]` and return a concise user-facing status message."""
        parts = arg.strip().split()
        sub = parts[0].lower() if parts else ""

        if not sub:
            if not self.active:
                info = self.start()
                aec_txt = "PipeWire AEC3" if info["aec"] else "no AEC"
                mode_txt = "Push-to-Talk" if self.ptt else "Full-Duplex hands-free"
                return (
                    f"Voice ON ({mode_txt}, {aec_txt}, voice={self.voice}, speed={self.speed:.2f}x). "
                    "Just speak — interrupt anytime, or type /voice off."
                )
            st = self.status_dict()
            return (
                f"Voice is ON (mode={st['mode']}, aec={st['aec']}, voice={st['voice']}, "
                f"speed={st['speed']:.2f}x, muted={st['muted']}). "
                "Use `/voice off`, `/voice pause`, `/voice mute`, `/voice ptt`, `/voice speed 1.1`, or `/voice <name>`."
            )

        if sub == "on":
            info = self.start()
            return f"Voice ON (mode={info['mode']}, aec={info['aec']}, voice={info['voice']})."
        if sub == "off":
            self.stop()
            return "Voice OFF (PipeWire AEC unloaded, mic closed)."
        if sub == "status":
            st = self.status_dict()
            return (
                f"Voice {'ON' if st['active'] else 'OFF'} · mode={st['mode']} · aec={st['aec']} · "
                f"voice={st['voice']} · speed={st['speed']:.2f}x · muted={st['muted']}"
            )
        if sub == "pause":
            if not self.active:
                return "Voice is OFF. Run `/voice on` first."
            self.set_paused(not self.paused)
            return "Mic paused (TTS still active)." if self.paused else "Mic resumed (hands-free listening)."
        if sub == "mute":
            self.set_muted(not self.muted)
            return "TTS muted (mic still active)." if self.muted else "TTS unmuted."
        if sub == "stop":
            self.stop_speaking()
            return "Stopped speaking."
        if sub == "ptt":
            self.set_ptt(not self.ptt)
            return "Switched to Push-to-Talk (press Enter to talk)." if self.ptt else "Switched to Full-Duplex hands-free."
        if sub == "wake":
            if len(parts) < 2:
                st = (
                    f"'{self.wake_gate.wake_word}' ({self.wake_gate.follow_window_s:.0f}s window)"
                    if self.wake_gate.enabled
                    else "OFF"
                )
                return f"Wake word: {st} (usage: /voice wake aria | /voice wake off | /voice wake strict)"
            w_arg = parts[1].lower()
            if w_arg == "off":
                self.wake_gate.set_wake("")
                return "Wake word OFF (listening to all speech)."
            if w_arg == "strict":
                if not self.wake_gate.enabled:
                    self.wake_gate.set_wake("aria")
                self.wake_gate.follow_window_s = 0.0
                self.wake_gate.close_window()
                return f"Wake word STRICT: say '{self.wake_gate.wake_word}' on every turn."
            self.wake_gate.set_wake(w_arg)
            if self.wake_gate.follow_window_s == 0.0:
                self.wake_gate.follow_window_s = 20.0
            return f"Wake word set to '{self.wake_gate.wake_word}' ({self.wake_gate.follow_window_s:.0f}s follow-up window)."
        if sub == "speed":
            if len(parts) < 2:
                return f"Current voice speed: {self.speed:.2f}x (usage: /voice speed 1.05)"
            try:
                self.speed = max(0.5, min(2.0, float(parts[1])))
                return f"Voice speed set to {self.speed:.2f}x."
            except ValueError:
                return "Usage: /voice speed <0.5..2.0>"
        if sub == "list":
            if not self.voices:
                return "Start voice first (`/voice on`) to load the 54 Kokoro voices."
            return f"Kokoro voices ({len(self.voices)}): {', '.join(self.voices)}"

        # Otherwise treat argument as a Kokoro voice name
        if self.voices and sub not in self.voices:
            matches = [v for v in self.voices if sub in v]
            if matches:
                return f"Unknown voice '{sub}'. Closest: {', '.join(matches[:15])}"
            return f"Unknown voice '{sub}'. Run `/voice list` to see available voices."
        self.voice = sub
        return f"Voice set to {self.voice}."
