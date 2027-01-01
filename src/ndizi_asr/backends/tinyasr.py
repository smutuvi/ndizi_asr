"""TinyASR backend (lapkeilabs/tinyasr-sw).

TinyASR is a 4-bit quantised Zapformer v10 + TDT streaming model shipped as
``.tzf`` weights for a Rust/WASM runtime. There is no transformers checkpoint
and no Python binding, so this client drives ``tools/tinyasr_bridge`` (a small
Rust binary) over a pipe. The model is loaded once per process and reused.

Paths are taken from the environment, with repo-local defaults:

    TINYASR_BRIDGE   tools/tinyasr_bridge/target/release/tinyasr_bridge
    TINYASR_MODEL    third_party/tinyasr-sw/sw.tzf
    TINYASR_VAD      third_party/tinyasr-sw/silero_vad.onnx
    TINYASR_LANG     sw
    TINYASR_BEAM     4
    TINYASR_THREADS  4

``scripts/setup_tinyasr.sh`` downloads the weights and builds the bridge.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .types import TranscriptionResult

logger = logging.getLogger(__name__)

TARGET_SR = 16000
_QUIT = 0xFFFFFFFF
_LOAD_TIMEOUT_S = 180.0


def _repo_root() -> Path:
    # src/ndizi_asr/backends/tinyasr.py -> repo root
    return Path(__file__).resolve().parents[3]


def _default(env_key: str, relative: str) -> Path:
    value = os.getenv(env_key, "").strip()
    if value:
        return Path(value).expanduser()
    return _repo_root() / relative


def _resample_to_16k(wav: np.ndarray, sampling_rate: int) -> np.ndarray:
    if int(sampling_rate) == TARGET_SR:
        return wav.astype(np.float32)
    n_out = int(round(len(wav) * TARGET_SR / float(sampling_rate)))
    x_old = np.linspace(0.0, 1.0, num=len(wav), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=max(n_out, 1), endpoint=False)
    return np.interp(x_new, x_old, wav.astype(np.float64)).astype(np.float32)


class TinyASRClient:
    """Swahili TinyASR via the resident Rust bridge process."""

    def __init__(
        self,
        model_id: str = "lapkeilabs/tinyasr-sw",
        *,
        bridge: Optional[str] = None,
        model_path: Optional[str] = None,
        vad_path: Optional[str] = None,
        language: Optional[str] = None,
        beam: Optional[int] = None,
        threads: Optional[int] = None,
    ) -> None:
        self.model_id = model_id
        self.bridge = Path(bridge).expanduser() if bridge else _default(
            "TINYASR_BRIDGE", "tools/tinyasr_bridge/target/release/tinyasr_bridge"
        )
        self.model_path = Path(model_path).expanduser() if model_path else _default(
            "TINYASR_MODEL", "third_party/tinyasr-sw/sw.tzf"
        )
        self.vad_path = Path(vad_path).expanduser() if vad_path else _default(
            "TINYASR_VAD", "third_party/tinyasr-sw/silero_vad.onnx"
        )
        self.language = language or os.getenv("TINYASR_LANG", "sw").strip() or "sw"
        self.beam = int(beam or os.getenv("TINYASR_BEAM", "4"))
        self.threads = int(threads or os.getenv("TINYASR_THREADS", "4"))

        for label, path in (
            ("bridge binary", self.bridge),
            ("model weights", self.model_path),
            ("VAD model", self.vad_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"TinyASR {label} not found at {path}. "
                    "Run scripts/setup_tinyasr.sh, or set TINYASR_BRIDGE / "
                    "TINYASR_MODEL / TINYASR_VAD."
                )

        self._lock = threading.Lock()
        logger.info(
            "Starting TinyASR bridge: %s lang=%s beam=%d threads=%d",
            self.model_path.name,
            self.language,
            self.beam,
            self.threads,
        )
        self._proc = subprocess.Popen(
            [
                str(self.bridge),
                str(self.model_path),
                str(self.vad_path),
                self.language,
                str(self.beam),
                str(self.threads),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._await_ready()
        atexit.register(self.close)

    def _await_ready(self) -> None:
        deadline = time.monotonic() + _LOAD_TIMEOUT_S
        while time.monotonic() < deadline:
            line = self._proc.stdout.readline()
            if not line:
                stderr = (self._proc.stderr.read() or b"").decode("utf-8", "replace")
                raise RuntimeError(f"TinyASR bridge exited during load: {stderr.strip()}")
            try:
                payload = json.loads(line.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue
            if payload.get("ready"):
                return
        raise TimeoutError(f"TinyASR bridge did not become ready within {_LOAD_TIMEOUT_S}s")

    def _request(self, pcm: np.ndarray) -> str:
        with self._lock:
            if self._proc.poll() is not None:
                stderr = (self._proc.stderr.read() or b"").decode("utf-8", "replace")
                raise RuntimeError(f"TinyASR bridge is not running: {stderr.strip()}")
            self._proc.stdin.write(struct.pack("<I", len(pcm)))
            self._proc.stdin.write(pcm.tobytes())
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
        if not line:
            stderr = (self._proc.stderr.read() or b"").decode("utf-8", "replace")
            raise RuntimeError(f"TinyASR bridge closed the pipe: {stderr.strip()}")
        payload = json.loads(line.decode("utf-8", "replace"))
        if "error" in payload:
            raise RuntimeError(str(payload["error"]))
        return str(payload.get("text", ""))

    def transcribe_array(
        self,
        array: np.ndarray,
        sampling_rate: int,
        *,
        language: Optional[str] = None,
        language_config: Optional[str] = None,
    ) -> TranscriptionResult:
        del language, language_config  # the bridge is started for one language
        t0 = time.perf_counter()
        try:
            wav = np.asarray(array, dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            wav = _resample_to_16k(wav, sampling_rate)
            peak = float(np.max(np.abs(wav))) if wav.size else 0.0
            if peak > 1.0:
                wav = wav / peak
            # No chunking: tinyasr segments long audio internally with Silero
            # VAD, so the 30-second Whisper window does not apply here.
            text = self._request(np.ascontiguousarray(wav, dtype=np.float32))
            return TranscriptionResult(
                text=text,
                latency_seconds=time.perf_counter() - t0,
                model=self.model_id,
            )
        except Exception as exc:  # noqa: BLE001
            return TranscriptionResult(
                text="",
                latency_seconds=time.perf_counter() - t0,
                model=self.model_id,
                error=str(exc),
            )

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.write(struct.pack("<I", _QUIT))
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            proc.kill()
