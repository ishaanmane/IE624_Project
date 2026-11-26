"""Narration: numbers spelled out for speech, Kokoro per scene, speed fitted to 45-58 s."""
from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from ..numbers import speakable

SR = 24000


def _silent(texts: list[str], out: Path, wps: float) -> list[tuple[str, float]]:
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for i, t in enumerate(texts, 1):
        dur = max(1.5, len(t.split()) / wps)
        p = out / f"scene_{i:02d}.wav"
        _write_wav(p, np.zeros(int(dur * SR), dtype="float32"))
        res.append((str(p), dur))
    return res


def _write_wav(path: Path, audio: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _read_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        n = w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype="<i2").astype("float32") / 32767
        if w.getframerate() != SR:  # simple resample (Kokoro is already 24 kHz)
            x = np.linspace(0, len(data), int(len(data) * SR / w.getframerate()), endpoint=False)
            data = np.interp(x, np.arange(len(data)), data).astype("float32")
    return data


def _kokoro(texts: list[str], out: Path, cfg: dict, speed: float) -> list[tuple[str, float]]:
    py = cfg.get("python") or sys.executable
    worker = Path(__file__).with_name("tts_worker.py")
    req = {"texts": texts, "voice": cfg["voice"], "lang_code": cfg["lang_code"], "speed": speed,
           "out_dir": str(out)}
    r = subprocess.run([py, str(worker)], input=json.dumps(req), capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"Kokoro TTS failed:\n{r.stderr[-1500:]}")
    d = json.loads(r.stdout.strip().splitlines()[-1])
    return list(zip(d["files"], d["durations"]))


def narrate(narrations: list[str], out: Path, cfg: dict, pad_s: float = 0.35, log=None) -> dict:
    """Returns {"wav": path, "scenes": [{"start", "end", "speech_end", "text"}], "engine", "speed"}."""
    texts = [speakable(t) for t in narrations]
    engine = cfg.get("engine", "kokoro")
    speed = float(cfg.get("speed", 1.0))
    lo, hi = cfg.get("target_seconds", [45, 58])
    if engine == "kokoro":
        try:
            parts = _kokoro(texts, out, cfg, speed)
            total = sum(d for _, d in parts) + pad_s * len(parts)
            new_speed = speed
            if total > hi:
                new_speed = min(1.25, speed * total / (hi - 1))
            elif total < lo:
                new_speed = max(0.88, speed * total / (lo + 1))
            if abs(new_speed - speed) > 0.02:
                speed = round(new_speed, 3)
                parts = _kokoro(texts, out, cfg, speed)
        except Exception as e:  # keep the pipeline usable without a voice; make it loud in the log
            if log:
                log.event("tts_fallback", error=str(e)[:800])
            print(f"[tts] Kokoro unavailable, using silent timing track: {str(e)[:200]}", file=sys.stderr)
            engine = "silent"
    if engine == "silent":
        parts = _silent(texts, out, float(cfg.get("words_per_second", 2.6)))
    pad = np.zeros(int(pad_s * SR), dtype="float32")
    audio, scenes, t = [], [], 0.0
    lead = np.zeros(int(0.25 * SR), dtype="float32")
    audio.append(lead)
    t += len(lead) / SR
    for (path, _), text, orig in zip(parts, texts, narrations):
        a = _read_wav(path)
        start = t
        audio += [a, pad]
        t += (len(a) + len(pad)) / SR
        scenes.append({"start": round(start, 3), "speech_end": round(start + len(a) / SR, 3), "end": round(t, 3),
                       "text": orig, "spoken": text})
    wav = out / "narration.wav"
    _write_wav(wav, np.concatenate(audio))
    return {"wav": str(wav), "scenes": scenes, "engine": engine, "speed": speed, "duration": round(t, 3)}
