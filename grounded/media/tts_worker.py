"""Kokoro TTS worker. Runs in a separate process (and optionally a separate venv with torch).

stdin:  {"texts": [...], "voice": "am_michael", "lang_code": "a", "speed": 1.0, "out_dir": "..."}
stdout: {"files": [...], "durations": [...], "sample_rate": 24000}
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline


def main():
    req = json.load(sys.stdin)
    out = Path(req["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    pipe = KPipeline(lang_code=req.get("lang_code", "a"))
    files, durs = [], []
    for i, text in enumerate(req["texts"], 1):
        parts = [audio for _, _, audio in pipe(text, voice=req.get("voice", "am_michael"),
                                              speed=float(req.get("speed", 1.0)), split_pattern=r"\n+")]
        audio = np.concatenate([np.asarray(a, dtype="float32") for a in parts]) if parts else np.zeros(2400, "float32")
        p = out / f"scene_{i:02d}.wav"
        sf.write(p, audio, 24000)
        files.append(str(p))
        durs.append(len(audio) / 24000)
    json.dump({"files": files, "durations": durs, "sample_rate": 24000}, sys.stdout)


if __name__ == "__main__":
    main()
