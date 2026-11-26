#!/usr/bin/env bash
# One-time setup on the Ubuntu GPU box. Run from the repo root:  bash setup.sh
# All caches stay inside the repo (.cache/) because the home disk is nearly full.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
export PIP_CACHE_DIR="$ROOT/.cache/pip" UV_CACHE_DIR="$ROOT/.cache/uv" HF_HOME="$ROOT/.cache/hf"
mkdir -p .cache data runs results

echo "== Python venv (.venv)"
if [ ! -d .venv ]; then
  if command -v uv >/dev/null; then uv venv .venv --python 3.11; else python3 -m venv .venv; fi
fi
PY="$ROOT/.venv/bin/python"
if command -v uv >/dev/null; then
  uv pip install --python "$PY" -r requirements.txt
else
  "$PY" -m pip install -U pip && "$PY" -m pip install -r requirements.txt
fi

echo "== TTS (Kokoro)"
STUMP_TTS="$HOME/workspace/biz/ipl-shorts/.venv-tts/bin/python"
if [ -x "$STUMP_TTS" ] && "$STUMP_TTS" -c "import kokoro, soundfile" 2>/dev/null; then
  echo "Found Kokoro in the Stump Mic TTS venv. Reusing it (no torch download)."
  sed -i "s#^  python: \"\".*#  python: \"$STUMP_TTS\"   \# reused Kokoro venv#" config.yaml
elif [ "${NO_TTS:-0}" = "1" ]; then
  echo "Skipping TTS install (NO_TTS=1). Videos will use a silent timing track."
else
  echo "Installing torch (cu128) + kokoro into .venv (a few GB, cached in .cache/)"
  if command -v uv >/dev/null; then
    uv pip install --python "$PY" torch --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python "$PY" -r requirements-tts.txt
  else
    "$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    "$PY" -m pip install -r requirements-tts.txt
  fi
fi
command -v espeak-ng >/dev/null || echo "NOTE: install espeak-ng for Kokoro fallback phonemes: sudo apt install espeak-ng"

echo "== Ollama models (about 8.5 GB total; check free space where Ollama stores models)"
df -h "$HOME" | tail -1
if command -v ollama >/dev/null; then
  LLM=$("$PY" -c "import yaml;print(yaml.safe_load(open('config.yaml'))['llm']['model'])")
  ollama pull "$LLM" || { echo "!! could not pull $LLM. Try: ollama pull qwen3:4b  and set llm.model: qwen3:4b in config.yaml"; }
  ollama pull qwen3-embedding:0.6b || echo "!! embedding model missing: set embed.provider: st in config.yaml (sentence-transformers)"
  ollama pull qwen3:8b || echo "!! judge model qwen3:8b not pulled"
else
  echo "!! ollama not found on PATH"
fi

[ -f .env ] || cp .env.example .env
echo "== Fixtures and tests"
"$PY" tests/make_fixtures.py >/dev/null
"$PY" tests/test_core.py
echo "== Doctor"
"$PY" -m grounded doctor || true
echo
echo "Done. Activate with: source .venv/bin/activate"
