#!/usr/bin/env bash
# Start the Grounded Shorts studio (web UI) and a link to open it from another device.
#
#   bash serve.sh               UI + Cloudflare quick tunnel: prints https://<random>.trycloudflare.com
#                               (no account needed; the link changes every time you start it)
#   bash serve.sh --tailscale   UI + Tailscale serve: https://<this-machine>.<tailnet>.ts.net
#                               (only devices logged in to your tailnet can open it)
#   bash serve.sh --tailscale --funnel   same name, but public on the internet
#   bash serve.sh --local       UI on http://localhost:8000 only
#   bash serve.sh --lan         UI on http://<this-machine-ip>:8000 for devices on the same Wi-Fi
#   bash serve.sh --mock        rehearsal mode: no GPU, rule-based stand-in model (combine with any option)
#
# Behind a public link, set a PIN so nobody else can queue jobs on your GPU:
#   GROUNDED_PIN=2711 bash serve.sh
#
# Ctrl+C stops the UI and the tunnel.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
PORT="${PORT:-8000}"
MODE=cloudflare; FUNNEL=0; HOST=127.0.0.1
for a in "$@"; do
  case "$a" in
    --local) MODE=local ;;
    --lan) MODE=local; HOST=0.0.0.0 ;;
    --tailscale) MODE=tailscale ;;
    --funnel) FUNNEL=1 ;;
    --mock) export GROUNDED_MOCK=1 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "Unknown option: $a (see: bash serve.sh --help)"; exit 1 ;;
  esac
done
mkdir -p .cache/bin
export PATH="$ROOT/.cache/bin:$PATH"

# ---------------------------------------------------------------- python deps
PY="$ROOT/.venv/bin/python"; [ -x "$PY" ] || PY=python3
if ! "$PY" -c "import fastapi, uvicorn, multipart" 2>/dev/null; then
  echo "== Installing the web server packages (fastapi, uvicorn, python-multipart)"
  if command -v uv >/dev/null; then uv pip install --python "$PY" -q fastapi uvicorn python-multipart
  else "$PY" -m pip install -q fastapi uvicorn python-multipart; fi
fi

# ---------------------------------------------------------------- models
if [ "${GROUNDED_MOCK:-0}" != "1" ]; then
  if ! curl -sf http://localhost:11434/api/tags >/dev/null; then
    echo "!! Ollama is not answering on localhost:11434. Start it first:  ollama serve"; exit 1
  fi
  LLM=$("$PY" -c "import yaml;print(yaml.safe_load(open('config.yaml'))['llm']['model'])")
  echo "== Loading $LLM and the embedding model into GPU memory (first job starts faster)"
  curl -s http://localhost:11434/api/generate -d "{\"model\":\"$LLM\",\"keep_alive\":\"2h\"}" >/dev/null || true
  curl -s http://localhost:11434/api/embed -d '{"model":"qwen3-embedding:0.6b","input":"warm up","keep_alive":"2h"}' >/dev/null || true
fi

# ---------------------------------------------------------------- web server
PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done
  if [ "$MODE" = tailscale ]; then tailscale serve reset >/dev/null 2>&1 || true; fi
  echo; echo "Stopped."
}
trap cleanup EXIT INT TERM

"$PY" -m uvicorn web.server:app --host "$HOST" --port "$PORT" --log-level warning &
PIDS+=($!)
for _ in $(seq 1 40); do curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null && break; sleep 0.5; done
curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null || { echo "!! The UI did not start. See the error above."; exit 1; }

# keep the box awake while serving (no-op where systemd-inhibit is missing)
if command -v systemd-inhibit >/dev/null; then
  systemd-inhibit --what=sleep:idle --who=grounded --why="Grounded demo is running" sleep infinity 2>/dev/null &
  PIDS+=($!)
fi

URL="http://localhost:$PORT"
# ---------------------------------------------------------------- tunnels
if [ "$MODE" = cloudflare ]; then
  if ! command -v cloudflared >/dev/null; then
    case "$(uname -m)" in x86_64) ARCH=amd64 ;; aarch64|arm64) ARCH=arm64 ;; *) ARCH=386 ;; esac
    echo "== Downloading cloudflared (about 40 MB) into .cache/bin"
    curl -fsSL -o .cache/bin/cloudflared \
      "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$ARCH"
    chmod +x .cache/bin/cloudflared
  fi
  LOG=.cache/cloudflared.log; : > "$LOG"
  # HTTP/2 over TCP 443/7844, not QUIC: campus networks (IITB included) block the UDP that QUIC needs,
  # which leaves the link handed out but never connected (Cloudflare error 1033).
  cloudflared tunnel --no-autoupdate --protocol "${CF_PROTOCOL:-http2}" --url "http://127.0.0.1:$PORT" >"$LOG" 2>&1 &
  PIDS+=($!)
  echo "== Opening a Cloudflare tunnel"
  URL=""
  for _ in $(seq 1 60); do
    # cloudflared first logs api.trycloudflare.com (where it asks for a tunnel); the link is the other one
    URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOG" | grep -v '^https://api\.' | head -1 || true)
    [ -n "$URL" ] && break; sleep 0.5
  done
  [ -n "$URL" ] || { echo "!! No tunnel link after 30 s. Last lines of $LOG:"; tail -5 "$LOG"; echo "Try: bash serve.sh --tailscale"; exit 1; }
  # the link exists before the tunnel is connected; wait for Cloudflare to confirm the connection
  echo "== Waiting for Cloudflare to connect the tunnel"
  OK=0
  for _ in $(seq 1 90); do
    if grep -q "Registered tunnel connection" "$LOG"; then OK=1; break; fi
    sleep 0.5
  done
  if [ "$OK" != 1 ]; then
    echo "!! The tunnel did not connect within 45 s. Last errors in $LOG:"
    grep -E "ERR|WRN" "$LOG" | tail -4
    echo "   Try another network (phone hotspot), or: bash serve.sh --tailscale"
    exit 1
  fi
  # A new quick-tunnel name takes a little while to appear in DNS. If a browser on this network looks it up
  # too early, the network's DNS server caches "does not exist" (browser error: dnsNotFound) for minutes.
  # So check the link end to end through Cloudflare's own DNS (DNS over HTTPS), which leaves the local
  # DNS cache untouched, and only print it once it answers.
  echo "== Waiting until the link answers from the internet (do not open it yet)"
  LIVE=0
  for _ in $(seq 1 45); do
    if curl -sf --max-time 8 --doh-url https://cloudflare-dns.com/dns-query "$URL/api/health" >/dev/null 2>&1; then
      LIVE=1; break
    fi
    sleep 2
  done
  if [ "$LIVE" = 1 ]; then
    echo "   The link answers from outside."
  else
    echo "!! The link did not answer within 90 s through Cloudflare's DNS. It may still come up."
    echo "   Check: curl --doh-url https://cloudflare-dns.com/dns-query $URL/api/health"
  fi
elif [ "$MODE" = tailscale ]; then
  command -v tailscale >/dev/null || { echo "!! tailscale is not installed: curl -fsSL https://tailscale.com/install.sh | sh"; exit 1; }
  tailscale status >/dev/null 2>&1 || { echo "!! Tailscale is not logged in. Run: sudo tailscale up"; exit 1; }
  CMD=serve; [ "$FUNNEL" = 1 ] && CMD=funnel
  if ! tailscale "$CMD" --bg "$PORT" >/dev/null 2>&1; then
    echo "!! 'tailscale $CMD' was refused. Run once:  sudo tailscale set --operator=\$USER"
    [ "$FUNNEL" = 1 ] && echo "   Funnel must also be allowed for this machine in the Tailscale admin console."
    exit 1
  fi
  NAME=$(tailscale status --json | "$PY" -c "import sys,json;print(json.load(sys.stdin)['Self']['DNSName'].rstrip('.'))")
  URL="https://$NAME"
elif [ "$HOST" = 0.0.0.0 ]; then
  URL="http://$(hostname -I | awk '{print $1}'):$PORT"
fi

# ---------------------------------------------------------------- banner
echo
echo "  ┌──────────────────────────────────────────────────────────────┐"
printf "  │  Grounded Shorts studio is live                              │\n"
echo "  └──────────────────────────────────────────────────────────────┘"
echo "    Open:   $URL"
[ -n "${GROUNDED_PIN:-}" ] && echo "    PIN:    $GROUNDED_PIN"
[ "${GROUNDED_MOCK:-0}" = "1" ] && echo "    Mode:   rehearsal (stand-in model, not real results)"
echo "    On this machine: http://localhost:$PORT"
if [ "$MODE" = cloudflare ]; then
  echo "    If a browser says the site can't be found (dnsNotFound), this network's DNS cached the name"
  echo "    before it existed: use mobile data, or turn on DNS over HTTPS in the browser, or wait ~15 min."
fi
echo "    Runs are saved in runs/*_ui/. Press Ctrl+C to stop."
if command -v qrencode >/dev/null && [ "$URL" != "http://localhost:$PORT" ]; then
  echo; qrencode -t ansiutf8 -m 2 "$URL"
fi
echo
wait "${PIDS[0]}"
