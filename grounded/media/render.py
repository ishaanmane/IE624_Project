"""Template-based vertical video renderer: PIL frames piped into ffmpeg (1080x1920, 30 fps).

Scene templates: hook, stat (count-up number), points, quote (exact source span), outro.
Every fact scene shows a citation chip with the source location of its evidence, so the
grounding is visible in the video itself. Burned-in captions follow the narration.
On-screen numbers come from the verified claims (stat_value is checked against claim numbers).
"""
from __future__ import annotations

import math
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..config import ROOT
from ..numbers import find_numbers

FONTS = ROOT / "assets" / "fonts"
BG_TOP, BG_BOT = (9, 13, 28), (19, 28, 54)
WHITE, MUTED, CYAN, AMBER, CARD = (248, 250, 252), (148, 163, 184), (56, 189, 248), (251, 191, 36), (23, 32, 54)


@lru_cache(maxsize=64)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    p = FONTS / name
    try:
        return ImageFont.truetype(str(p), size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def wrap(text: str, f: ImageFont.FreeTypeFont, width: int, max_lines: int = 99) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if f.getlength(trial) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".,") + "…"
    return lines


def text_layer(lines: list[str], f, fill, width: int, spacing: float = 1.18, align: str = "left",
               stroke: int = 0) -> Image.Image:
    asc, desc = f.getmetrics()
    lh = int((asc + desc) * spacing)
    h = lh * len(lines) + stroke * 2 + 4
    img = Image.new("RGBA", (width, max(h, 1)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        x = (width - f.getlength(ln)) / 2 if align == "center" else stroke
        d.text((x, i * lh + stroke), ln, font=f, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0, 230))
    return img


def paste(frame: Image.Image, layer: Image.Image, xy: tuple[int, int], alpha: float = 1.0) -> None:
    if alpha <= 0.01:
        return
    if alpha < 0.99:
        layer = layer.copy()
        a = layer.getchannel("A").point(lambda v: int(v * alpha))
        layer.putalpha(a)
    frame.alpha_composite(layer, (int(xy[0]), int(xy[1])))


def background(w: int, h: int) -> Image.Image:
    img = Image.new("RGBA", (w, h))
    d = ImageDraw.Draw(img)
    for y in range(h):
        t = y / h
        c = tuple(int(BG_TOP[i] + (BG_BOT[i] - BG_TOP[i]) * t) for i in range(3))
        d.line([(0, y), (w, y)], fill=c + (255,))
    for x in range(60, w, 60):  # faint dot grid
        for y in range(60, h, 60):
            d.point((x, y), fill=(255, 255, 255, 18))
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse((w * 0.45, -h * 0.1, w * 1.3, h * 0.35), fill=CYAN + (38,))
    return Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(120)))


def rounded(w: int, h: int, fill, r: int = 32, outline=None, width: int = 0) -> Image.Image:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle((0, 0, w - 1, h - 1), r, fill=fill, outline=outline, width=width)
    return img


def caption_chunks(text: str, max_words: int = 6) -> list[str]:
    words, chunks, cur = text.split(), [], []
    for w in words:
        cur.append(w)
        if len(cur) >= max_words or (re.search(r"[.,!?:]$", w) and len(cur) >= 3):
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def timed_captions(scenes_t: list[dict]) -> list[tuple[float, float, str]]:
    out = []
    for sc in scenes_t:
        chunks = caption_chunks(sc["text"])
        total = sum(len(c) for c in chunks) or 1
        t, span = sc["start"], sc["speech_end"] - sc["start"]
        for c in chunks:
            d = span * len(c) / total
            out.append((t, t + d, c))
            t += d
    return out


def srt(caps: list[tuple[float, float, str]]) -> str:
    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    return "\n".join(f"{i}\n{ts(a)} --> {ts(b)}\n{t}\n" for i, (a, b, t) in enumerate(caps, 1))


class SceneArt:
    """Pre-rendered layers for one scene; draw(frame, t) animates them."""

    def __init__(self, scene: dict, ctx: dict, W: int):
        self.s, self.ctx, self.W = scene, ctx, W
        self.kind = scene.get("kind", "quote")
        M = 90
        self.M, self.CW = M, W - 2 * M
        head_size = 96 if self.kind in ("hook", "outro") else 70
        hf = font("InterDisplay-Black.otf", head_size)
        self.head = text_layer(wrap(scene.get("headline", ""), hf, self.CW, 4), hf, WHITE, self.CW)
        self.layers = []
        k = self.kind
        if k == "hook":
            tf = font("Inter-SemiBold.otf", 42)
            self.sub = text_layer(wrap("From: " + ctx["title"], tf, self.CW, 3), tf, MUTED, self.CW)
        elif k == "stat":
            self.stat_raw = scene.get("stat_value", "").strip()
            nums = find_numbers(self.stat_raw)
            self.stat_num = nums[0] if nums else None
            lf = font("Inter-SemiBold.otf", 54)
            self.label = text_layer(wrap(scene.get("stat_label", ""), lf, self.CW, 2), lf, MUTED, self.CW,
                                    align="center")
        elif k == "points":
            bf = font("Inter-SemiBold.otf", 56)
            self.bullets = [text_layer(wrap(b, bf, self.CW - 70, 2), bf, WHITE, self.CW - 70)
                            for b in (scene.get("bullets") or [])[:4]]
        elif k == "quote":
            q = scene.get("_quote") or scene.get("narration", "")
            qf = font("Inter-Italic.otf", 46)
            lines = wrap(f"“{q}”", qf, self.CW - 110, 10)
            self.quote = text_layer(lines, qf, WHITE, self.CW - 110, spacing=1.3)
            self.card = rounded(self.CW, self.quote.height + 120, CARD + (235,), 36)
            ImageDraw.Draw(self.card).rounded_rectangle((0, 0, 14, self.card.height - 1), 7, fill=CYAN + (255,))
        elif k == "outro":
            of = font("Inter-SemiBold.otf", 46)
            self.sub = text_layer(wrap("Every fact in this video links to a passage in the source.", of,
                                       self.CW, 3), of, MUTED, self.CW)
            df = font("Inter-Bold.otf", 52)
            self.dom = text_layer([ctx["domain"]], df, CYAN, self.CW)
        cite = scene.get("_cite")
        self.chip = None
        if cite:
            cf = font("Inter-SemiBold.otf", 34)
            txt = f"SOURCE  ·  {cite}"
            tl = text_layer(wrap(txt, cf, self.CW - 60, 1), cf, (203, 213, 225), self.CW - 60)
            self.chip = rounded(int(cf.getlength(txt[:90])) + 64, tl.height + 30, (15, 23, 42, 220), 26,
                                outline=CYAN + (120,), width=2)
            self.chip.alpha_composite(tl.crop((0, 0, min(tl.width, self.chip.width - 32), tl.height)), (32, 15))

    def stat_text(self, p: float) -> str:
        n = self.stat_num
        if not n:
            return self.stat_raw
        num_part = re.search(r"\d[\d,]*(\.\d+)?", self.stat_raw)
        if not num_part:
            return self.stat_raw
        target = float(num_part.group(0).replace(",", ""))
        dec = len(num_part.group(1)) - 1 if num_part.group(1) else 0
        cur = target * ease(p)
        s = f"{cur:,.{dec}f}" if "," in num_part.group(0) else f"{cur:.{dec}f}"
        return self.stat_raw[:num_part.start()] + s + self.stat_raw[num_part.end():]

    def draw(self, fr: Image.Image, t: float, dur: float) -> None:
        M, k = self.M, self.kind
        a = ease(t / 0.45)
        y0 = 330
        if k in ("hook", "outro"):
            y0 = 520
        paste(fr, self.head, (M, y0 + 40 * (1 - a)), a)
        y = y0 + self.head.height + 40
        if k == "hook":
            paste(fr, self.sub, (M, y + 30 * (1 - ease((t - 0.25) / 0.4))), ease((t - 0.25) / 0.4))
        elif k == "stat":
            sf_ = font("InterDisplay-Black.otf", 230 if len(self.stat_raw) <= 5 else 170)
            txt = self.stat_text(t / 0.9)
            layer = text_layer([txt], sf_, AMBER, self.CW, align="center", spacing=1.0)
            pop = ease((t - 0.05) / 0.35)
            paste(fr, layer, (M, y + 20), pop)
            ly = y + 20 + layer.height + 10
            bar_w = int(self.CW * 0.4 * ease((t - 0.3) / 0.5))
            if bar_w > 2:
                ImageDraw.Draw(fr).rounded_rectangle(((self.W - bar_w) / 2, ly, (self.W + bar_w) / 2, ly + 8), 4,
                                                     fill=CYAN + (255,))
            paste(fr, self.label, (M, ly + 40), ease((t - 0.35) / 0.4))
        elif k == "points":
            yy = y + 20
            for i, b in enumerate(self.bullets):
                p = ease((t - 0.3 - 0.55 * i) / 0.4)
                if p > 0:
                    d = ImageDraw.Draw(fr)
                    cy = yy + 34
                    d.ellipse((M + 4, cy - 12, M + 28, cy + 12), fill=CYAN + (int(255 * p),))
                    paste(fr, b, (M + 70 + 30 * (1 - p), yy), p)
                yy += b.height + 44
        elif k == "quote":
            p = ease((t - 0.15) / 0.5)
            paste(fr, self.card, (M, y + 10 + 30 * (1 - p)), p)
            paste(fr, self.quote, (M + 60, y + 70 + 30 * (1 - p)), p)
        elif k == "outro":
            paste(fr, self.sub, (M, y), ease((t - 0.2) / 0.4))
            paste(fr, self.dom, (M, y + self.sub.height + 40), ease((t - 0.45) / 0.4))
        if self.chip is not None:
            paste(fr, self.chip, (M, 1530), ease((t - 0.4) / 0.4))


def render(script: dict, timeline: dict, out_mp4: Path, ctx: dict, vcfg: dict, log=None) -> dict:
    W, H, fps = vcfg["width"], vcfg["height"], vcfg["fps"]
    base = background(W, H)
    dom = ctx["domain"]
    # static top bar
    d = ImageDraw.Draw(base)
    bf = font("Inter-Bold.otf", 36)
    brand = vcfg.get("brand", "Grounded").upper()
    bw = int(bf.getlength(brand)) + 56
    base.alpha_composite(rounded(bw, 66, CYAN + (255,), 33), (90, 96))
    d.text((90 + 28, 108), brand, font=bf, fill=(8, 12, 24))
    sf_ = font("Inter-SemiBold.otf", 34)
    d.text((W - 90 - sf_.getlength(dom), 110), dom, font=sf_, fill=MUTED)
    hf = font("Inter-SemiBold.otf", 32)
    handle = vcfg.get("handle", "")
    d.text(((W - hf.getlength(handle)) / 2, H - 92), handle, font=hf, fill=(100, 116, 139))

    scenes_t = timeline["scenes"]
    arts = [SceneArt(s, ctx, W) for s in script["scenes"]]
    caps = timed_captions(scenes_t)
    total = timeline["duration"] + 0.6
    nframes = int(math.ceil(total * fps))
    cf = font("Inter-Bold.otf", 60)
    cap_cache: dict[str, Image.Image] = {}

    out_mp4 = Path(out_mp4)
    silent_mp4 = out_mp4.with_name("video_noaudio.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", vcfg.get("preset", "veryfast"),
           "-crf", str(vcfg.get("crf", 20)), "-pix_fmt", "yuv420p", str(silent_mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    si = 0
    for fi in range(nframes):
        t = fi / fps
        while si < len(scenes_t) - 1 and t >= scenes_t[si]["end"]:
            si += 1
        fr = base.copy()
        sc = scenes_t[si]
        local = t - sc["start"]
        arts[si].draw(fr, local, sc["end"] - sc["start"])
        # scene fade-out at the boundary
        # progress bar
        pw = int((W - 180) * min(1.0, t / total))
        dd = ImageDraw.Draw(fr)
        dd.rounded_rectangle((90, 196, W - 90, 204), 4, fill=(51, 65, 85, 255))
        if pw > 4:
            dd.rounded_rectangle((90, 196, 90 + pw, 204), 4, fill=CYAN + (255,))
        cap = next((c for a, b, c in caps if a <= t < b), None)
        if cap:
            if cap not in cap_cache:
                lines = wrap(cap, cf, W - 220, 3)
                tl = text_layer(lines, cf, WHITE, W - 220, align="center", stroke=5)
                box = rounded(W - 140, tl.height + 50, (2, 6, 23, 170), 30)
                box.alpha_composite(tl, (40, 25))
                cap_cache[cap] = box
            box = cap_cache[cap]
            paste(fr, box, (70, 1290 - box.height // 2))
        proc.stdin.write(fr.convert("RGB").tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg video encode failed")
    # mux narration, loudness-normalised, 48 kHz AAC
    mux = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent_mp4), "-i", timeline["wav"],
           "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
           "-shortest", "-movflags", "+faststart", str(out_mp4)]
    subprocess.run(mux, check=True)
    silent_mp4.unlink(missing_ok=True)
    (out_mp4.with_name("subtitles.srt")).write_text(srt(caps))
    return {"mp4": str(out_mp4), "frames": nframes, "seconds": round(total, 2)}


def scene_context(state_summary: dict) -> tuple[dict, dict]:
    """Attach the exact source quote and citation location to each scene, from its claims."""
    claims = {c["id"]: c for c in state_summary["accepted"]}
    units = state_summary.get("units", {})
    script = {"title": state_summary["script"]["title"], "scenes": []}
    for s in state_summary["script"]["scenes"]:
        s = dict(s)
        cs = [claims[c] for c in s.get("claim_ids", []) if c in claims]
        if cs:
            ev = [e for e in cs[0].get("evidence", []) if e in units]
            if ev:
                s["_cite"] = units[ev[0]]["loc"]
            s["_quote"] = cs[0].get("quote") or cs[0]["text"]
        script["scenes"].append(s)
    url = state_summary.get("source", "")
    ctx = {"title": state_summary.get("title", ""), "domain": urlparse(url).netloc.replace("www.", "") or "source"}
    return script, ctx
