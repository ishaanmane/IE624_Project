"""Presentation UI for Grounded Shorts.

Upload a PDF or HTML article (or paste a link), pick the model and the output,
watch each agent work, then download the MP4 or the LinkedIn .txt.

  bash serve.sh                  # UI + public Cloudflare link (see serve.sh for options)
  uvicorn web.server:app --port 8000

Environment:
  GROUNDED_PIN=1234     ask for this PIN before a job starts (recommended behind a public tunnel)
  GROUNDED_MOCK=1       rule-based stand-in model, hash embeddings, silent audio (rehearsal without a GPU)
  GROUNDED_VIDEO_TTL_MIN=5   videos made here are deleted this many minutes after they are made (web/cleanup.py)
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
import traceback
import uuid
from pathlib import Path

import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from grounded.config import ROOT, load_config
from grounded.extract import doc_id_for, fetch, parse_html, parse_pdf
from grounded.graph import Pipeline, summarize
from grounded.log import RunLog, slug
from grounded.package import final_posts, preview_html

from . import cleanup

WEB = Path(__file__).resolve().parent
UPLOADS = ROOT / "runs" / "_uploads"
MAX_UPLOAD = 40 * 1024 * 1024
MOCK = os.environ.get("GROUNDED_MOCK") == "1"
PIN = os.environ.get("GROUNDED_PIN", "").strip()
MOCK_DELAY = float(os.environ.get("GROUNDED_MOCK_DELAY", "0.35"))

# What the person picks in the UI -> Ollama model tag. Perks are shown by the front end.
MODELS = {
    "qwen": {"label": "Qwen3-4B Instruct", "model": "qwen3:4b-instruct-2507-q4_K_M", "think": False},
    # Gemma has no thinking switch. 12k context is plenty for variant C (evidence pack is ~4k tokens)
    # and keeps the 12B model plus its KV cache on a 16 GB card instead of spilling to the CPU.
    "gemma": {"label": "Gemma3-12B", "model": "gemma3:12b", "think": None, "num_ctx": 12288},
}
OUTPUTS = ("video", "linkedin")
SKILLS = ("scriptwriting",)  # skills/<name>/SKILL.md, loaded into the writer prompts


# ----------------------------------------------------------------------------- jobs
class Job:
    def __init__(self, model: str, output: str, source_label: str, path: Path | None, url: str | None,
                 source_link: str | None, skill: str | None = None):
        self.id = uuid.uuid4().hex[:10]
        self.model, self.output, self.skill = model, output, skill
        self.source_label, self.path, self.url, self.source_link = source_label, path, url, source_link
        self.status = "queued"
        self.events: list[dict] = []
        self.result: dict | None = None
        self.error: str | None = None
        self.t0 = time.time()
        self.started: float | None = None
        self.finished: float | None = None
        self.run_dir: Path | None = None
        self.lock = threading.Lock()

    def push(self, **ev) -> None:
        ev["t"] = round(time.time() - (self.started or self.t0), 2)
        with self.lock:
            self.events.append(ev)
        if MOCK and ev.get("type") == "agent":
            time.sleep(MOCK_DELAY)  # so the rehearsal mode is watchable

    def say(self, agent: str, state: str, text: str, **extra) -> None:
        self.push(type="agent", agent=agent, state=state, text=text, **extra)


JOBS: dict[str, Job] = {}
QUEUE: "queue.Queue[Job]" = queue.Queue()


def queue_position(job: Job) -> int:
    waiting = [j for j in JOBS.values() if j.status == "queued" and j.t0 <= job.t0]
    return len(waiting)


# ----------------------------------------------------------------------------- pipeline hooks
NODE_AGENT = {
    "prepare": ("indexer", "Cutting the article into passages and building the search index"),
    "plan": ("planner", "Reading the title and introduction to decide what to look for"),
    "retrieve": ("researcher", "Searching the passages by keyword and by meaning"),
    "draft": ("writer", "Drafting short claims, each with a word-for-word quote from the source"),
    "verify": ("checker", "Checking numbers and quotes in code, then reading each claim against its evidence"),
    "revise": ("fixer", "Repairing the claims that failed: re-citing, fetching more evidence or narrowing"),
    "settle": ("editor", "Keeping only claims that passed the check"),
    "write": ("writer", "Writing the script and the posts from verified claims only"),
    "surface": ("editor", "Checking that every number on screen comes from a verified claim"),
    "fix": ("writer", "Rewriting the parts the editor flagged"),
    "sanitize": ("editor", "Removing anything that is still unsupported"),
}
ACTION_WORD = {"recite": "re-cite", "retrieve": "fetch more evidence", "narrow": "narrow", "drop": "drop"}


class UIPipeline(Pipeline):
    """Same graph; also announces each node when it starts."""

    def _timed(self, name, fn):
        inner = super()._timed(name, fn)

        def wrapper(state):
            self.log.event("node_start", node=name, round=state.get("round", 0))
            return inner(state)
        return wrapper


class UILog(RunLog):
    """Writes events.jsonl as usual and turns each event into a short line for the crew board."""

    def __init__(self, run_dir: Path, job: Job):
        super().__init__(run_dir)
        self.job = job
        self.units: dict = {}

    def event(self, kind: str, **d) -> None:
        super().event(kind, **d)
        try:
            self._ui(kind, d)
        except Exception as e:  # the board must never break a run
            self.job.push(type="note", text=f"(board) {type(e).__name__}: {e}")

    def _ui(self, kind: str, d: dict) -> None:
        j = self.job
        if kind == "node_start":
            agent, text = NODE_AGENT.get(d["node"], (None, None))
            if d["node"] == "verify" and d.get("round"):
                text = "Re-checking the repaired claims"
            if agent:
                j.say(agent, "working", text)
        elif kind == "prepare":
            j.say("indexer", "done", f"{d.get('chunks', d.get('units'))} passages indexed for {d.get('mode', 'full-text')} search")
        elif kind == "plan":
            qs = d.get("questions", [])
            j.push(type="plan", questions=qs)
            j.say("planner", "done", f"Wrote {len(qs)} research questions")
        elif kind == "retrieve":
            j.say("researcher", "done", f"Picked {len(d.get('evidence', []))} passages as evidence")
        elif kind == "draft":
            cl = d.get("claims", [])
            j.push(type="claims", claims=[{"id": c["id"], "text": c["text"], "quote": c.get("quote", ""),
                                           "kind": c.get("kind", "")} for c in cl])
            j.say("writer", "done", f"Drafted {len(cl)} claims")
        elif kind == "verify":
            v = d.get("verdicts", {})
            labels = {k: {"label": x.get("label"), "problem": (x.get("problem") or "")[:220]} for k, x in v.items()}
            j.push(type="verdicts", round=d.get("round", 0), labels=labels)
            ok = sum(1 for x in v.values() if x.get("label") == "supported")
            bad = len(v) - ok
            j.say("checker", "done" if not bad else "warn",
                  f"All {ok} claims supported" if not bad else f"{ok} supported, {bad} need work")
        elif kind == "revise":
            acts = d.get("actions", [])
            j.push(type="revise", round=d.get("round"), actions=[
                {"claim": a["claim"], "action": a["action"], "drop": a.get("drop"), "before": a.get("before", ""),
                 "after": a.get("after", "")} for a in acts])
            words = ", ".join(f"{a['claim']} {ACTION_WORD.get(a['action'], a['action'])}" for a in acts)
            j.say("fixer", "done", f"Round {d.get('round')}: {words}" if acts else "Nothing to repair")
        elif kind == "settle":
            acc, fl = d.get("accepted", []), d.get("flagged", [])
            j.push(type="settle", accepted=acc, flagged=fl)
            j.say("editor", "done", f"Kept {len(acc)} claims" + (f", set aside {len(fl)}" if fl else ""))
        elif kind == "write":
            sc = (d.get("script") or {}).get("scenes", [])
            j.say("writer", "done", f"Script ready: {len(sc)} scenes, plus the posts")
        elif kind == "surface":
            hard = d.get("hard_issues", [])
            j.say("editor", "done" if not hard else "warn",
                  "Every number on screen traces to a verified claim" if not hard
                  else f"Found {len(hard)} thing(s) on screen without support")
        elif kind == "fix":
            j.say("writer", "done", "Applied the editor's fixes")
        elif kind == "sanitize":
            ed = d.get("edits") or []
            j.say("editor", "done", f"Removed {len(ed)} unsupported bit(s)" if ed else "Nothing left to remove")
        elif kind == "llm":
            j.push(type="llm", role=d.get("role"), seconds=d.get("seconds"),
                   tokens=(d.get("prompt_tokens") or 0) + (d.get("completion_tokens") or 0))
        elif kind in ("llm_retry", "llm_schema_error"):
            j.push(type="llm", role=d.get("role"), retry=True, seconds=d.get("seconds", 0), tokens=0)
        elif kind == "tts_fallback":
            j.say("narrator", "warn", "Voice engine unavailable, using a silent timing track")


# ----------------------------------------------------------------------------- the run
def build_config(job: Job) -> dict:
    pipe = {"writer_skill": job.skill}
    if MOCK:
        return load_config(None, {"llm": {"provider": "mock"}, "embed": {"provider": "hash"},
                                  "tts": {"engine": "silent"}, "pipeline": pipe})
    m = MODELS[job.model]
    over = {"model": m["model"], **({"num_ctx": m["num_ctx"]} if m.get("num_ctx") else {})}
    cfg = load_config(None, {"llm": over, "pipeline": pipe})
    if m["think"] is None:
        cfg["llm"].pop("think", None)
    return cfg


def load_source(job: Job) -> dict:
    if job.path:
        data = job.path.read_bytes()
        kind = "pdf" if data[:4] == b"%PDF" else "html"
    else:
        data, kind = fetch(job.url)
    shown = job.source_link or job.url or job.source_label
    doc = parse_pdf(data, shown) if kind == "pdf" else parse_html(data, shown)
    doc["doc_id"] = doc_id_for(job.source_link or job.url or ("upload-" + slug(job.source_label)))
    if not doc.get("title") or doc["title"] == "Untitled":
        doc["title"] = Path(job.source_label).stem.replace("_", " ").replace("-", " ")
    if len(doc["paragraphs"]) < 3:
        raise ValueError("Found almost no text in this file. Scanned PDFs (images of pages) are not supported.")
    return doc, kind


def linkedin_txt(summary: dict, model_label: str) -> str:
    posts = final_posts(summary)
    units = summary.get("units", {})
    lines = [posts["linkedin_post"], "", "", "-" * 60,
             "Fact sheet: every claim in the post was checked against the source.",
             f"Article: {summary.get('title', '')}", f"Source: {summary.get('source', '')}",
             f"Model: {model_label}. Made with Grounded Shorts (IE624).", ""]
    for i, c in enumerate(summary.get("accepted", []), 1):
        loc = "; ".join(units[e]["loc"] for e in c.get("evidence", []) if e in units)
        lines += [f"{i}. {c['text']}", f"   Source says: \"{c.get('quote', '')}\"", f"   Where: {loc or 'n/a'}", ""]
    if summary.get("flagged"):
        lines.append("Set aside during fact-checking (not used):")
        for f in summary["flagged"]:
            lines.append(f"- {f['claim']['text']} ({f['reason']})")
    return "\n".join(lines).strip() + "\n"


def posts_txt(summary: dict) -> str:
    p = final_posts(summary)
    return (f"YOUTUBE TITLE\n{p['youtube_title']}\n\nYOUTUBE DESCRIPTION\n{p['youtube_description']}\n\n"
            f"INSTAGRAM CAPTION\n{p['instagram_caption']}\n\nLINKEDIN POST\n{p['linkedin_post']}\n")


def run_job(job: Job) -> None:
    job.status, job.started = "running", time.time()
    model_label = "Rule-based stand-in (rehearsal mode)" if MOCK else MODELS[job.model]["label"]
    if job.skill:
        model_label += f" with the {job.skill} skill"
    job.push(type="start", model=model_label, output=job.output, mock=MOCK, skill=job.skill)
    cfg = build_config(job)

    job.say("reader", "working", f"Opening {job.source_label}")
    doc, kind = load_source(job)
    job.push(type="doc", title=doc["title"], paragraphs=len(doc["paragraphs"]), tokens=doc["n_tokens"], kind=kind)
    job.say("reader", "done", f"Read “{doc['title'][:80]}”: {len(doc['paragraphs'])} paragraphs, "
                              f"about {doc['n_tokens']:,} tokens")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = UILog(ROOT / "runs" / f"{stamp}_{slug(doc['doc_id'])}_C_ui", job)
    job.run_dir = log.dir
    log.save("doc.json", doc)
    log.save("config.json", {**cfg, "ui": {"model": job.model, "output": job.output}})

    pipe = UIPipeline(cfg, log)
    state = pipe.run(doc, "C")
    summary = summarize(state, pipe.llm)
    if state.get("error"):
        log.save("result.json", summary)
        msg = state["error"]
        if "no accepted claims" in msg:
            msg = "No claim survived the fact-check, so there is nothing safe to publish. Try the other model."
        raise RuntimeError(msg)

    files = {}
    if job.output == "video":
        from grounded.media.render import render, scene_context
        from grounded.media.tts import narrate

        script, ctx = scene_context(summary)
        n = len(script["scenes"])
        job.say("narrator", "working", f"Recording the voice-over for {n} scenes")
        t0 = time.time()
        tl = narrate([s["narration"] for s in script["scenes"]], log.dir / "audio", cfg["tts"],
                     cfg["video"]["scene_pad_s"], log)
        (log.dir / "timeline.json").write_text(json.dumps(tl, indent=2))
        t1 = time.time()
        job.say("narrator", "done", f"{tl['duration']:.1f} s of narration"
                + (f" at {tl['speed']}x speed" if abs(tl["speed"] - 1) > 0.01 else ""))
        job.say("director", "working", f"Rendering {n} scenes at 1080 x 1920 with captions and source chips")
        r = render(script, tl, log.dir / "video.mp4", ctx, cfg["video"], log)
        info = {"tts_engine": tl["engine"], "tts_speed": tl["speed"], "duration_s": tl["duration"],
                "tts_seconds": round(t1 - t0, 2), "render_seconds": round(time.time() - t1, 2), **r}
        summary["media"] = info
        log.event("media", **info)
        job.say("director", "done", f"Video ready: {r['seconds']:.0f} s, {r['frames']:,} frames")
        files["mp4"] = log.dir / "video.mp4"
        if (log.dir / "subtitles.srt").exists():
            files["srt"] = log.dir / "subtitles.srt"
        (log.dir / "posts.txt").write_text(posts_txt(summary))
        files["posts"] = log.dir / "posts.txt"
    else:
        (log.dir / "linkedin_post.txt").write_text(linkedin_txt(summary, model_label))
        files["txt"] = log.dir / "linkedin_post.txt"

    log.save("result.json", summary)
    preview_html(summary, log.dir)
    units = summary.get("units", {})
    tot = summary.get("llm", {}).get("total", {})
    job.result = {
        "title": summary.get("title"), "source": summary.get("source"), "output": job.output,
        "model": model_label, "skill": job.skill, "files": {k: str(v.name) for k, v in files.items()},
        "download_name": slug(summary.get("title") or "grounded", 50),
        "linkedin": final_posts(summary)["linkedin_post"] if job.output == "linkedin" else None,
        "posts": final_posts(summary),
        "claims": [{"id": c["id"], "text": c["text"], "quote": c.get("quote", ""),
                    "loc": "; ".join(units[e]["loc"] for e in c.get("evidence", []) if e in units),
                    "revised": bool(c.get("revised"))} for c in summary.get("accepted", [])],
        "flagged": [{"id": f["claim"]["id"], "text": f["claim"]["text"], "reason": f["reason"]}
                    for f in summary.get("flagged", [])],
        "stats": {"seconds": round(time.time() - job.started, 1), "llm_calls": tot.get("calls", 0),
                  "tokens": tot.get("prompt_tokens", 0) + tot.get("completion_tokens", 0),
                  "rounds": summary.get("revision_rounds", 0),
                  "first_pass": summary.get("first_round_supported", 0), "drafted": summary.get("claims_draft_n", 0),
                  "duration_s": (summary.get("media") or {}).get("duration_s")},
        "run_dir": str(log.dir.relative_to(ROOT)),
        "expires_at": cleanup.expires_at(log.dir) if job.output == "video" else None,
        "ttl_min": cleanup.TTL_MIN,
    }


def friendly(e: Exception) -> str:
    msg = str(e) or type(e).__name__
    if "no main text" in msg:
        return ("Could not find article text in that page. Save it from the browser as a complete web page, "
                "or upload the article's PDF.")
    if "Cannot reach Ollama" in msg or "cannot reach Ollama" in msg:
        return "The model server is not running on the GPU box. Start it with: ollama serve"
    if "not found. Run: ollama pull" in msg:
        return msg.split("Ollama ", 1)[-1]
    if isinstance(e, requests.RequestException):
        return f"Could not download that link ({msg[:160]}). Save the page or PDF and upload the file instead."
    return msg


def worker() -> None:
    while True:
        job = QUEUE.get()
        try:
            run_job(job)
            job.status = "done"
            job.push(type="done")
        except Exception as e:
            job.status = "error"
            job.error = friendly(e)
            job.push(type="error", text=job.error)
            if job.run_dir:
                (job.run_dir / "ui_error.txt").write_text(traceback.format_exc())
            traceback.print_exc()
        finally:
            job.finished = time.time()
            QUEUE.task_done()


def sweeper() -> None:
    """Deletes studio videos older than GROUNDED_VIDEO_TTL_MIN (default 5 min). Also runs once at start-up."""
    while True:
        try:
            for rec in cleanup.sweep():
                if rec.get("deleted"):
                    print(f"[cleanup] {rec['run']}: deleted {', '.join(rec['deleted'])} (age {rec['age_min']} min)",
                          flush=True)
        except Exception:
            traceback.print_exc()
        time.sleep(20)


threading.Thread(target=worker, daemon=True).start()
threading.Thread(target=sweeper, daemon=True).start()

# ----------------------------------------------------------------------------- HTTP
app = FastAPI(title="Grounded Shorts", docs_url=None, redoc_url=None)


def _gpu() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout.strip().splitlines()
        if out:
            name, used, total = [x.strip() for x in out[0].split(",")]
            return f"{name.replace('NVIDIA GeForce ', '')}, {float(used) / 1024:.1f} of {float(total) / 1024:.0f} GB in use"
    except Exception:
        return None
    return None


@app.get("/api/health")
def health():
    cfg = load_config()
    models = {}
    ollama_ok = False
    if not MOCK:
        try:
            tags = {m["name"] for m in requests.get(cfg["llm"]["host"] + "/api/tags", timeout=3).json()["models"]}
            ollama_ok = True
            for k, m in MODELS.items():
                models[k] = m["model"] in tags or (m["model"] + ":latest") in tags
        except Exception:
            pass
    else:
        ollama_ok, models = True, {k: True for k in MODELS}
    busy = [j for j in JOBS.values() if j.status in ("queued", "running")]
    return {"ok": ollama_ok, "mock": MOCK, "pin_required": bool(PIN), "models": models, "gpu": None if MOCK else _gpu(),
            "busy": len(busy)}


@app.post("/api/jobs")
async def create_job(request: Request, model: str = Form(...), output: str = Form(...),
                     file: UploadFile | None = File(None), url: str = Form(""), source_link: str = Form(""),
                     pin: str = Form(""), skill: str = Form("")):
    if PIN and pin.strip() != PIN:
        raise HTTPException(403, "Wrong PIN. Ask the presenter for the PIN shown in the terminal.")
    if model not in MODELS or output not in OUTPUTS:
        raise HTTPException(400, "Pick a model and an output.")
    url, source_link = url.strip(), source_link.strip()
    path = None
    if file is not None and file.filename:
        name = Path(file.filename).name
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
        if ext not in ("pdf", "html", "htm"):
            raise HTTPException(400, "Upload a .pdf, .html or .htm file.")
        data = await file.read()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "That file is over 40 MB. Try the article's own PDF or a saved web page.")
        if not data:
            raise HTTPException(400, "That file is empty.")
        UPLOADS.mkdir(parents=True, exist_ok=True)
        path = UPLOADS / f"{uuid.uuid4().hex[:8]}_{re.sub(r'[^A-Za-z0-9._-]', '_', name)}"
        path.write_bytes(data)
        label = name
    elif url:
        if not re.match(r"^https?://", url):
            raise HTTPException(400, "A link must start with http:// or https://")
        label = url
    else:
        raise HTTPException(400, "Add a PDF or HTML file, or paste a link.")
    if source_link and not re.match(r"^https?://", source_link):
        raise HTTPException(400, "The source link must start with http:// or https://")
    skill = skill.strip() or None
    if skill and skill not in SKILLS:
        raise HTTPException(400, "Unknown writing skill.")
    job = Job(model, output, label, path, url or None, source_link or None, skill)
    JOBS[job.id] = job
    QUEUE.put(job)
    return {"id": job.id}


@app.get("/api/jobs/{jid}")
def job_status(jid: str, after: int = 0):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404, "This job is gone (the server was restarted). Start a new one.")
    with job.lock:
        evs = job.events[after:]
        n = len(job.events)
    end = job.finished or time.time()
    result = job.result if job.status == "done" else None
    if result and result.get("expires_at"):
        result = {**result, "expires_in": max(0.0, round(result["expires_at"] - time.time(), 1))}
    return {"status": job.status, "queue": queue_position(job) if job.status == "queued" else 0,
            "events": evs, "next": n, "result": result,
            "error": job.error, "elapsed": round(end - (job.started or end), 1)}


@app.get("/api/jobs/{jid}/file/{kind}")
def job_file(jid: str, kind: str, inline: int = 0):
    job = JOBS.get(jid)
    if not job or not job.result or kind not in job.result["files"]:
        raise HTTPException(404, "File not found.")
    p = job.run_dir / job.result["files"][kind]
    if not p.exists():
        if kind == "mp4":
            raise HTTPException(410, f"This video was deleted {cleanup.TTL_MIN:g} minutes after it was made. "
                                     "Make it again for a new copy.")
        raise HTTPException(404, "File not found.")
    ext = {"mp4": "mp4", "srt": "srt", "txt": "txt", "posts": "txt"}[kind]
    suffix = {"posts": "_posts", "txt": "_linkedin", "srt": "_captions"}.get(kind, "")
    media = {"mp4": "video/mp4", "srt": "text/plain", "txt": "text/plain", "posts": "text/plain"}[kind]
    name = f"{job.result['download_name']}{suffix}.{ext}"
    if inline:
        return FileResponse(p, media_type=media)
    return FileResponse(p, media_type=media, filename=name)


# ----------------------------------------------------------------------------- qualitative assessment
ARM_LABEL = {"A": "Full article", "B": "RAG", "C": "RAG + verify"}
DOC_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,80}$")


def _arm_runs() -> dict[str, dict[str, Path]]:
    """runs/arms_<doc>_<V>/ folders made by eval/render_arms.py that hold a finished video."""
    out: dict[str, dict[str, Path]] = {}
    for d in sorted((ROOT / "runs").glob("arms_*_[ABC]")):
        doc, v = d.name[len("arms_"):-2], d.name[-1]
        if DOC_RE.match(doc) and (d / "video.mp4").is_file() and (d / "result.json").is_file():
            out.setdefault(doc, {})[v] = d
    return out


def _judge(doc: str, v: str, split: str = "test", tag: str = "main") -> dict:
    """Per-judge counts, and the claims that BOTH judges marked as not supported."""
    per, bad = {}, {}
    for j in ("qwen3-8b", "gemma3-12b"):
        f = ROOT / "results" / "judge" / j / tag / split / v / f"{doc}.json"
        if not f.is_file():
            continue
        x = json.loads(f.read_text())
        cl = x.get("claims", [])
        per[j] = {"claims": len(cl), "unsupported": sum(1 for c in cl if c.get("label") != "supported")}
        bad[j] = {c["text"].strip().lower(): c["text"] for c in cl if c.get("label") != "supported"}
    both = []
    if len(bad) == 2:
        a, b = bad.values()
        both = [a[k] for k in a if k in b]
    return {"judges": per, "flagged_by_both": both}


@app.get("/api/arms")
def arms():
    docs = []
    for doc, runs in _arm_runs().items():
        items = []
        for v in sorted(runs):
            d = runs[v]
            r = json.loads((d / "result.json").read_text())
            tl = json.loads((d / "timeline.json").read_text()) if (d / "timeline.json").is_file() else {}
            items.append({
                "variant": v, "label": ARM_LABEL[v],
                "duration_s": tl.get("duration"), "speed": tl.get("speed"),
                "script_title": (r.get("script") or {}).get("title"),
                "narration": [sc.get("narration", "") for sc in (r.get("script") or {}).get("scenes", [])],
                "llm_calls": (r.get("llm") or {}).get("total", {}).get("calls"),
                "seconds": r.get("seconds"),
                **_judge(doc, v, r.get("split") or "test"),
            })
        title = json.loads((runs[min(runs)] / "result.json").read_text()).get("title")
        docs.append({"doc": doc, "title": title, "arms": items})
    return {"docs": docs}


@app.get("/api/arms/{doc}/{v}/video")
def arm_video(doc: str, v: str):
    run = _arm_runs().get(doc, {}).get(v) if DOC_RE.match(doc) and v in ARM_LABEL else None
    if not run:
        raise HTTPException(404, "No rendered video for that arm. Run: python eval/render_arms.py --doc <id>")
    return FileResponse(run / "video.mp4", media_type="video/mp4")


@app.exception_handler(HTTPException)
async def http_error(_, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


app.mount("/fonts", StaticFiles(directory=ROOT / "assets" / "fonts"), name="fonts")
app.mount("/", StaticFiles(directory=WEB / "static", html=True), name="static")
