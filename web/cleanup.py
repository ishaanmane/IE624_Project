"""Delete videos made through the web studio once they are older than N minutes (default 5).

  python -m web.cleanup                  # one sweep
  python -m web.cleanup --watch          # sweep every 20 s until Ctrl+C
  python -m web.cleanup --dry-run        # list what would go, delete nothing
  python -m web.cleanup --minutes 10     # another limit (or set GROUNDED_VIDEO_TTL_MIN)

What is deleted, per run: video.mp4, video_noaudio.mp4 and the audio/ folder (narration WAVs).
The text record of the run (claims, verdicts, script, posts, captions) stays for the log.

Only folders named runs/*_ui/ are touched, i.e. runs started from the web studio. Videos made with
`python -m grounded make` or by the evaluation scripts are never deleted.

The web server (web/server.py) runs the same sweep every 20 s, including once at start-up, so this
script is only needed if the server was stopped while videos were still young. Cron backup:
  * * * * * cd ~/workspace/ie624_project && .venv/bin/python -m web.cleanup
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
TTL_MIN = float(os.environ.get("GROUNDED_VIDEO_TTL_MIN", "5"))
MEDIA_FILES = ("video.mp4", "video_noaudio.mp4")
MEDIA_DIRS = ("audio",)


def ttl_seconds(minutes: float | None = None) -> float:
    return 60.0 * (TTL_MIN if minutes is None else minutes)


def ui_runs() -> list[Path]:
    if not RUNS.is_dir():
        return []
    return [d for d in RUNS.iterdir() if d.is_dir() and d.name.endswith("_ui")]


def made_at(run_dir: Path) -> float | None:
    """When the video was finished (mtime of video.mp4), or None if there is no video."""
    p = run_dir / "video.mp4"
    return p.stat().st_mtime if p.exists() else None


def expires_at(run_dir: Path, minutes: float | None = None) -> float | None:
    t = made_at(run_dir)
    return None if t is None else t + ttl_seconds(minutes)


def _delete_media(run_dir: Path) -> list[str]:
    gone = []
    for name in MEDIA_FILES:
        p = run_dir / name
        if p.is_file():
            p.unlink()
            gone.append(name)
    for name in MEDIA_DIRS:
        p = run_dir / name
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
            gone.append(name + "/")
    return gone


def sweep(minutes: float | None = None, dry_run: bool = False, now: float | None = None) -> list[dict]:
    """Delete media of UI runs older than the limit. Returns what was (or would be) deleted."""
    now = time.time() if now is None else now
    limit = ttl_seconds(minutes)
    done = []
    for d in ui_runs():
        t = made_at(d)
        if t is None:
            # a half-finished render (server stopped mid-job) leaves only video_noaudio.mp4 / audio/
            leftovers = [d / n for n in ("video_noaudio.mp4", "audio") if (d / n).exists()]
            if not leftovers:
                continue
            t = min(p.stat().st_mtime for p in leftovers)
        age = now - t
        if age < limit:
            continue
        rec = {"run": d.name, "age_min": round(age / 60, 1)}
        if dry_run:
            rec["would_delete"] = [n for n in (*MEDIA_FILES, *MEDIA_DIRS) if (d / n).exists()]
        else:
            rec["deleted"] = _delete_media(d)
            if rec["deleted"]:
                with (d / "events.jsonl").open("a") as f:
                    f.write(json.dumps({"t": None, "kind": "video_deleted", "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                        "files": rec["deleted"], "limit_min": limit / 60}) + "\n")
        done.append(rec)
    return done


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m web.cleanup", description=__doc__.split("\n\n")[0])
    ap.add_argument("--minutes", type=float, default=None, help=f"age limit (default {TTL_MIN:g})")
    ap.add_argument("--watch", action="store_true", help="keep sweeping every 20 s")
    ap.add_argument("--dry-run", action="store_true", help="only list what would be deleted")
    a = ap.parse_args(argv)
    while True:
        for rec in sweep(a.minutes, a.dry_run):
            what = rec.get("would_delete") if a.dry_run else rec.get("deleted")
            verb = "would delete" if a.dry_run else "deleted"
            print(f"[cleanup] {rec['run']}: {verb} {', '.join(what) or 'nothing'} (age {rec['age_min']} min)")
        if not a.watch:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
