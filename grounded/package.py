"""Human review preview (HTML) and the export package created after approval.

Publication is never automatic: `approve` must be run by a person, and claims that were
flagged by verification block approval unless explicitly accepted.
"""
from __future__ import annotations

import html
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

LABEL_COLOR = {"supported": "#16a34a", "insufficient": "#d97706", "contradicted": "#dc2626",
               "dropped": "#6b7280", None: "#64748b"}


def final_posts(summary: dict) -> dict:
    """Platform texts with the source link and hashtags added by code (never by the LLM)."""
    p = summary.get("posts") or {}
    url = summary.get("source", "")
    tags = " ".join(p.get("hashtags", []))
    title = p.get("youtube_title", "")
    if "#shorts" not in title.lower():
        title = (title[:80] + " #Shorts").strip()
    return {
        "youtube_title": title,
        "youtube_description": f"{p.get('youtube_description', '')}\n\nSource: {url}\n\n{tags}".strip(),
        "instagram_caption": f"{p.get('instagram_caption', '')}\n\nSource: {url}\n{tags}".strip(),
        "linkedin_post": f"{p.get('linkedin_post', '')}\n\nSource: {url}".strip(),
    }


def _e(s) -> str:
    return html.escape(str(s or ""))


def preview_html(summary: dict, run_dir: Path) -> Path:
    units = summary.get("units", {})
    verdict_of = summary.get("verdict_labels", {})
    claims = summary.get("accepted", [])
    rows = []
    for c in claims:
        lab = verdict_of.get(c["id"], "unverified" if summary["variant"] != "C" else None)
        locs = ", ".join(units[e]["loc"] for e in c.get("evidence", []) if e in units)
        col = LABEL_COLOR.get(lab, "#64748b")
        rows.append(f"""<tr><td><b>{_e(c['id'])}</b><br><span class=k>{_e(c.get('kind'))}</span></td>
<td>{_e(c['text'])}{' <span class=tag>revised</span>' if c.get('revised') else ''}</td>
<td><span class=pill style="background:{col}">{_e(lab)}</span></td>
<td class=q>“{_e(c.get('quote'))}”<div class=loc>{_e(', '.join(c.get('evidence', [])))} · {_e(locs)}</div></td></tr>""")
    flagged = "".join(
        f"<li><b>{_e(f['claim']['id'])}</b> {_e(f['claim']['text'])}<br><span class=loc>{_e(f['reason'])} · "
        f"{_e((f.get('verdict') or {}).get('problem', ''))}</span></li>" for f in summary.get("flagged", []))
    rev = []
    for r in summary.get("rounds_log", []):
        for a in r.get("actions", []):
            rev.append(f"<li>Round {r['round']} · <b>{_e(a['claim'])}</b> · action <code>{_e(a['action'])}</code>"
                       f"{' · added ' + _e(', '.join(a['added'])) if a.get('added') else ''}<br>"
                       f"<s>{_e(a['before'])}</s><br>{'<i>dropped</i>' if a['drop'] else _e(a['after'])}</li>")
    scenes = []
    for i, s in enumerate((summary.get("script") or {}).get("scenes", []), 1):
        extra = ""
        if s.get("stat_value"):
            extra = f"<div class=stat>{_e(s['stat_value'])} <small>{_e(s.get('stat_label'))}</small></div>"
        if s.get("bullets"):
            extra = "<ul>" + "".join(f"<li>{_e(b)}</li>" for b in s["bullets"]) + "</ul>"
        scenes.append(f"<tr><td>{i}<br><span class=k>{_e(s['kind'])}</span></td><td><b>{_e(s['headline'])}</b>"
                      f"{extra}</td><td>{_e(s['narration'])}</td><td>{_e(', '.join(s.get('claim_ids', [])))}</td></tr>")
    posts = final_posts(summary)
    post_cards = "".join(f"<div class=card><h4>{_e(k.replace('_', ' '))}</h4><pre>{_e(v)}</pre></div>"
                         for k, v in posts.items())
    surf = summary.get("surface") or {}
    tot = summary.get("llm", {}).get("total", {})
    video = "<video src='video.mp4' controls playsinline></video>" if (run_dir / "video.mp4").exists() else \
        "<div class=novid>No video rendered for this run.</div>"
    status_ok = not summary.get("flagged") and surf.get("ok", False) and not summary.get("error")
    page = f"""<!DOCTYPE html><html><head><meta charset=utf-8><title>Review · {_e(summary.get('title'))}</title>
<style>
body{{font-family:Inter,system-ui,sans-serif;background:#0b1020;color:#e2e8f0;margin:0;padding:28px}}
h1{{font-size:22px;margin:0 0 6px}} h2{{font-size:17px;margin:28px 0 10px;color:#7dd3fc}}
a{{color:#38bdf8}} .meta{{color:#94a3b8;font-size:14px}} .wrap{{display:grid;grid-template-columns:360px 1fr;gap:28px}}
video{{width:360px;border-radius:14px;background:#000}} table{{border-collapse:collapse;width:100%;font-size:14px}}
td{{border-top:1px solid #1e293b;padding:9px;vertical-align:top}} .pill{{color:#fff;border-radius:99px;padding:2px 9px;font-size:12px}}
.q{{color:#cbd5e1;font-style:italic}} .loc{{color:#64748b;font-style:normal;font-size:12px;margin-top:4px}}
.k{{color:#64748b;font-size:12px}} .tag{{background:#334155;border-radius:6px;padding:1px 6px;font-size:11px}}
.card{{background:#111a33;border-radius:12px;padding:12px 16px;margin-bottom:12px}} pre{{white-space:pre-wrap;font-family:inherit;margin:0}}
.status{{display:inline-block;padding:6px 12px;border-radius:8px;font-weight:600;margin-top:10px}}
.stat{{color:#fbbf24;font-size:22px;font-weight:800}} .novid{{width:360px;height:640px;border:1px dashed #334155;border-radius:14px;display:flex;align-items:center;justify-content:center;color:#64748b}}
li{{margin-bottom:8px}} code{{background:#1e293b;padding:1px 5px;border-radius:4px}}
</style></head><body>
<h1>{_e(summary.get('title'))}</h1>
<div class=meta>Source: <a href="{_e(summary.get('source'))}">{_e(summary.get('source'))}</a> · variant <b>{_e(summary['variant'])}</b>
 · {len(claims)} claims accepted · {len(summary.get('flagged', []))} flagged · {summary.get('revision_rounds', 0)} revision round(s)
 · {tot.get('calls', 0)} LLM calls · {summary.get('seconds')} s · prompts {_e(summary.get('prompt_version'))}</div>
<div class=status style="background:{'#14532d' if status_ok else '#7c2d12'}">{'Ready for approval' if status_ok else 'Needs human attention'}
{(' · error: ' + _e(summary['error'])) if summary.get('error') else ''}</div>
<div class=wrap><div><h2>Video</h2>{video}</div><div>
<h2>Factual plan (claims → source spans)</h2><table>{''.join(rows)}</table>
{'<h2 style="color:#fca5a5">Flagged claims (removed from content, need review)</h2><ul>' + flagged + '</ul>' if flagged else ''}
{'<h2>Revision history</h2><ul>' + ''.join(rev) + '</ul>' if rev else ''}
<h2>Script</h2><table>{''.join(scenes)}</table>
<h2>Surface checks</h2><div class=meta>{'All numbers traced to accepted claims.' if surf.get('ok') else _e('; '.join(surf.get('hard_issues', [])))}
{(' Style: ' + _e('; '.join(surf.get('style_issues', [])))) if surf.get('style_issues') else ''}</div>
<h2>Platform posts</h2>{post_cards}
</div></div></body></html>"""
    out = run_dir / "preview.html"
    out.write_text(page)
    return out


def approve(run_dir: Path, approver: str, accept_flagged: bool = False) -> Path:
    summary = json.loads((run_dir / "result.json").read_text())
    if summary.get("error"):
        raise SystemExit(f"Run failed ({summary['error']}). Nothing to approve.")
    if summary.get("flagged") and not accept_flagged:
        ids = [f["claim"]["id"] for f in summary["flagged"]]
        raise SystemExit(f"Flagged claims {ids} were removed from the content. Review preview.html, then re-run "
                         "with --accept-flagged to approve anyway.")
    exp = run_dir / "export"
    exp.mkdir(exist_ok=True)
    for name in ("video.mp4", "subtitles.srt", "preview.html"):
        if (run_dir / name).exists():
            shutil.copy(run_dir / name, exp / name)
    posts = final_posts(summary)
    (exp / "youtube.txt").write_text(f"{posts['youtube_title']}\n\n{posts['youtube_description']}\n")
    (exp / "instagram.txt").write_text(posts["instagram_caption"] + "\n")
    (exp / "linkedin.txt").write_text(posts["linkedin_post"] + "\n")
    units = summary.get("units", {})
    sources = {"source": summary.get("source"), "title": summary.get("title"),
               "claims": [{"id": c["id"], "text": c["text"], "quote": c.get("quote"),
                           "evidence": [{"id": e, "location": units.get(e, {}).get("loc"),
                                         "paragraphs": units.get(e, {}).get("pids")} for e in c.get("evidence", [])],
                           "verdict": summary.get("verdict_labels", {}).get(c["id"], "unverified")}
                          for c in summary.get("accepted", [])],
               "flagged": summary.get("flagged", [])}
    (exp / "sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False))
    (exp / "approval.json").write_text(json.dumps({"approved_by": approver, "at": datetime.now().isoformat(),
                                                   "accepted_flagged": accept_flagged}, indent=2))
    z = run_dir / "export.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in exp.iterdir():
            zf.write(f, f.name)
    return z
