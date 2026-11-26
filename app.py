"""Demo UI: paste a URL (or upload a PDF), watch the agent work, review, approve.

  streamlit run app.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

from grounded.cli import make_media
from grounded.config import ROOT, load_config
from grounded.extract import load_document
from grounded.graph import Pipeline, summarize
from grounded.log import RunLog
from grounded.package import approve, final_posts, preview_html

st.set_page_config(page_title="Grounded Shorts", page_icon="🎬", layout="wide")
COL = {"supported": "#16a34a", "insufficient": "#d97706", "contradicted": "#dc2626", "dropped": "#6b7280"}
NODE_TEXT = {"prepare": "Extracted and indexed the source", "plan": "Planner wrote retrieval questions",
             "retrieve": "Retrieved the evidence pack", "draft": "Writer drafted the factual plan (claims)",
             "verify": "Verifier checked every claim (code + LLM)", "revise": "Controller repaired failing claims",
             "settle": "Kept supported claims, flagged the rest", "write": "Writer produced script and posts",
             "surface": "Checked every on-screen number against claims", "fix": "Writer fixed surface issues",
             "sanitize": "Removed what was still unsupported"}


def pill(label: str) -> str:
    return f"<span style='background:{COL.get(label, '#64748b')};color:#fff;border-radius:99px;padding:2px 9px;font-size:12px'>{label}</span>"


def show_claims(summary: dict):
    units = summary.get("units", {})
    labels = summary.get("verdict_labels", {})
    for c in summary.get("accepted", []):
        lab = labels.get(c["id"], "unverified")
        loc = "; ".join(units[e]["loc"] for e in c.get("evidence", []) if e in units)
        st.markdown(f"**{c['id']}** {pill(lab)} {c['text']}<br><span style='color:#64748b;font-size:13px'>"
                    f"“{c.get('quote', '')}” — {', '.join(c.get('evidence', []))} · {loc}</span>",
                    unsafe_allow_html=True)
    for f in summary.get("flagged", []):
        st.markdown(f"~~{f['claim']['id']} {f['claim']['text']}~~ {pill('dropped')} "
                    f"<span style='color:#b91c1c;font-size:13px'>{f['reason']}</span>", unsafe_allow_html=True)


def show_result(run_dir: Path, where: str):
    summary = json.loads((run_dir / "result.json").read_text())
    left, right = st.columns([1, 1.4])
    with left:
        if (run_dir / "video.mp4").exists():
            st.video(str(run_dir / "video.mp4"))
        else:
            st.info("No video for this run.")
    with right:
        tot = summary.get("llm", {}).get("total", {})
        st.caption(f"Variant {summary['variant']} · {len(summary.get('accepted', []))} claims kept · "
                   f"{len(summary.get('flagged', []))} flagged · {summary.get('revision_rounds', 0)} revision rounds · "
                   f"{tot.get('calls', 0)} LLM calls · {summary.get('seconds')} s")
        st.subheader("Factual plan → source spans")
        show_claims(summary)
        acts = [a for r in summary.get("rounds_log", []) for a in r.get("actions", [])]
        if acts:
            with st.expander(f"Revision history ({len(acts)} actions)"):
                for a in acts:
                    st.markdown(f"**{a['claim']}** · `{a['action']}` · added {a.get('added') or '-'}  \n"
                                f"~~{a['before']}~~  \n{'*dropped*' if a['drop'] else a['after']}")
        surf = summary.get("surface") or {}
        st.markdown("**Surface check:** " + ("every number traced to a verified claim ✅" if surf.get("ok")
                                             else "⚠️ " + "; ".join(surf.get("hard_issues", []))))
    st.subheader("Platform posts")
    posts = final_posts(summary) if summary.get("posts") else {}
    cols = st.columns(3)
    for col, (k, label) in zip(cols, [("youtube_description", "YouTube"), ("instagram_caption", "Instagram"),
                                      ("linkedin_post", "LinkedIn")]):
        with col:
            st.markdown(f"**{label}**")
            if k == "youtube_description":
                st.markdown(f"*{posts.get('youtube_title', '')}*")
            st.text(posts.get(k, ""))
    with st.expander("Script"):
        for i, s in enumerate((summary.get("script") or {}).get("scenes", []), 1):
            st.markdown(f"{i}. `{s['kind']}` **{s['headline']}** — {s['narration']}  ({', '.join(s.get('claim_ids', []))})")
    st.divider()
    name = st.text_input("Approver name", key=f"appr_{where}_{run_dir.name}")
    accept_flagged = st.checkbox("Approve even though some claims were flagged", key=f"af_{where}_{run_dir.name}")
    if st.button("Approve and export package", type="primary", key=f"ap_{where}_{run_dir.name}", disabled=not name):
        try:
            z = approve(run_dir, name, accept_flagged)
            st.success(f"Approved. Export package: {z}")
            st.download_button("Download export.zip", z.read_bytes(), file_name="export.zip", key=f"dl_{where}_{run_dir.name}")
        except SystemExit as e:
            st.error(str(e))


st.title("Grounded Shorts")
st.caption("Article → evidence → verified claims → short video + posts. Every on-screen fact links to a source span.")
tab_new, tab_past = st.tabs(["New run", "Past runs"])

with tab_new:
    c1, c2, c3 = st.columns([3, 1, 1])
    url = c1.text_input("Article URL or arXiv link", placeholder="https://arxiv.org/abs/2106.09685")
    variant = c2.selectbox("Variant", ["C", "B", "A"],
                           format_func=lambda v: {"A": "A full article", "B": "B RAG", "C": "C RAG + verify"}[v])
    video = c3.checkbox("Render video", value=True)
    up = st.file_uploader("…or upload a PDF", type=["pdf"])
    mock = st.toggle("Dry run without GPU (rule-based mock LLM)", value=False)
    if st.button("Generate", type="primary", disabled=not (url or up)):
        over = {"llm": {"provider": "mock"}, "embed": {"provider": "hash"}, "tts": {"engine": "silent"}} if mock else None
        cfg = load_config(overrides=over)
        src = url
        if up:
            tmp = Path(tempfile.mkdtemp()) / up.name
            tmp.write_bytes(up.getvalue())
            src = str(tmp)
        with st.status("Working…", expanded=True) as status:
            st.write("Extracting the source…")
            doc = load_document(src)
            log = RunLog.new(doc["doc_id"], variant)
            log.save("doc.json", doc)
            st.write(f"**{doc['title']}** · {len(doc['paragraphs'])} paragraphs · ~{doc['n_tokens']} tokens")

            def on_step(node, state):
                msg = NODE_TEXT.get(node, node)
                if node == "plan":
                    msg += ": " + " | ".join(state["plan"]["questions"])
                elif node == "retrieve":
                    msg += f": {', '.join(state['seen'])}"
                elif node == "verify":
                    msg += " → " + ", ".join(f"{k}: {v['label']}" for k, v in state["verdicts"].items())
                elif node == "revise":
                    acts = state["rounds_log"][-1].get("actions", [])
                    msg += f" (round {state['round']}): " + ", ".join(f"{a['claim']}→{a['action']}" for a in acts)
                elif node == "surface":
                    msg += " ✅" if state["surface"]["ok"] else f" ⚠️ {state['surface']['hard_issues'][:1]}"
                st.write(msg)

            pipe = Pipeline(cfg, log)
            state = pipe.run(doc, variant, on_step)
            summary = summarize(state, pipe.llm)
            if state.get("error"):
                st.error(state["error"])
            elif video:
                st.write("Narrating and rendering the video…")
                summary["media"] = make_media(log.dir, summary, cfg, log)
            log.save("result.json", summary)
            preview_html(summary, log.dir)
            status.update(label="Done", state="complete", expanded=False)
        st.session_state["last_run"] = str(log.dir)
    if st.session_state.get("last_run"):
        show_result(Path(st.session_state["last_run"]), "new")

with tab_past:
    runs = sorted([p for p in (ROOT / "runs").glob("*") if (p / "result.json").exists()], reverse=True) \
        if (ROOT / "runs").exists() else []
    if not runs:
        st.info("No runs yet.")
    else:
        pick = st.selectbox("Run", runs, format_func=lambda p: p.name)
        show_result(pick, "past")
