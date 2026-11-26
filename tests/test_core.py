"""Core tests. Run: python tests/test_core.py   (or pytest -q)"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from grounded.checks import check_claim, check_surface, find_span  # noqa: E402
from grounded.chunk import chunk_document  # noqa: E402
from grounded.config import load_config  # noqa: E402
from grounded.extract import load_document  # noqa: E402
from grounded.graph import Pipeline, summarize  # noqa: E402
from grounded.numbers import derive, find_numbers, in_numbers, speakable  # noqa: E402

FIX = ROOT / "tests" / "fixtures"


def setup_module(_=None):
    if not (FIX / "paper.pdf").exists():
        import make_fixtures
        FIX.mkdir(exist_ok=True)
        make_fixtures.make_html()
        make_fixtures.make_pdf()


def test_numbers():
    ns = find_numbers("GPT-4 and Qwen3-4B, 175B params, accuracy 80% to 84%, 3x faster, 1,234 users")
    assert [n.raw for n in ns] == ["175B", "80%", "84%", "3x", "1,234"], ns
    src = find_numbers("accuracy rose from 80% to 84%; failure rate fell from 5.7% to 2.9%")
    assert in_numbers(find_numbers("reached 84%")[0], src)
    assert not in_numbers(find_numbers("reached 85%")[0], src)
    assert derive(find_numbers("improved by 4%")[0], src, "improved by 4%") == "difference_pp_confusion"
    assert derive(find_numbers("4 percentage points")[0], src, "4 percentage points") == "difference_pp_ok"
    assert derive(find_numbers("49% fewer failures")[0], src) == "relative_change"
    assert in_numbers(find_numbers("about 50% fewer")[0], find_numbers("49.3%"))
    assert "forty-nine point three percent" in speakable("49.3%")


def test_extraction_and_chunks():
    for f in ("article.html", "paper.pdf"):
        d = load_document(str(FIX / f))
        secs = {p["section"] for p in d["paragraphs"]}
        assert {"Introduction", "Method", "Results", "Limitations"} <= secs, secs
        assert not any("Lewis et al" in p["text"] for p in d["paragraphs"]), "references not stripped"
        ch = chunk_document(d, 120)
        assert all(len({c["section"]}) == 1 for c in ch)
        assert sorted({p for c in ch for p in c["pids"]}, key=lambda x: int(x[1:])) == [p["pid"] for p in d["paragraphs"]]
    d = load_document(str(FIX / "paper.pdf"))
    assert d["references_stripped"] and all(p["page"] == 1 for p in d["paragraphs"])


def test_claim_checks():
    ev = {"E1": "On TechQA, accuracy rose from 80% to 84%. The index takes 2.4 seconds.",
          "E2": "Limitations: only English documents were tested."}
    nums = find_numbers(" ".join(ev.values()))
    ok = check_claim({"text": "Accuracy rose from 80% to 84% on TechQA.", "evidence": ["E1"],
                      "quote": "accuracy rose from 80% to 84%"}, ev, nums)
    assert ok["ok"], ok
    pp = check_claim({"text": "Accuracy improved by 4%.", "evidence": ["E1"], "quote": "accuracy rose from 80% to 84%"}, ev, nums)
    assert not pp["ok"] and pp["action"] == "narrow"
    wrong = check_claim({"text": "Indexing takes 2.4 seconds.", "evidence": ["E2"], "quote": "only English documents were tested"}, ev, nums)
    assert not wrong["ok"] and wrong["action"] == "recite"
    made_up = check_claim({"text": "Accuracy reached 91%.", "evidence": ["E1"], "quote": "accuracy rose from 80% to 84%"}, ev, nums)
    assert not made_up["ok"] and made_up["action"] == "narrow"
    assert find_span("accuracy  rose from 80% to 84%", ev["E1"]) is not None
    assert find_span("accuracy fell to 12% overall in the test", ev["E1"]) is None


def test_surface_check():
    claims = [{"id": "C1", "text": "Accuracy rose from 80% to 84%."}]
    script = {"title": "t", "scenes": [
        {"kind": "hook", "narration": "Can a header fix retrieval?", "headline": "Better retrieval", "claim_ids": []},
        {"kind": "stat", "narration": "Accuracy hit 84%, and 91% on hard questions.", "headline": "Result",
         "stat_value": "84%", "stat_label": "accuracy", "claim_ids": ["C1"]},
        {"kind": "outro", "narration": "Source in the description.", "headline": "Read it", "claim_ids": []}]}
    r = check_surface(script, None, claims, (5, 200))
    assert not r["ok"] and r["untraced_numbers"] == 1, r


def test_graph_mock():
    cfg = load_config(overrides={"llm": {"provider": "mock"}, "embed": {"provider": "hash"},
                                 "retrieval": {"chunk_tokens": 120}})
    doc = load_document(str(FIX / "paper.pdf"))
    out = {}
    for v in "ABC":
        p = Pipeline(cfg)
        out[v] = summarize(p.run(doc, v), p.llm)
        assert not out[v]["error"], out[v]["error"]
    bad = lambda s: any("307" in c["text"] for c in s["accepted"])  # injected wrong number
    assert bad(out["A"]) and bad(out["B"]) and not bad(out["C"])
    assert out["C"]["revision_rounds"] >= 1 and out["C"]["llm"]["total"]["calls"] > out["B"]["llm"]["total"]["calls"]
    assert all(l in ("supported",) for l in out["C"]["verdict_labels"].values() if l != "dropped")


if __name__ == "__main__":
    setup_module()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all tests passed")
