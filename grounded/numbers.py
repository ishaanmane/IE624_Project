"""Number extraction and matching used by the code-level checks.

A number mention keeps its value, kind (percent / multiplier / plain), magnitude
(thousand, million, billion) and precision, so '49%', '49 percent' and '0.49' can be
matched, and '49.3%' in a source supports '49%' in a claim (rounding to the claim's
precision). Numbers glued to names (GPT-4, Qwen3, Llama-2) are ignored.

Derived numbers are checked too: a claim number that is not in the evidence may be a
difference, ratio or relative change of two evidence numbers. The classic error from
the proposal is caught here: 80% -> 84% is 4 percentage points, so a claim of
"4% better" is flagged as a percentage-point / percent confusion.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

MAG = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "mn": 1e6, "b": 1e9, "bn": 1e9,
       "billion": 1e9, "t": 1e12, "trillion": 1e12}
NUM = re.compile(
    r"(?<![A-Za-z])(?<![A-Za-z]-)(?<![\d.,])"
    r"(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?"
    r"(?:\s?(?P<pct>%|percent\b|per\s?cent\b|percentage\s+points?\b|pp\b)"
    r"|\s?(?P<mult>x\b|×|times\b|-fold\b|fold\b)"
    r"|\s?(?P<mag>thousand\b|million\b|billion\b|trillion\b|[kKmMbBtT](?![A-Za-z])|bn\b|mn\b))?"
)
APPROX = re.compile(r"(about|around|nearly|roughly|almost|approximately|over|more than|less than|under|"
                    r"up to|~|close to|at least)\s*$", re.I)


@dataclass
class Num:
    value: float
    kind: str  # percent | mult | plain
    raw: str
    decimals: int
    approx: bool = False
    points: bool = False  # "percentage points" / "pp"

    def __repr__(self):
        return f"Num({self.raw!r})"


def find_numbers(text: str) -> list[Num]:
    out = []
    for m in NUM.finditer(text or ""):
        raw = m.group(0).strip()
        ival = m.group("int").replace(",", "")
        dec = m.group("dec") or ""
        val = float(ival + dec)
        kind = "plain"
        pts = False
        if m.group("pct"):
            kind = "percent"
            pts = "point" in m.group("pct").lower() or m.group("pct").lower() == "pp"
        elif m.group("mult"):
            kind = "mult"
        elif m.group("mag"):
            val *= MAG[m.group("mag").lower()]
        # skip footnote-ish single digits stuck to brackets: "[3]"
        s, e = m.start(), m.end()
        if re.search(r"[A-Za-z][\w.]*-$", text[max(0, s - 30):s]):  # Qwen3-4B, GPT-4o-mini
            continue
        if s > 0 and text[s - 1] == "[" and e < len(text) and text[e:e + 1] == "]":
            continue
        approx = bool(APPROX.search(text[max(0, s - 20):s]))
        out.append(Num(val, kind, raw, max(len(dec) - 1, 0), approx, pts))
    return out


def _round_eq(src: float, claim: Num) -> bool:
    if claim.approx:
        return abs(src - claim.value) <= max(0.06 * abs(src), 0.5 * 10 ** (-claim.decimals))
    return round(src, claim.decimals) == round(claim.value, claim.decimals) or abs(src - claim.value) < 1e-9


def same_number(src: Num, claim: Num) -> bool:
    if claim.kind == "percent":
        if src.kind == "percent" and _round_eq(src.value, claim):
            return True
        if src.kind == "plain" and src.value <= 1.0 and _round_eq(src.value * 100, claim):
            return True
        return False
    if claim.kind == "mult":
        return src.kind in ("mult", "plain") and _round_eq(src.value, claim)
    # plain claim number: allow percent source with the same value (e.g. "84" vs "84%")
    return _round_eq(src.value, claim)


def in_numbers(claim: Num, pool: list[Num]) -> bool:
    return any(same_number(s, claim) for s in pool)


def derive(claim: Num, pool: list[Num], claim_text: str = "") -> str | None:
    """Return how a claim number can be derived from two pool numbers, or None.

    'difference_pp_ok', 'difference_pp_confusion', 'difference', 'ratio', 'relative_change'.
    """
    vals = [p for p in pool if p.value != 0][:60]
    tol = Num(claim.value, claim.kind, claim.raw, claim.decimals, True)
    found = None
    for a, b in itertools.permutations(vals, 2):
        if a.kind == b.kind == "percent" and claim.kind == "percent":
            if _round_eq(abs(a.value - b.value), claim if not claim.approx else tol):
                pts = claim.points or re.search(r"percentage[- ]points?|\bpoints?\b|\bpp\b", claim_text, re.I)
                if pts:
                    return "difference_pp_ok"
                found = found or "difference_pp_confusion"
            if _round_eq((a.value - b.value) / b.value * 100, claim) or \
                    _round_eq(abs(a.value - b.value) / b.value * 100, claim):
                return "relative_change"
        elif claim.kind == "percent" and a.kind == b.kind:
            if _round_eq(abs(a.value - b.value) / b.value * 100, claim):
                return "relative_change"
        elif claim.kind in ("mult", "plain"):
            if b.value and _round_eq(a.value / b.value, claim) and claim.kind == "mult":
                return "ratio"
            if claim.kind == "plain" and a.kind == b.kind and _round_eq(abs(a.value - b.value), claim):
                found = found or "difference"
    return found


# --------------------------------------------------------------------------- speech
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
       "sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def int_words(n: int) -> str:
    if n < 0:
        return "minus " + int_words(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else "-" + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " and " + int_words(rest))
    for div, name in ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= div:
            rest = n % div
            tail = "" if rest == 0 else (" and " if rest < 100 else " ") + int_words(rest)
            return int_words(n // div) + " " + name + tail
    return str(n)


def num_words(s: str) -> str:
    s = s.replace(",", "")
    if "." in s:
        a, b = s.split(".", 1)
        return int_words(int(a or 0)) + " point " + " ".join(ONES[int(d)] for d in b)
    return int_words(int(s))


def speakable(text: str) -> str:
    """Spell out numbers so TTS reads them correctly (49.3% -> forty-nine point three percent)."""
    def year(m):
        y = int(m.group(0))
        if 2000 <= y <= 2009:
            return int_words(y)
        return int_words(y // 100) + " " + (int_words(y % 100) if y % 100 >= 10 else "oh " + int_words(y % 100))

    t = re.sub(r"\b(19[5-9]\d|20[0-4]\d)\b(?![.,]\d|\s?%)", year, text)

    def repl(m):
        n, unit = m.group(1), (m.group(2) or "").strip()
        w = num_words(n)
        u = unit.lower()
        if u in ("%", "percent"):
            return w + " percent"
        if u in ("x", "×"):
            return w + " times"
        if u in ("k",):
            return w + " thousand"
        if u in ("b", "bn"):
            return w + " billion"
        if u in ("m", "mn"):
            return w + " million"
        return w + (" " + unit if unit else "")

    t = re.sub(r"(?<![A-Za-z])(\d+(?:,\d{3})*(?:\.\d+)?)(\s?%|x\b|×|[kKbBmM]\b|bn\b|mn\b)?", repl, t)
    t = t.replace("&", " and ").replace(" vs. ", " versus ").replace(" vs ", " versus ")
    return re.sub(r"\s+", " ", t).strip()
