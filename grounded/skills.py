"""Writer skills: markdown style guides appended to the writer's system prompt.

A skill lives in skills/<name>/SKILL.md (YAML front matter, then "## Script" and "## Posts" sections).
It is off unless pipeline.writer_skill names it, so the evaluated system (frozen-v1) is unchanged.
The grounding rules come first in the prompt and the skill is told that they win.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

from .config import ROOT

SKILLS_DIR = ROOT / "skills"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@lru_cache(maxsize=16)
def _read(name: str) -> str:
    if not NAME_RE.match(name):
        raise ValueError(f"bad skill name: {name!r}")
    path = SKILLS_DIR / name / "SKILL.md"
    if not path.is_file():
        raise FileNotFoundError(f"skill not found: {path}")
    text = path.read_text(encoding="utf-8")
    return re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S).strip()


def section(name: str, part: str) -> str:
    """The skill's intro (before the first '## ') plus its '## <part>' section."""
    text = _read(name)
    intro = text.split("\n## ", 1)[0].strip()
    m = re.search(rf"^## {re.escape(part)}\s*\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    if not m:
        raise ValueError(f"skill {name!r} has no '## {part}' section")
    return f"{intro}\n\n{m.group(1).strip()}"


def system(base: str, name: str | None, part: str) -> str:
    if not name:
        return base
    return (f"{base}\n\nSTYLE GUIDE (skill '{name}'). Follow it for style and structure. "
            f"If it ever conflicts with the rules above, the rules above win.\n\n{section(name, part)}")


def fingerprint(name: str | None) -> str | None:
    return None if not name else hashlib.sha256(_read(name).encode()).hexdigest()[:12]
