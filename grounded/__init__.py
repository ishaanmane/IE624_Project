"""Grounded: agentic generation of evidence-grounded social media content.

Pipeline: article -> extract -> chunk + index -> plan -> retrieve -> draft claims
-> verify (code + LLM) -> bounded revision -> write script/posts -> surface check
-> TTS + render -> preview -> human approval -> export package.
"""

__version__ = "1.0.0"
