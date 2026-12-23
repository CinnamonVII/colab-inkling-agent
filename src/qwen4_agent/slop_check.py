"""English cliche ("slop") checker for drafts.

Inspired by Slop Sans (https://slopsans.context.dev/, context-dot-dev):
that project is an OpenType font whose contextual-alternate rules underline
stock phrases in the browser. Its phrase list / font files are NOT copied
here (no clear overall project license was declared upstream; Inter outlines
are SIL OFL with attribution). This module is an independent, curated
implementation: a small hand-picked phrase/pattern list plus span reporting,
so the agent can self-check drafts offline. Report only, never rewrites,
and a hit is not proof of AI authorship.
"""

from __future__ import annotations

import re
from typing import Any

# Hand-curated stock phrases (lowercase). Deliberately small and generic:
# common English filler, not the upstream ~8,900-phrase list.
CLICHE_PHRASES: tuple[str, ...] = (
    "i hope this email finds you well",
    "i hope this message finds you well",
    "hope you're doing well",
    "hope you are doing well",
    "let that sink in",
    "game changer",
    "game-changer",
    "at the end of the day",
    "in today's fast-paced world",
    "in the ever-evolving landscape",
    "ever-evolving landscape",
    "delve into",
    "dive deep into",
    "deep dive",
    "it's important to note",
    "it is important to note",
    "it's worth noting",
    "needless to say",
    "when it comes to",
    "in conclusion",
    "to sum up",
    "furthermore",
    "moreover",
    "in addition to this",
    "on the other hand",
    "in the realm of",
    "a testament to",
    "plays a crucial role",
    "plays a vital role",
    "crucial role",
    "vital role",
    "pivotal role",
    "key takeaway",
    "key takeaways",
    "best practices",
    "cutting-edge",
    "state-of-the-art",
    "world-class",
    "next-level",
    "take it to the next level",
    "unlock the power of",
    "unlock your potential",
    "harness the power of",
    "leverage",
    "utilize",
    "robust solution",
    "seamless experience",
    "seamlessly",
    "effortlessly",
    "revolutionize",
    "transformative",
    "groundbreaking",
    "paradigm shift",
    "think outside the box",
    "low-hanging fruit",
    "move the needle",
    "circle back",
    "touch base",
    "reach out",
    "per my last email",
    "as previously mentioned",
    "as mentioned earlier",
    "please don't hesitate to",
    "do not hesitate to contact",
    "looking forward to hearing from you",
    "thank you for your time and consideration",
    "in a nutshell",
    "the bottom line is",
    "it goes without saying",
    "first and foremost",
    "last but not least",
    "each and every",
    "various different",
    "in order to",
    "due to the fact that",
    "in the event that",
    "a wide range of",
    "a variety of",
    "numerous",
    "myriad",
    "plethora",
    "tapestry",
    "landscape",
    "ecosystem",
    "journey",
    "embark on",
    "navigate the complexities",
    "foster",
    "cultivate",
    "elevate",
    "enhance",
    "streamline",
    "optimize",
    "empower",
    "synergy",
    "holistic approach",
    "comprehensive guide",
    "ultimate guide",
    "everything you need to know",
    "whether you're a beginner or",
    "in this article, we will",
    "in this blog post",
    "let's explore",
    "let's dive in",
    "without further ado",
    "buckle up",
    "spoiler alert",
    "plot twist",
    "hot take",
    "unpopular opinion",
    "the secret sauce",
    "hidden gem",
    "must-have",
    "must-see",
    "look no further",
    "search no further",
    "your one-stop shop",
    "we've got you covered",
    "rest assured",
    "peace of mind",
    "take a step back",
    "food for thought",
    "at its core",
    "the fact of the matter is",
    "truth be told",
    "to be honest",
    "honestly",
    "literally",
    "actually",
    "basically",
    "essentially",
    "ultimately",
    "significantly",
    "incredibly",
    "absolutely",
    "definitely",
    "certainly",
    "of course",
    "needless",
    "furthermore,",
)

# Structural patterns: (name, regex). Case-insensitive, apostrophe variants.
_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        "not just X, it's Y",
        r"\b(?:it['’]s|this is|that['’]s)\s+not\s+(?:just|only|merely)\b[^.!?\n]{1,80}?,\s*(?:it['’]s|this is|that['’]s)\b",
    ),
    (
        "not X, but Y",
        r"\bnot\s+(?:just\s+)?[a-z][^.!?\n,]{1,50}?,\s*but\s+(?:also\s+)?[a-z]",
    ),
    (
        "whether X or Y",
        r"\bwhether\s+you['’]re\b[^.!?\n]{1,60}?\bor\b",
    ),
    (
        "in a world where",
        r"\bin a world where\b",
    ),
    (
        "imagine a world",
        r"\bimagine (?:a world|if|being able)\b",
    ),
    (
        "the power of",
        r"\bthe power of\b",
    ),
    (
        "when it comes to X, Y is key",
        r"\bwhen it comes to\b[^.!?\n]{1,60}?\bis key\b",
    ),
)


def _phrase_regex(phrase: str) -> re.Pattern[str]:
    # Word-boundary-ish match; allow straight/curly apostrophes interchangeably.
    escaped = re.escape(phrase).replace("'", "['’]")
    return re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)


_PHRASE_RES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (p, _phrase_regex(p)) for p in sorted(set(CLICHE_PHRASES), key=len, reverse=True)
)
_PATTERN_RES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(rx, re.IGNORECASE)) for name, rx in _PATTERNS
)


def find_cliches(text: str) -> list[dict[str, Any]]:
    """Return non-overlapping cliche hits sorted by start: phrase/start/end/kind."""
    if not text:
        return []
    hits: list[dict[str, Any]] = []
    for phrase, rx in _PHRASE_RES:
        for m in rx.finditer(text):
            hits.append(
                {"phrase": text[m.start() : m.end()], "matched": phrase,
                 "start": m.start(), "end": m.end(), "kind": "phrase"}
            )
    for name, rx in _PATTERN_RES:
        for m in rx.finditer(text):
            hits.append(
                {"phrase": text[m.start() : m.end()], "matched": name,
                 "start": m.start(), "end": m.end(), "kind": "pattern"}
            )
    # Longest-first at same start, then drop overlaps (keep earliest/longest).
    hits.sort(key=lambda h: (h["start"], -(h["end"] - h["start"])))
    kept: list[dict[str, Any]] = []
    last_end = -1
    for hit in hits:
        if hit["start"] >= last_end:
            kept.append(hit)
            last_end = hit["end"]
    return kept


def slop_report(text: str) -> dict[str, Any]:
    """Summary dict: word count, hits, density per 100 words, verdict."""
    words = len(re.findall(r"\b[\w'’-]+\b", text or ""))
    hits = find_cliches(text or "")
    density = round(100.0 * len(hits) / words, 2) if words else 0.0
    if not hits:
        verdict = "clean"
    elif density < 1.0:
        verdict = "light"
    elif density < 3.0:
        verdict = "noticeable"
    else:
        verdict = "heavy"
    return {
        "words": words,
        "hit_count": len(hits),
        "density_per_100_words": density,
        "verdict": verdict,
        "hits": hits,
        "note": "Cliche density only; not proof of AI authorship. Report only, no rewrite.",
    }


ECOGPT_HUMANIZER_SLOP_INSTRUCTION = (
    "You are running as the EcoGPT humanizer model. After you answer, ALWAYS "
    "run the `check_slop` tool on your final answer text to get its English "
    "cliches, and include that check_slop report after the answer. Never skip "
    "this post-answer check_slop step when the EcoGPT humanizer model is "
    "detected. (The harness also runs check_slop automatically after your "
    "answer as a backstop, so the report appears even if you forget.)"
)


def is_ecogpt_humanizer_model(*model_names: Any) -> bool:
    """True if any model name/ref looks like the EcoGPT humanizer.

    Matches case-insensitively, ignoring punctuation/spacing, when a name
    contains ``ecogpt`` (e.g. ``ecogpt/humanizer-mini-27b-GGUF:IQ4_XS``,
    ``Eco GPT``) or ``humanizer``. Pass both the served model id and the
    configured ``model_ref``: the served id can be a generic alias while
    the ref still names the humanizer.
    """
    for name in model_names:
        if not name:
            continue
        normalized = re.sub(r"[^a-z0-9]+", "", str(name).lower())
        if "ecogpt" in normalized or "humanizer" in normalized:
            return True
    return False


def post_answer_slop_check(text: str, *model_names: Any) -> str | None:
    """Formatted check_slop block to append after an answer, or None.

    Returns None unless an EcoGPT humanizer model is detected in
    ``model_names`` and ``text`` is non-empty.
    """
    if not text or not text.strip():
        return None
    if not is_ecogpt_humanizer_model(*model_names):
        return None
    return (
        "[check_slop — EcoGPT humanizer post-answer cliche check]\n"
        + tool_check_slop(text)
    )


def tool_check_slop(text: str) -> str:
    """Agent tool: report English cliches in a draft (spans + density)."""
    if not isinstance(text, str) or not text.strip():
        return "ERROR: 'text' must be a non-empty string."
    report = slop_report(text)
    lines = [
        f"Slop check: {report['hit_count']} hit(s) in {report['words']} words "
        f"({report['density_per_100_words']} per 100 words, {report['verdict']})."
    ]
    for hit in report["hits"][:40]:
        lines.append(
            f"- [{hit['start']}:{hit['end']}] {hit['kind']}: {hit['phrase']!r}"
            + (f" ({hit['matched']})" if hit["matched"].lower() != hit["phrase"].lower() else "")
        )
    if report["hit_count"] > 40:
        lines.append(f"... [{report['hit_count'] - 40} more hits omitted]")
    lines.append(report["note"])
    return "\n".join(lines)


__all__ = [
    "CLICHE_PHRASES",
    "ECOGPT_HUMANIZER_SLOP_INSTRUCTION",
    "find_cliches",
    "is_ecogpt_humanizer_model",
    "post_answer_slop_check",
    "slop_report",
    "tool_check_slop",
]
