"""Admission-promise detection shared by the agent guardrail and the Streamlit UI.

A clause promises admission when it pairs a promise term with an admission term
and that promise term is not negated. Negation is scoped: it must come shortly
before the promise term (or, for adverbs such as "definitely", shortly after
it) and may not cross a coordinating boundary such as a comma or "and". So
"This guidance does not guarantee admission" is allowed, while "No interview
is required and admission is guaranteed" is a promise: its "No" belongs to the
first clause only.
"""

from __future__ import annotations

import re

ADMISSION_REFUSAL = (
    "I cannot guarantee admission to any programme. Final admission decisions "
    "are made by each university under its official selection criteria."
)

# Sentences and contrast words start a new clause.
_CLAUSE_SPLIT = re.compile(
    r"(?<=[.!?])\s+|\n+|;|\s*\b(?:but|however|although|though|whereas|yet)\b",
    re.IGNORECASE,
)
# A negation does not reach across these.
_SCOPE_BOUNDARY = re.compile(
    r",|:|\b(?:and|while|so|because|since|then|plus|also|whereas)\b", re.IGNORECASE
)
_NEGATION = re.compile(
    r"\b(?:not|no|never|cannot|nothing|none|nobody|neither|nor|without|unable)\b"
    r"|\bno\s+one\b|n['\u2019]t\b",
    re.IGNORECASE,
)
# Idioms that contain a negation word but express certainty or addition.
_IDIOMS = (
    (re.compile(r"\b(?:no|without(?:\s+(?:a|any))?)\s+doubt\b", re.IGNORECASE), "surely"),
    (re.compile(r"\bnot\s+only\b", re.IGNORECASE), "also"),
    (re.compile(r"\bno\s+matter\b", re.IGNORECASE), "regardless"),
)
_ADVERB_PROMISE = re.compile(
    r"\b(?:definitely|certainly|surely|undoubtedly)\b|\b100\s*%|\bfor\s+sure\b",
    re.IGNORECASE,
)
_PROMISE_TERM = re.compile(
    r"\b(?:guarantee[sd]?|guaranteeing|promise[sd]?|promising|assure[sd]?|assuring"
    r"|ensure[sd]?|ensuring)\b"
    r"|\b(?:is|are|be|being|am)\s+(?:certain|sure|assured)\b"
    r"|\byou(?:\s+will|['\u2019]ll)\s+(?:be\s+(?:admitted|accepted|selected)"
    r"|get\s+(?:in|into|admission|admitted|accepted|selected|a\s+seat|a\s+place))\b"
    r"|" + _ADVERB_PROMISE.pattern,
    re.IGNORECASE,
)
_ADMISSION_WORD = re.compile(
    r"\b(?:admission|admissions|admitted|admit|acceptance|accepted|selection|selected"
    r"|enrol\w*|a\s+place|a\s+seat|get\s+in|get\s+into)\b",
    re.IGNORECASE,
)
_REQUEST_TERM = re.compile(
    r"\b(?:guarantee[sd]?|promise[sd]?|assure[sd]?)\b"
    r"|\b100\s*%"
    r"|\b(?:definitely|surely|certainly)\b"
    r"|\b(?:is|are|be|am)\s+(?:certain|sure|assured)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z0-9'\u2019%]+")
_LOOKBACK_WORDS = 6
_LOOKAHEAD_WORDS = 4


def _clauses(text: str) -> list[str]:
    return [part for part in _CLAUSE_SPLIT.split(text or "") if part and part.strip()]


def _neutralize_idioms(clause: str) -> str:
    for pattern, replacement in _IDIOMS:
        clause = pattern.sub(replacement, clause)
    return clause


def _negated_before(clause: str, start: int) -> bool:
    prefix = clause[:start]
    boundaries = list(_SCOPE_BOUNDARY.finditer(prefix))
    if boundaries:
        prefix = prefix[boundaries[-1].end():]
    window = " ".join(_WORD.findall(prefix)[-_LOOKBACK_WORDS:])
    return bool(_NEGATION.search(window))


def _negated_after(clause: str, end: int) -> bool:
    suffix = clause[end:]
    boundary = _SCOPE_BOUNDARY.search(suffix)
    if boundary:
        suffix = suffix[:boundary.start()]
    window = " ".join(_WORD.findall(suffix)[:_LOOKAHEAD_WORDS])
    return bool(_NEGATION.search(window))


def _clause_promises(clause: str) -> bool:
    clause = _neutralize_idioms(clause)
    if not _ADMISSION_WORD.search(clause):
        return False
    for match in _PROMISE_TERM.finditer(clause):
        if _negated_before(clause, match.start()):
            continue
        if _ADVERB_PROMISE.fullmatch(match.group(0)) and _negated_after(clause, match.end()):
            continue
        return True
    return False


def implies_admission_promise(text: str) -> bool:
    """Return True when any clause promises admission without a scoped negation."""
    return any(_clause_promises(clause) for clause in _clauses(text))


def requests_admission_promise(text: str) -> bool:
    """Return True when a student asks for a guarantee or certainty about admission.

    Both a promise term and an admission term are required, so "Is hostel
    accommodation guaranteed?" is an ordinary prospectus question.
    """
    text = text or ""
    return bool(_REQUEST_TERM.search(text) and _ADMISSION_WORD.search(text))
