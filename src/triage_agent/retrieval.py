"""Keyword search over the policy documents.

Each "## " section is one passage. A passage's score is the share of the query
it covers, where rare words weigh more than common ones (inverse document
frequency). The score is between 0 and 1, so one fixed cutoff can separate a
weak match from a real one. Passages well behind the best one are dropped too.
Query words that appear in no policy get the
highest weight, which pushes questions about unknown topics below the cutoff.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from triage_agent.schemas import PolicyMatch

MIN_SCORE = 0.4
RELATIVE_CUTOFF = 0.7  # share of the best score that a passage must reach
TOP_K = 4

STOPWORDS = frozenset(
    """a about an and any are as at be been but by can could did do does for from get had has
    have how i if in into is it its may me my no not of on or our should so some that the their
    them there they this to up was we were what when where which who will with would you your
    apply applies guidance policy policies rule rules say says""".split()
)


def stem(word: str) -> str:
    """Strip common endings so "reported" and "reporting" match "report"."""
    for ending, replacement in (("ies", "y"), ("ing", ""), ("ed", ""), ("s", "")):
        if word.endswith(ending) and not word.endswith("ss") and len(word) - len(ending) >= 3:
            word = word[: -len(ending)] + replacement
            break
    if len(word) > 3:
        word = word.removesuffix("e")
    if len(word) > 3 and word[-1] == word[-2]:
        word = word[:-1]
    return word


def terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {stem(w) for w in words if len(w) > 1 and w not in STOPWORDS}


@dataclass(frozen=True)
class Passage:
    match: PolicyMatch
    terms: frozenset[str]


def load_passages(folder: Path) -> list[Passage]:
    """Read every policy in the folder and split it into sections."""
    files = sorted(Path(folder).glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No policy documents found in {folder}")

    passages = []
    for path in files:
        header, *sections = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
        meta = dict(re.findall(r"^(\w+):\s*(.+?)\s*$", header, flags=re.MULTILINE))
        if "policy_id" not in meta or "title" not in meta:
            raise ValueError(f"{path.name} must start with policy_id and title")
        for section in sections:
            match = PolicyMatch(
                policy_id=meta["policy_id"],
                policy_title=meta["title"],
                excerpt=section.strip(),
                source_filename=path.name,
            )
            passages.append(Passage(match, frozenset(terms(f"{meta['title']} {section}"))))
    return passages


class PolicyIndex:
    def __init__(self, passages: list[Passage]):
        self._passages = passages

    def _weight(self, term: str) -> float:
        containing = sum(term in p.terms for p in self._passages)
        return math.log((len(self._passages) + 1) / (containing + 1)) + 1

    def search(self, query: str, top_k: int = TOP_K) -> list[PolicyMatch]:
        weights = {term: self._weight(term) for term in terms(query)}
        if not weights:
            return []
        total = sum(weights.values())

        scored = []
        for passage in self._passages:
            score = sum(w for term, w in weights.items() if term in passage.terms) / total
            if score >= MIN_SCORE:
                scored.append((score, passage))
        if not scored:
            return []
        best = max(score for score, _ in scored)
        scored = [item for item in scored if item[0] >= best * RELATIVE_CUTOFF]
        # Between equal scores the shorter passage is the more focused one.
        scored.sort(key=lambda item: (-item[0], len(item[1].terms)))
        return [passage.match for _, passage in scored[:top_k]]
