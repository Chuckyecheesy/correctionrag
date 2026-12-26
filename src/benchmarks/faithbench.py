"""FaithBench claim-level agreement metrics (spec.md §18.3)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field

from benchmarks.claims import claim_for, parent_for_context
from benchmarks.metrics import cohen_kappa, ratio
from benchmarks.records import (
    Verifier,
    best_sentence,
    best_sentence_window,
    load_jsonl,
    split_sentences,
)
from models import StrictModel


class FaithBenchRecord(StrictModel):
    id: str = Field(min_length=1)
    context: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    label: Literal["faithful", "unfaithful"]


@dataclass(frozen=True)
class FaithBenchMetrics:
    records: int
    classified: int
    unclassified: int
    sentences: int
    schema_invalid: int
    human_faithful: int
    predicted_faithful: int
    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int
    agreement: float | None
    kappa: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


_OPENERS = re.compile(
    r"^(?:(?:based (?:solely )?on [^:\n]*?(?:passage|text|source|information)"
    r"[^:\n]*?),\s*)?here(?:'s| is) (?:a )?concise summary[^:\n]*:\s*",
    re.IGNORECASE,
)
_ATTRIBUTION = re.compile(
    r"^(?:the|this) (?:passage|text|article|source|summary|information|context)\s+"
    r"(?:states|mentions|describes|contains|provides|indicates|notes|says|"
    r"explains|highlights|shows|reports)\s+(?:that\s+)?",
    re.IGNORECASE,
)
_META = re.compile(
    r"(?:"
    r"concise summary|"
    r"the information provided .* (?:incorrect|misleading)|"
    r"the correct information should be|"
    r"(?:the|this) (?:passage|text|source) (?:does not|doesn't)\b|"
    r"^(?:multiple|several|separate) "
    r"(?:individuals|entities|people|films|movies|actresses|actors)\b|"
    r"^there (?:are|were) (?:two|three|multiple|several)\b|"
    r"^this (?:means|suggests|indicates) that\b|"
    r"\b(?:two|three) (?:different |separate )?"
    r"(?:films|movies|individuals|entities|actresses|actors)\b|"
    r"\bused for (?:two|three) different\b|"
    r"^\(?\s*note:\s|"
    r"^this has been corrected in the summary\b|"
    r"^this information was added in the original prompt\b|"
    r"^there is no (?:passage|additional context)\b|"
    r"^you asked me to summarize\b|"
    r":\s*\n\s*(?:\(?\d+[.)]|[-*•])\s*$"
    r")",
    re.IGNORECASE,
)
_COMPOUND = re.compile(
    r",\s+(?:and|but)\s+|"
    r"\s+(?:and|but)\s+(?=(?:the|a|an|this|that|these|those|it|they|he|she|"
    r"there|police|his|her|its|their)\b)",
    re.IGNORECASE,
)
# Tails that continue a noun phrase instead of starting a new clause.
_NON_SUBJECT_TAIL = re.compile(
    r"^(?:more|most|also|then|now|later|recently|including|such|especially|"
    r"particularly|mainly|mostly|largely)\b",
    re.IGNORECASE,
)
_ORDINAL = re.compile(
    r"^(?:the\s+)?(?:first|second|other)(?:\s+one)?\s+(?:is\s+)?",
    re.IGNORECASE,
)
_TOPIC = re.compile(r"^([A-Z][\w'.-]*(?:\s+[A-Z][\w'.-]*){0,3})\s+is\s+")
_NOT_TOPICS = frozenset(
    {"the", "a", "an", "this", "that", "it", "they", "he", "she", "there"}
)
# Finite-verb heuristic for fragment detection. Excluded -ed words are
# adjectives and participles that do not make a clause a claim. The modal
# "may" is lowercase-only, so the month name "May" does not count as a verb.
_CLAUSE_VERB = re.compile(
    r"\b(?:am|is|are|was|were|be|been|being|have|has|had|do|does|did|"
    r"will|would|shall|should|can|could|(?-i:may)|might|must|ought|need|needs|dare|"
    r"made|took|held|won|led|lost|kept|left|felt|sent|spent|built|bought|"
    r"brought|caught|taught|thought|found|told|sold|heard|said|paid|met|set|"
    r"put|cut|hit|let|ran|came|went|gave|saw|knew|grew|drew|began|became|"
    r"broke|chose|drove|ate|fell|flew|forgot|got|hid|lay|rode|rang|sang|sank|"
    r"shook|shot|slept|spoke|stood|stole|struck|swam|threw|understood|woke|"
    r"wore|rose|died|sat|read|shut|hurt|fought|fed|meant|lent|dealt|dreamt|"
    r"come|comes|include|includes|plan|plans|reflect|reflects|boast|boasts|"
    r"feature|features|cycle|cycles|continue|continues|host|hosts|monitor|"
    r"monitors|influence|influences|hack|hacks|play|plays|serve|serves|hold|"
    r"holds|contain|contains|provide|provides|offer|offers|show|shows|cover|"
    r"covers|reach|reaches|represent|represents|use|uses|describe|describes|"
    r"identify|identifies|rank|ranks|remain|remains|gain|gains|report|reports|"
    r"confirm|confirms|locate|locates|kill|kills|destroy|destroys)\b|"
    r"(?<!-)\b(?!(?:hundred|sacred|naked|wicked|beloved|blessed|crooked|"
    r"ragged|rugged|jagged|aged|learned|related|talented|gifted|detailed|"
    r"united|named|called|based|located|unspecified|unnamed|unidentified|"
    r"unrelated|unprecedented|widespread|so-called)\b)[a-z]{3,}ed\b",
    re.IGNORECASE,
)
_FRAGMENT_CONJUNCTION = re.compile(r"^(?:and|but|or|nor|so|yet)\b", re.IGNORECASE)
# Trailing fragments left when sentence splitting cuts after a title or initials,
# for example "Chris Eubank Sr." or "Tolkien and C.S.".
_ABBREVIATION_END = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Jr|Sr|St|vs|etc|Inc|Ltd|Co|No|Gen|Col|Lt|Sgt|"
    r"Capt|Prof|Rev)\.|(?:\b[A-Z]\.)+)$"
)
# Definition labels such as "Francis I (1494-1547): King of France ..." that have
# no finite verb and cannot stand as claims.
_LABEL_COLON = re.compile(r"^[^:\n]{2,60}:\s|\):\s")
_LOWERCASE_MIN_LENGTH = 12
_SHORT_SPLIT_MAX_LENGTH = 30


def _is_fragment(clause: str, compound_split: bool) -> bool:
    """Return True when a clause is a leftover fragment, not a claim.

    Lowercase clauses are checked only at 12 characters or more, so short
    sentences such as "tiny." still reach schema validation. Short clauses
    are dropped only when a compound split leaves them without a finite verb.
    No-verb fragments that end in a title abbreviation or initials, or that
    start a colon definition label, are always fragments.
    """
    starts_with_verb = _CLAUSE_VERB.match(clause) is not None
    has_verb = _CLAUSE_VERB.search(clause) is not None
    if not has_verb and (
        _ABBREVIATION_END.search(clause) is not None
        or _LABEL_COLON.search(clause) is not None
    ):
        return True
    starts_fragment = (
        _FRAGMENT_CONJUNCTION.match(clause) is not None
        or starts_with_verb
        or not has_verb
    )
    if (
        clause[0].islower()
        and len(clause) >= _LOWERCASE_MIN_LENGTH
        and starts_fragment
    ):
        return True
    return (
        compound_split and len(clause) <= _SHORT_SPLIT_MAX_LENGTH and not has_verb
    )


def normalize_context(text: str) -> str:
    """Undo FaithBench's tokenized spacing so quotes match readable prose."""
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"``\s*(.*?)\s*''", r'"\1"', text)
    text = re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"\s+([.,;:!?%\])])", r"\1", text)
    text = re.sub(r"([$€£])\s+", r"\1", text)
    return re.sub(r"(?<=[.!?])(?=[A-Z])", " ", text)


def _starts_clause(text: str) -> bool:
    """True when a split tail can stand as its own clause."""
    return (
        _CLAUSE_VERB.search(text) is not None
        and _CLAUSE_VERB.match(text) is None
        and _FRAGMENT_CONJUNCTION.match(text) is None
        and _NON_SUBJECT_TAIL.match(text) is None
    )


def _split_compound(sentence: str) -> list[str]:
    """Split at conjunctions only when both sides are full clauses.

    List tails such as "and books" or "and Marvin Hagler" have no finite verb,
    so they stay attached to the clause that owns them.
    """
    clauses: list[str] = []
    for part in sentence.split(";"):
        start = 0
        for match in _COMPOUND.finditer(part):
            tail = part[match.end():]
            if _CLAUSE_VERB.search(part[start:match.start()]) is None:
                continue
            if not _starts_clause(tail):
                continue
            clauses.append(part[start:match.start()].strip(" ,;-"))
            start = match.end()
        tail = part[start:].strip(" ,;-")
        if tail:
            clauses.append(tail)
    return [clause for clause in clauses if clause]



def _clean_sentence(sentence: str) -> str:
    sentence = _ATTRIBUTION.sub("", sentence).strip()
    sentence = re.sub(
        r"^(?:additionally|furthermore|moreover|however),?\s+",
        "",
        sentence,
        flags=re.IGNORECASE,
    ).strip()
    sentence = re.sub(
        r",?\s+on the other hand,?\s+", " ", sentence, flags=re.IGNORECASE
    ).strip()
    return re.sub(
        r"^the (?:first|second|other),\s+", "", sentence, flags=re.IGNORECASE
    ).strip()


def summary_clauses(summary: str) -> list[str]:
    """Turn a FaithBench summary into standalone clauses for scoring.

    Removes summary boilerplate and meta commentary, resolves ordinal openings
    against the last subject or quoted title, splits compound sentences, and drops
    fragments that cannot stand as claims: lowercase clauses of 12 or more
    characters that start with a conjunction or a verb without a subject, or have
    no finite verb, compound-split clauses of 30 characters or fewer with no
    finite verb, and no-verb fragments that end in a title abbreviation or
    initials or start a colon definition label.
    """
    text = _OPENERS.sub("", summary.strip())
    clauses: list[str] = []
    topic: str | None = None
    for raw in split_sentences(text) or [text]:
        sentence = _clean_sentence(raw)
        if not sentence:
            continue
        subject = _TOPIC.match(sentence)
        if subject and subject.group(1).casefold() not in _NOT_TOPICS:
            topic = subject.group(1)
        if _META.search(sentence) or re.search(
            r"\bthe passage\b", sentence, re.IGNORECASE
        ):
            title = re.search(r'titled\s+"?([^".\n]+)"?', sentence, re.IGNORECASE)
            if title:
                topic = title.group(1).strip()
            continue
        parts = _split_compound(sentence)
        for clause in parts:
            cleaned = clause.strip(" ,;-")
            if not cleaned:
                continue
            if topic and _ORDINAL.match(cleaned):
                cleaned = _ORDINAL.sub(f"{topic} is ", cleaned, count=1)
            if _is_fragment(cleaned, compound_split=len(parts) > 1):
                continue
            clauses.append(cleaned)
    return clauses


def load_faithbench(path: Path) -> list[FaithBenchRecord]:
    return load_jsonl(path, FaithBenchRecord)


def evaluate_faithbench(
    records: Sequence[FaithBenchRecord], verify: Verifier
) -> FaithBenchMetrics:
    """A summary is faithful only when every valid mapped clause is accepted."""
    tp = tn = fp = fn = 0
    sentence_count = schema_invalid = classified = 0
    human_faithful = predicted_faithful = 0
    for record in records:
        context = normalize_context(record.context)
        parent = parent_for_context(context)
        valid = 0
        accepted = 0
        for clause in summary_clauses(record.summary):
            sentence_count += 1
            quote = best_sentence(context, clause)
            claim = claim_for(clause, quote, parent.parent_id)
            if claim is None:
                schema_invalid += 1
                continue
            valid += 1
            if verify(claim, context):
                accepted += 1
                continue
            window = best_sentence_window(context, clause)
            if window is None:
                continue
            window_claim = claim_for(clause, window, parent.parent_id)
            if window_claim is not None and verify(window_claim, context):
                accepted += 1
        if valid == 0:
            continue
        classified += 1
        predicted = accepted == valid
        human = record.label == "faithful"
        if predicted:
            predicted_faithful += 1
        if human:
            human_faithful += 1
        if predicted and human:
            tp += 1
        elif predicted and not human:
            fp += 1
        elif not predicted and human:
            fn += 1
        else:
            tn += 1
    return FaithBenchMetrics(
        records=len(records),
        classified=classified,
        unclassified=len(records) - classified,
        sentences=sentence_count,
        schema_invalid=schema_invalid,
        human_faithful=human_faithful,
        predicted_faithful=predicted_faithful,
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        agreement=ratio(tp + tn, classified),
        kappa=cohen_kappa(tp, tn, fp, fn) if classified else None,
    )
