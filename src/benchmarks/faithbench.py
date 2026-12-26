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
from constants import MAX_INTERPRETATION_CHARS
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
    r"^(?:(?:based (?:solely |only )?on [^:\n]*?(?:passage|text|source|information)"
    r"[^:\n]*?),?\s*)?"
    r"(?:(?:here(?:'s| is)|i can offer)\s+)?(?:a |the )?(?:following )?concise summary"
    r"[^:\n]*:\s*",
    re.IGNORECASE,
)
_ATTRIBUTION = re.compile(
    r"^(?:(?:the|this) (?:passage|text|article|source|summary|information|context)|"
    r"it)\s+(?:also\s+|then\s+|primarily\s+|briefly\s+)?"
    r"(?:states|mentions|describes|discusses|contains|provides|indicates|notes|"
    r"says|explains|highlights|shows|reports|includes|details|emphasizes|"
    r"offers|presents|gives)\s+(?:that\s+)?",
    re.IGNORECASE,
)
_META_COMMENTARY = re.compile(
    r"^(?:this summary\b|"
    r"it(?:'s| is) (?:important|worth) (?:to note|noting) that the passage "
    r"(?:appears?|seems?) to\b|"
    r"(?:however,?\s+)?the passage (?:does not|doesn't) seem to\b)",
    re.IGNORECASE,
)
_TITLE = re.compile(r'titled\s+"?([^".\n]+)"?', re.IGNORECASE)
_LIST_LEADIN = re.compile(
    r":\s*\n\s*(?:\(?\d+[.)]|[-*•])\s*$", re.IGNORECASE
)
_LIST_MARKER = re.compile(r"^\(?\d+[.)]$")
_COMPOUND = re.compile(r",?\s+(?:and|but)\s+", re.IGNORECASE)
# Tails that continue a noun phrase instead of starting a new clause.
_NON_SUBJECT_TAIL = re.compile(
    r"^(?:more|most|also|then|now|later|recently|including|such|especially|"
    r"particularly|mainly|mostly|largely)\b",
    re.IGNORECASE,
)
_ORDINAL = re.compile(
    r"^(?:the\s+)?(?:first|second|other)(?:\s+one)?\s+(is|was)\s+",
    re.IGNORECASE,
)
_TOPIC = re.compile(r"^([A-Z][\w'.-]*(?:\s+[A-Z][\w'.-]*){0,3})\s+is\s+")
_NOT_TOPICS = frozenset(
    {
        "the", "a", "an", "this", "that", "it", "they", "he", "she",
        "there", "one",
    }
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
    r"discuss|discusses|identify|identifies|rank|ranks|remain|remains|"
    r"gain|gains|report|reports|confirm|confirms|locate|locates|kill|kills|"
    r"destroy|destroys)\b|"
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
    return re.sub(r"(?<=[.!?])(?=[A-Z])(?![A-Z]\.)", " ", text)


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
        matches = list(_COMPOUND.finditer(part))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(part)
            tail = part[match.end():end]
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



def _fit_clause(clause: str) -> list[str]:
    """Split a too-long clause at safe boundaries so it can pass schema limits."""
    if len(clause) <= MAX_INTERPRETATION_CHARS:
        return [clause]
    raw_lines = clause.splitlines()
    lines: list[str] = []
    for raw_line in raw_lines:
        line = raw_line.strip(" ,;-•*")
        if not line or line.endswith(":") or _LIST_MARKER.match(line):
            continue
        if raw_line.lstrip().startswith(("-", "*", "•")) and line[:1].isupper():
            line = line[0].lower() + line[1:]
        lines.append(line)
    if len(lines) > 1:
        pieces: list[str] = []
        for line in lines:
            pieces.extend(_fit_clause(line))
        return pieces
    for pattern, joiner in (
        (r"\s*;\s*", "; "),
        (r"\s*:\s+", ": "),
        (r"\s*,\s+", ", "),
    ):
        parts = [part.strip(" ,;:") for part in re.split(pattern, clause)]
        parts = [part for part in parts if part]
        if len(parts) > 1:
            pieces = []
            current = ""
            for part in parts:
                for piece in _fit_clause(part):
                    candidate = f"{current}{joiner}{piece}" if current else piece
                    if len(candidate) <= MAX_INTERPRETATION_CHARS:
                        current = candidate
                    else:
                        if current:
                            pieces.append(current)
                        current = piece
            if current:
                pieces.append(current)
            return pieces
    words = clause.split()
    pieces = []
    current = ""
    for word in words:
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= MAX_INTERPRETATION_CHARS:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def _rewrite_meta_clause(clause: str, topic: str | None) -> str:
    """Turn meta wording into a checkable claim when a safe rewrite exists."""
    text = clause
    named = re.match(
        r"^(two|three|four|multiple|several)\s+"
        r"(?:(?:separate|different|unrelated)\s+)?entities named\s+"
        r'"?([^":\n]+?)"?(?::.*)?$',
        text,
        re.IGNORECASE,
    )
    if named:
        name = named.group(2).strip().rstrip(".")
        return f"There are {named.group(1).lower()} entities named {name}."
    people = re.match(
        r"^(two|three|four|multiple|several)\s+"
        r"(?:(?:separate|different|unrelated)\s+)?"
        r"(?:individuals|people) named\s+"
        r'"?([^":\n]+?)"?(?::.*)?$',
        text,
        re.IGNORECASE,
    )
    if people:
        name = people.group(2).strip().rstrip(".")
        return f"There are {people.group(1).lower()} individuals named {name}."
    if re.match(
        r"^(?:two|three|four|multiple|several)\s+"
        r"(?:(?:different|separate)\s+)?(?:films|movies)\b.*\btitled\b",
        text,
        re.IGNORECASE,
    ):
        title = re.search(r'titled\s+"?([^".\n]+)', text, re.IGNORECASE)
        if title:
            return f'Two different films are titled "{title.group(1).strip()}".'
    listed = re.match(
        r"^(two|three|four|multiple|several)\s+"
        r"(?:(?:separate|different|unrelated)\s+)?entities:\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if listed:
        content = listed.group(2).strip().rstrip(".")
        pair = re.match(r"^(.+),\s+and\s+(.+)$", content)
        if pair:
            return (
                f"{pair.group(1)}, and {pair.group(2)} are both mentioned."
            )
    indiv = re.match(
        r"^(two|three|four|multiple|several)\s+"
        r"(?:(?:separate|different)\s+)?(?:individuals|people):\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if indiv:
        content = indiv.group(2).strip().rstrip(".")
        return f"{content} are {indiv.group(1).lower()} individuals."
    separated = re.match(
        r"^(.+?)\s+are two separate individuals\b.*$", text, re.IGNORECASE
    )
    if separated:
        return f"{separated.group(1)} are two individuals."
    info = re.match(
        r"^(?:biographical |basic )?information about ([A-Z][^,]+), "
        r"((?:an?|the) .+)$",
        text,
        re.IGNORECASE,
    )
    if info:
        return f"{info.group(1)} is {info.group(2)}"
    if topic:
        titled = re.match(
            r'^the (?:first|second|other) film titled\s+"?[^"]+"?\s+'
            r"is from (\d{4}) and stars (.+)$",
            text,
            re.IGNORECASE,
        )
        if titled:
            return f"{topic} is a {titled.group(1)} film starring {titled.group(2)}"
        ordinal = re.match(
            r"^the (?:first|second|other)(?:\s+(?:film|movie|one|individual|person|"
            r"work|entity))?\s+(is|was)\s+(.+)$",
            text,
            re.IGNORECASE,
        )
        if ordinal:
            return f"{topic} {ordinal.group(1).lower()} {ordinal.group(2)}"
        appositive = re.match(
            r"^the (?:first|second|other)(?:\s+(?:film|movie))?,\s+(.+)$",
            text,
            re.IGNORECASE,
        )
        if appositive:
            return f"{topic}, {appositive.group(1)}"
    return text


def _strip_connector(sentence: str) -> str:
    return re.sub(
        r"^(?:additionally|furthermore|moreover|however),?\s+",
        "",
        sentence,
        flags=re.IGNORECASE,
    ).strip()


def _clean_sentence(sentence: str) -> str:
    sentence = _strip_connector(sentence)
    sentence = _ATTRIBUTION.sub("", sentence).strip()
    sentence = re.sub(
        r",?\s+on the other hand,?\s+", " ", sentence, flags=re.IGNORECASE
    ).strip()
    ordinal_appositive = re.match(
        r"^the (?:first|second|other),\s+(.+)$", sentence, re.IGNORECASE
    )
    if ordinal_appositive and ordinal_appositive.group(1)[:1].isupper():
        sentence = ordinal_appositive.group(1)
    return sentence.strip()


def summary_clauses(summary: str) -> list[str]:
    """Turn a FaithBench summary into standalone clauses for scoring.

        Removes summary boilerplate and list formatting, resolves ordinal openings
    against the last subject or quoted title, splits compound sentences, keeps
    meta and Note statements so the gates can judge them, splits clauses that
    exceed the claim length limit, and drops fragments that cannot stand as
    claims: lowercase clauses of 12 or more characters that start with a
    conjunction or a verb without a subject, or have no finite verb, compound-split
    clauses of 30 characters or fewer with no finite verb, and no-verb fragments
    that end in a title abbreviation or initials or start a colon definition label.
    """
    text = _OPENERS.sub("", summary.strip())
    clauses: list[str] = []
    topic: str | None = None
    for raw in split_sentences(text) or [text]:
        without_connector = _strip_connector(raw)
        from_attribution = _ATTRIBUTION.match(without_connector) is not None
        sentence = _clean_sentence(raw)
        if not sentence or _META_COMMENTARY.match(sentence):
            continue
        title = _TITLE.search(sentence)
        if title:
            topic = title.group(1).strip()
        if _LIST_LEADIN.search(sentence):
            continue
        subject = _TOPIC.match(sentence)
        if subject and subject.group(1).casefold() not in _NOT_TOPICS:
            topic = subject.group(1)
        parts = _split_compound(sentence)
        for clause in parts:
            cleaned = clause.strip(" ,;-")
            if not cleaned or _LIST_MARKER.match(cleaned):
                continue
            cleaned = _rewrite_meta_clause(cleaned, topic)
            if topic and _ORDINAL.match(cleaned):
                ordinal = _ORDINAL.match(cleaned)
                assert ordinal is not None
                cleaned = f"{topic} {ordinal.group(1).lower()} {cleaned[ordinal.end():]}"
            if _is_fragment(
                cleaned, compound_split=len(parts) > 1
            ) and not (from_attribution and cleaned[:1].islower()):
                continue
            for piece in _fit_clause(cleaned):
                if piece != cleaned and _is_fragment(piece, compound_split=False):
                    continue
                clauses.append(piece)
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
