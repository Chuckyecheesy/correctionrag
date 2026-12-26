"""Repeatable benchmark metrics and target checks (spec.md §18)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import benchmarks
from benchmarks import faithbench, latency, ragtruth
from benchmarks.claims import claim_for, parent_for_context
from benchmarks.metrics import cohen_kappa, percentile, ratio, span_f1
from benchmarks.records import (
    Verifier,
    best_sentence,
    best_sentence_window,
    load_jsonl,
    sample_records,
    split_sentences,
)
from benchmarks.report import Target, assess_targets, format_report
from benchmarks.runner import run_eval
from benchmarks.verify import build_claim_verifier
from config import load_preset
from errors import PeiRagError
from models import AtomicClaim, GateBResult
from verification import nli_gate
from verification.deterministic import gate_a


def test_public_api_exposes_callers_without_internal_imports() -> None:
    assert sorted(benchmarks.__all__) == list(benchmarks.__all__)
    for name in benchmarks.__all__:
        assert hasattr(benchmarks, name), name
    assert benchmarks.run_eval is run_eval
    assert benchmarks.format_report is format_report
    assert benchmarks.evaluate_faithbench is faithbench.evaluate_faithbench
    assert benchmarks.evaluate_ragtruth is ragtruth.evaluate_ragtruth
    assert benchmarks.measure_gate_a_latency is latency.measure_gate_a_latency


def test_undefined_rates_are_none_not_fake_zero() -> None:
    assert ratio(0, 0) is None
    assert ratio(1, 4) == 0.25


def test_span_f1_handles_degenerate_values() -> None:
    assert span_f1(None, 0.5) is None
    assert span_f1(0.0, 0.0) == 0.0
    assert span_f1(1.0, 0.5) == pytest.approx(2.0 / 3.0)


def test_cohen_kappa_respects_skew_and_perfect_agreement() -> None:
    assert cohen_kappa(10, 10, 0, 0) == 1.0
    assert cohen_kappa(5, 5, 5, 5) == pytest.approx(0.0)
    assert cohen_kappa(20, 15, 5, 10) == pytest.approx(0.4)
    assert cohen_kappa(0, 0, 0, 0) == 0.0


def test_percentile_uses_nearest_rank() -> None:
    values = [float(value) for value in range(1, 101)]
    assert percentile(values, 50.0) == 50.0
    assert percentile(values, 99.0) == 99.0
    with pytest.raises(ValueError, match="at least one value"):
        percentile([], 99.0)


def test_best_sentence_prefers_exact_match_then_earliest_overlap() -> None:
    context = "Revenue grew 21%. Costs fell 3%. Margin grew 21% in 2021."
    assert best_sentence(context, "revenue grew 21%") == "Revenue grew 21%."
    assert best_sentence(context, "Margin grew 21% in 2021.") == (
        "Margin grew 21% in 2021."
    )
    assert best_sentence("", "anything") == ""
    assert split_sentences("One. Two!  Three? ") == ["One.", "Two!", "Three?"]
    assert split_sentences(
        "Hardy studied with J.R.R. Tolkien. Next one! Mr. Smith left."
    ) == [
        "Hardy studied with J.R.R. Tolkien.",
        "Next one!",
        "Mr. Smith left.",
    ]


def test_sentence_boundaries_after_terminal_abbreviations() -> None:
    assert split_sentences(
        "Dr. Smith met Chris Eubank Sr. The gallery belongs to Acme Inc. "
        "It opened in London."
    ) == [
        "Dr. Smith met Chris Eubank Sr.",
        "The gallery belongs to Acme Inc.",
        "It opened in London.",
    ]
    assert split_sentences("Chris Eubank Sr. met Dr. Smith.") == [
        "Chris Eubank Sr. met Dr. Smith."
    ]
    summary = "The fighter was Chris Eubank Sr. The passage describes two different films."
    assert faithbench.summary_clauses(summary) == [
        "The fighter was Chris Eubank Sr.",
        "two different films.",
    ]


def test_best_sentence_window_adds_the_higher_overlap_neighbour() -> None:
    context = (
        "Other topic sentence here. Alpha beta gamma delta epsilon. "
        "Alpha apple river stone."
    )
    target = "Alpha beta gamma delta epsilon"
    assert best_sentence(context, target) == "Alpha beta gamma delta epsilon."
    assert best_sentence_window(context, target) == (
        "Alpha beta gamma delta epsilon. Alpha apple river stone."
    )
    only_prev = "Alpha apple river stone. Alpha beta gamma delta epsilon."
    assert best_sentence_window(only_prev, target) == only_prev
    assert best_sentence_window("One sentence only.", target) is None
    long_context = (
        f"{'word ' * 110}Alpha beta gamma delta epsilon. {'Alpha ' + 'word ' * 30}."
    )
    assert best_sentence_window(long_context, target) is None
    spread = (
        "Start none. Alpha beta. Gamma delta. Epsilon zeta. Tail none."
    )
    assert best_sentence_window(spread, "Alpha beta gamma delta") == (
        "Alpha beta. Gamma delta."
    )


def test_faithbench_window_retry_runs_only_after_single_quote_fails() -> None:
    record = faithbench.FaithBenchRecord(
        id="window",
        context=(
            "Other facts are here in prose. Alpha beta gamma delta epsilon. "
            "Alpha apple river stone."
        ),
        summary="Alpha beta gamma delta epsilon.",
        label="faithful",
    )
    quotes: list[str] = []

    def reject_single(claim: AtomicClaim, context: str) -> bool:
        del context
        quotes.append(claim.quote)
        return claim.quote.startswith("Alpha beta gamma delta epsilon. Alpha")

    metrics = faithbench.evaluate_faithbench([record], reject_single)
    assert quotes == [
        "Alpha beta gamma delta epsilon.",
        "Alpha beta gamma delta epsilon. Alpha apple river stone.",
    ]
    assert metrics.predicted_faithful == 1

    accepted: list[str] = []

    def accept_single(claim: AtomicClaim, context: str) -> bool:
        del context
        accepted.append(claim.quote)
        return True

    again = faithbench.evaluate_faithbench([record], accept_single)
    assert accepted == ["Alpha beta gamma delta epsilon."]
    assert again.predicted_faithful == 1


def test_claim_mapping_uses_the_span_as_interpretation_not_filler() -> None:
    context = "Revenue grew 21% in 2021 across every region."
    parent = parent_for_context(context)
    point = "Revenue grew 21% in 2021."

    claim = claim_for(point, context, parent.parent_id)

    assert claim is not None
    assert claim.point == point
    assert claim.interpretation == point
    assert claim.quote == context
    assert claim_for("tiny", context, parent.parent_id) is None
    assert claim_for("x" * 321, context, parent.parent_id) is None


def test_jsonl_loader_reports_line_and_validation_errors(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "r1",
                        "context": "Context sentence.",
                        "summary": "Summary.",
                        "label": "faithful",
                    }
                ),
                json.dumps({"id": "r2", "summary": "missing context", "label": "faithful"}),
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(PeiRagError, match=r"data\.jsonl:2: invalid context"):
        faithbench.load_faithbench(path)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(PeiRagError, match="no records"):
        load_jsonl(empty, faithbench.FaithBenchRecord)
    with pytest.raises(PeiRagError, match="not found"):
        faithbench.load_faithbench(tmp_path / "missing.jsonl")


def test_jsonl_loader_validates_file_kind_and_encoding(tmp_path: Path) -> None:
    with pytest.raises(PeiRagError, match="not a file"):
        faithbench.load_faithbench(tmp_path)

    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(PeiRagError, match="cannot read benchmark dataset"):
        faithbench.load_faithbench(bad)


def test_sampling_is_seeded_and_keeps_dataset_order() -> None:
    records = [
        faithbench.FaithBenchRecord(
            id=f"r{index}", context="Context.", summary="Summary.", label="faithful"
        )
        for index in range(6)
    ]
    first = sample_records(records, 3, 42)
    second = sample_records(records, 3, 42)
    other = sample_records(records, 3, 7)
    assert [record.id for record in first] == [record.id for record in second]
    assert [record.id for record in first] != [record.id for record in other]
    assert first == sorted(first, key=lambda record: int(record.id[1:]))
    with pytest.raises(PeiRagError, match="positive"):
        sample_records(records, 0, 42)


def _ragtruth_records() -> list[ragtruth.RAGTruthRecord]:
    return [
        ragtruth.RAGTruthRecord.model_validate(
            {
                "id": "doc1",
                "context": (
                    "OK first fact is true in this report. "
                    "Nope second fact is false here. "
                    "Bad invented claim one here. "
                    "Bad invented claim two here."
                ),
                "question": "What is true?",
                "spans": [
                    {"text": "Bad invented claim one here.", "label": "hallucinated"},
                    {"text": "Bad invented claim two here.", "label": "hallucinated"},
                    {"text": "OK first fact is true in this report.", "label": "faithful"},
                    {"text": "Nope second fact is false here.", "label": "faithful"},
                    {
                        "text": "OK implicit fact is true here.",
                        "label": "faithful",
                        "implicit_true": True,
                    },
                ],
            }
        )
    ]


def _fake_verifier() -> Verifier:
    def verify(claim: AtomicClaim, context: str) -> bool:
        del context
        return claim.point.startswith("OK")

    return verify


def test_ragtruth_metrics_and_implicit_true_are_reported_separately() -> None:
    metrics = ragtruth.evaluate_ragtruth(_ragtruth_records(), _fake_verifier())

    assert metrics.spans == 5
    assert metrics.evaluated == 5
    assert metrics.schema_invalid == 0
    assert metrics.hallucinated == 2
    assert metrics.faithful == 2
    assert metrics.implicit_true == 1
    assert metrics.hallucination_recall == 1.0
    assert metrics.true_claim_acceptance == 0.5
    assert metrics.span_precision == pytest.approx(2.0 / 3.0)
    assert metrics.span_f1 == pytest.approx(0.8)
    assert metrics.implicit_true_acceptance == 1.0


def test_ragtruth_schema_invalid_spans_are_separate_and_not_rejected() -> None:
    record = ragtruth.RAGTruthRecord.model_validate(
        {
            "id": "doc1",
            "context": (
                "A context sentence long enough to be a quote here. "
                "Another context sentence long enough here."
            ),
            "spans": [
                {"text": "tiny", "label": "hallucinated"},
                {"text": "Valid faithful claim sentence.", "label": "faithful"},
            ],
        }
    )
    seen: list[str] = []

    def verify(claim: AtomicClaim, context: str) -> bool:
        del context
        seen.append(claim.point)
        return True

    metrics = ragtruth.evaluate_ragtruth([record], verify)

    assert seen == ["Valid faithful claim sentence."]
    assert metrics.spans == 2
    assert metrics.evaluated == 1
    assert metrics.schema_invalid == 1
    assert metrics.hallucinated == 0
    assert metrics.hallucination_recall is None
    assert metrics.true_claim_acceptance == 1.0


def test_ragtruth_missing_class_blocks_instead_of_reporting_zero() -> None:
    record = ragtruth.RAGTruthRecord.model_validate(
        {
            "id": "doc1",
            "context": "Only a hallucinated span is present in this context.",
            "spans": [
                {
                    "text": "Only a hallucinated span is present.",
                    "label": "hallucinated",
                }
            ],
        }
    )
    metrics = ragtruth.evaluate_ragtruth([record], lambda claim, *_: False)
    assert metrics.hallucination_recall == 1.0
    assert metrics.true_claim_acceptance is None
    assert metrics.span_precision == 1.0
    assert metrics.span_f1 == 1.0


def _faithbench_records() -> list[faithbench.FaithBenchRecord]:
    return [
        faithbench.FaithBenchRecord(
            id="good",
            context=(
                "OK first detail is true in the report. "
                "OK second detail is also true."
            ),
            summary=(
                "OK first detail is true in the report. "
                "OK second detail is also true."
            ),
            label="faithful",
        ),
        faithbench.FaithBenchRecord(
            id="bad",
            context=(
                "OK first detail is true in the report. "
                "This detail is unsupported here."
            ),
            summary=(
                "OK first detail is true in the report. "
                "This detail is unsupported here."
            ),
            label="unfaithful",
        ),
    ]


def test_faithbench_all_sentences_accepted_and_kappa() -> None:
    metrics = faithbench.evaluate_faithbench(_faithbench_records(), _fake_verifier())

    assert metrics.records == 2
    assert metrics.classified == 2
    assert metrics.sentences == 4
    assert metrics.schema_invalid == 0
    assert metrics.true_positives == 1
    assert metrics.true_negatives == 1
    assert metrics.agreement == 1.0
    assert metrics.kappa == 1.0


def test_faithbench_one_rejected_sentence_predicts_unfaithful() -> None:
    record = faithbench.FaithBenchRecord(
        id="tie",
        context=(
            "OK first detail is true in the report. "
            "This detail is unsupported here."
        ),
        summary=(
            "OK first detail is true in the report. "
            "This detail is unsupported here."
        ),
        label="unfaithful",
    )
    metrics = faithbench.evaluate_faithbench([record], _fake_verifier())
    assert metrics.predicted_faithful == 0
    assert metrics.true_negatives == 1


def test_faithbench_single_rejection_overrides_accepted_sentences() -> None:
    record = faithbench.FaithBenchRecord(
        id="mixed",
        context=(
            "OK first detail is true in the report. "
            "OK second detail is also true. "
            "This detail is unsupported here."
        ),
        summary=(
            "OK first detail is true in the report. "
            "OK second detail is also true. "
            "This detail is unsupported here."
        ),
        label="unfaithful",
    )
    metrics = faithbench.evaluate_faithbench([record], _fake_verifier())
    assert metrics.predicted_faithful == 0
    assert metrics.true_negatives == 1


def test_faithbench_mapping_keeps_meta_and_note_clauses() -> None:
    summary = (
        "The carcass has been buried. "
        "This has been corrected in the summary. "
        "This information was added in the original prompt but is not "
        "present in the provided passage. "
        "There is no passage provided. "
        "There is no additional context or connection provided. "
        "You asked me to summarize a passage, but you didn't provide one. "
        "( Note: The actual numbers for cases and deaths are missing in the "
        "provided passage.)"
    )
    assert faithbench.summary_clauses(summary) == [
        "The carcass has been buried.",
        "This has been corrected in the summary.",
        "This information was added in the original prompt but is not "
        "present in the provided passage.",
        "There is no passage provided.",
        "There is no additional context or connection provided.",
        "You asked me to summarize a passage",
        "you didn't provide one.",
        "( Note: The actual numbers for cases and deaths are missing in the "
        "provided passage.)",
    ]
    kept = "In the provided passage, Morton scored four goals."
    assert faithbench.summary_clauses(kept) == [kept]


def test_faithbench_mapping_strips_list_leadins_not_listed_facts() -> None:
    leadin = (
        "The passage describes two distinct topics:\n\n"
        "1. The first film was released in 2014."
    )
    assert faithbench.summary_clauses(leadin) == [
        "The first film was released in 2014."
    ]
    kept = "As of February 22, 2020:\n- Cases were confirmed in China."
    assert faithbench.summary_clauses(kept) == [kept]


def test_faithbench_mapping_drops_lowercase_fragments_not_claims() -> None:
    summary = (
        "The pilot was killed in the crash, and a marine lost his life during "
        "the rescue. and creeping Islamization. "
        "As of May 2020, cases were reported in China."
    )
    assert faithbench.summary_clauses(summary) == [
        "The pilot was killed in the crash",
        "a marine lost his life during the rescue.",
        "As of May 2020, cases were reported in China.",
    ]
    assert faithbench.summary_clauses("was relocated to a remote area.") == []
    assert faithbench.summary_clauses("the risk of failing to appear.") == []


def test_faithbench_mapping_keeps_list_tails_and_splits_full_clauses() -> None:
    listed = (
        "The collection includes paintings, silverware, and books dating back "
        "to the 17th century."
    )
    assert faithbench.summary_clauses(listed) == [listed]
    joined = (
        "The pilot was killed in the crash, and a marine lost his life during "
        "the rescue."
    )
    assert faithbench.summary_clauses(joined) == [
        "The pilot was killed in the crash",
        "a marine lost his life during the rescue.",
    ]


def test_faithbench_compounds_split_only_independent_clauses() -> None:
    summary = (
        "Alice was born in London and Bob was born in Paris "
        "and Carol was born in Rome."
    )
    assert faithbench.summary_clauses(summary) == [
        "Alice was born in London",
        "Bob was born in Paris",
        "Carol was born in Rome.",
    ]
    listed = (
        "The collection includes paintings, silverware, and books, "
        "but the gallery was renovated."
    )
    assert faithbench.summary_clauses(listed) == [
        "The collection includes paintings, silverware, and books",
        "the gallery was renovated.",
    ]
    record = faithbench.FaithBenchRecord(
        id="independent-clauses",
        context="Alice was born in London. Bob was born in Paris. Carol was born in Rome.",
        summary=summary,
        label="faithful",
    )
    cfg = load_preset("lite")
    metrics = faithbench.evaluate_faithbench(
        [record], lambda claim, context: gate_a(claim, parent_for_context(context), cfg).passed
    )
    assert metrics.sentences == 3
    assert metrics.predicted_faithful == 1


def test_faithbench_mapping_drops_short_compound_split_fragments() -> None:
    summary = (
        "Francis I formed a long alliance with the Sultan, and Holy Roman "
        "Emperor. The road was closed, and diversions were set up via the "
        "A897 road."
    )
    assert faithbench.summary_clauses(summary) == [
        "Francis I formed a long alliance with the Sultan, and Holy Roman Emperor.",
        "The road was closed",
        "diversions were set up via the A897 road.",
    ]


def test_faithbench_mapping_drops_abbreviation_and_label_fragments() -> None:
    assert faithbench.summary_clauses("Tolkien and C.S.") == []
    assert (
        faithbench.summary_clauses(
            "Francis I (1494-1547): King of France from the House of Valois, "
            "known for wars against Charles V."
        )
        == []
    )
    kept = "The fighter was Chris Eubank Sr."
    assert faithbench.summary_clauses(kept) == [kept]
    kept_label = "The report includes: two names and three places."
    assert faithbench.summary_clauses(kept_label) == [kept_label]
    assert faithbench.summary_clauses("As of May 2017, Chris Eubank Jr.") == []
    modal = "The plan may change next year."
    assert faithbench.summary_clauses(modal) == [modal]


def test_faithbench_mapping_strips_boilerplate_and_keeps_meta() -> None:
    summary = (
        "Here is a concise summary of the passage:\n\n"
        'The film "Poseidon" grossed $10 million. '
        "The passage describes two different films. "
        "The information provided seems to be incorrect or misleading."
    )
    assert faithbench.summary_clauses(summary) == [
        'The film "Poseidon" grossed $10 million.',
        "two different films.",
        "The information provided seems to be incorrect or misleading.",
    ]


def test_faithbench_mapping_resolves_ordinals_and_splits_compounds() -> None:
    summary = (
        "Veeram is an Indian film title used for two different movies. "
        "The first is a 2014 Tamil action film directed by Siva, and the second "
        "is a 2016 epic historical drama directed by Jayaraj."
    )
    assert faithbench.summary_clauses(summary) == [
        "Veeram is an Indian film title used for two different movies.",
        "Veeram is a 2014 Tamil action film directed by Siva",
        "Veeram is a 2016 epic historical drama directed by Jayaraj.",
    ]

    titled = (
        'The passage describes two different films titled "Veeram" (Valour). '
        "The first one is a 2014 Indian Tamil action film directed by Siva."
    )
    assert faithbench.summary_clauses(titled) == [
        'two different films titled "Veeram" (Valour).',
        "Veeram is a 2014 Indian Tamil action film directed by Siva.",
    ]

    named = (
        "The passage describes two individuals named Tim Roth. "
        "The first, Timothy Simon Roth, born on May 14, 1961, is an actor."
    )
    assert faithbench.summary_clauses(named) == [
        "There are two individuals named Tim Roth.",
        "Timothy Simon Roth, born on May 14, 1961, is an actor.",
    ]

    generic = "The film is long. The first is a scene."
    assert faithbench.summary_clauses(generic) == [
        "The film is long.",
        "The first is a scene.",
    ]


def test_faithbench_mapping_keeps_discusses_notes_ordinals_and_long_clauses() -> None:
    assert faithbench.summary_clauses(
        "The passage discusses the loan of 21-year-old player."
    ) == ["the loan of 21-year-old player."]
    note = "Note: The passage provided does not mention French Montana."
    assert faithbench.summary_clauses(note) == [note]
    films = (
        'The passage describes two films titled "Home for the Holidays". '
        "The second film, a 1995 film, stars Holly Hunter."
    )
    assert faithbench.summary_clauses(films) == [
        'Two different films are titled "Home for the Holidays".',
        "Home for the Holidays, a 1995 film, stars Holly Hunter.",
    ]
    long_clause = (
        "The 2014 Man Booker Prize shortlist includes six novels: "
        + ", ".join(
            f"*A Very Long Novel Title Number {index}* by "
            f"Author With A Long Name {index}"
            for index in range(1, 8)
        )
        + "."
    )
    assert len(long_clause) > 320
    assert faithbench.summary_clauses(long_clause) == [long_clause]


def test_faithbench_preserves_factual_pronoun_subject() -> None:
    record = faithbench.FaithBenchRecord(
        id="pronoun",
        context="The package is large and heavy. It contains four books in total.",
        summary="The package is large. It contains five books.",
        label="unfaithful",
    )
    assert faithbench.summary_clauses(record.summary) == [
        "The package is large.",
        "It contains five books.",
    ]
    seen: list[str] = []

    def verify(claim: AtomicClaim, context: str) -> bool:
        seen.append(claim.point)
        return "five books" not in claim.point

    metrics = faithbench.evaluate_faithbench([record], verify)
    assert "It contains five books." in seen
    assert metrics.schema_invalid == 0
    assert metrics.true_negatives == 1


@pytest.mark.parametrize("kind", ["entities", "individuals", "people"])
def test_faithbench_preserves_named_entity_colon_details(kind: str) -> None:
    summary = f"Two {kind} named Atlas: one was founded in 1900."
    assert faithbench.summary_clauses(summary) == [summary]


@pytest.mark.parametrize("quantity", ["two", "three", "four", "multiple", "several"])
def test_faithbench_preserves_film_quantity(quantity: str) -> None:
    summary = f'The passage describes {quantity} films titled "Home".'
    assert faithbench.summary_clauses(summary) == [
        f'{quantity.capitalize()} different films are titled "Home".'
    ]


@pytest.mark.parametrize(
    "summary",
    [
        'Three films titled "Veeram" were released in 2020.',
        'Three films titled "Veeram" (Valour).',
        "Three films titled Veeram were released in 2020.",
    ],
)
def test_faithbench_preserves_film_title_details(summary: str) -> None:
    assert faithbench.summary_clauses(summary) == [summary]


@pytest.mark.parametrize("quantity", ["two", "three", "four", "multiple", "several"])
def test_faithbench_preserves_listed_entity_quantity(quantity: str) -> None:
    summary = f"{quantity.capitalize()} entities: Alpha, and Beta."
    assert faithbench.summary_clauses(summary) == [
        f"Alpha, and Beta are {quantity} entities."
    ]


def test_faithbench_scores_original_title_and_entity_counts() -> None:
    records = [
        faithbench.FaithBenchRecord(
            id="films",
            context='Two films titled "Veeram" were released in 2019.',
            summary='Three films titled "Veeram" were released in 2020.',
            label="unfaithful",
        ),
        faithbench.FaithBenchRecord(
            id="entities",
            context="Two entities, Alpha and Beta, are mentioned here.",
            summary="Three entities: Alpha, and Beta.",
            label="unfaithful",
        ),
    ]
    seen: list[str] = []

    def verify(claim: AtomicClaim, context: str) -> bool:
        seen.append(claim.point)
        return "three" not in claim.point.lower() and "2020" not in claim.point

    metrics = faithbench.evaluate_faithbench(records, verify)
    assert 'Three films titled "Veeram" were released in 2020.' in seen
    assert "Alpha, and Beta are three entities." in seen
    assert metrics.true_negatives == 2
    assert metrics.schema_invalid == 0


def test_faithbench_preserves_individual_trailing_assertion() -> None:
    summary = "Alice and Bob are two separate individuals born in 2100."
    assert faithbench.summary_clauses(summary) == [summary]
    assert faithbench.summary_clauses("Alice and Bob are two separate individuals.") == [
        "Alice and Bob are two individuals."
    ]


@pytest.mark.parametrize("qualifier", ["only in mice.", "except in emergencies."])
@pytest.mark.parametrize("separator", [",", ";"])
def test_faithbench_retains_overlong_claim_with_qualifier(
    qualifier: str, separator: str
) -> None:
    summary = "The treatment was effective " + "under controlled conditions " * 11
    summary += f"{separator} {qualifier}"
    assert len(summary) > 320
    assert faithbench.summary_clauses(summary) == [summary]
    record = faithbench.FaithBenchRecord(
        id="qualifier",
        context=summary,
        summary=summary,
        label="faithful",
    )
    metrics = faithbench.evaluate_faithbench([record], lambda *_: True)
    assert metrics.schema_invalid == 1
    assert metrics.unclassified == 1


def test_faithbench_splits_long_independent_clauses() -> None:
    first = "The study was conducted " + "in carefully controlled conditions " * 5
    second = "the results were reported " + "in a peer reviewed publication " * 5
    summary = f"{first.strip()}, {second.strip()}."
    assert len(summary) > 320
    assert faithbench.summary_clauses(summary) == [first.strip(), second.strip() + "."]


def test_faithbench_mapping_normalizes_tokenized_context() -> None:
    text = "`` Hourglass '' ( Valour ) grossed $ 181,674,817 ."
    assert faithbench.normalize_context(text) == (
        '"Hourglass" (Valour) grossed $181,674,817.'
    )
    assert faithbench.normalize_context(
        "The title in 2015.Defeat for the Blues at 99.5 percent."
    ) == "The title in 2015. Defeat for the Blues at 99.5 percent."


def test_faithbench_mapping_preserves_dotted_names_for_gate_a() -> None:
    context = "J.R.R. Tolkien wrote The Hobbit.Mr. Smith read it."
    assert faithbench.normalize_context(context) == (
        "J.R.R. Tolkien wrote The Hobbit. Mr. Smith read it."
    )
    record = faithbench.FaithBenchRecord(
        id="initials",
        context=context,
        summary="J.R.R. Tolkien wrote The Hobbit.",
        label="faithful",
    )
    cfg = load_preset("lite")
    metrics = faithbench.evaluate_faithbench(
        [record], lambda claim, text: gate_a(claim, parent_for_context(text), cfg).passed
    )
    assert metrics.classified == 1
    assert metrics.predicted_faithful == 1


def test_faithbench_schema_invalid_sentences_and_unclassified_records() -> None:
    records = [
        faithbench.FaithBenchRecord(
            id="mixed",
            context="A context sentence long enough to be a quote here.",
            summary="tiny. A valid summary sentence for this record.",
            label="faithful",
        ),
        faithbench.FaithBenchRecord(
            id="none",
            context="A context sentence long enough to be a quote here.",
            summary="tiny.",
            label="faithful",
        ),
    ]
    metrics = faithbench.evaluate_faithbench(records, lambda *_: True)

    assert metrics.records == 2
    assert metrics.classified == 1
    assert metrics.unclassified == 1
    assert metrics.schema_invalid == 2
    assert metrics.kappa == 1.0
    assert metrics.agreement == 1.0


def test_gate_a_latency_is_measured_with_fake_clock() -> None:
    ticks = iter(float(value) / 1000.0 for value in range(100, 200))
    cfg = load_preset("lite")

    metrics = latency.measure_gate_a_latency(cfg, repeats=3, clock=lambda: next(ticks))

    assert metrics.repeats == 3
    assert metrics.claims_per_batch == 4
    assert metrics.gate_a_p50_ms == pytest.approx(1.0)
    assert metrics.gate_a_p95_ms == pytest.approx(1.0)
    assert metrics.gate_a_p99_ms == pytest.approx(1.0)
    with pytest.raises(ValueError, match="positive"):
        latency.measure_gate_a_latency(cfg, repeats=0)


def test_real_gate_a_latency_path_runs_without_models() -> None:
    metrics = latency.measure_gate_a_latency(load_preset("lite"), repeats=2)
    assert metrics.gate_a_p99_ms > 0.0


def test_targets_assess_values_and_none_as_blocked() -> None:
    target_min = Target("recall", 0.8, 0.7, "min")
    assert target_min.assess({"recall": 0.85})["meets_target"] is True
    assert target_min.assess({"recall": 0.65})["blocked"] is True
    assert target_min.assess({"recall": None})["blocked"] is True
    target_max = Target("ms", 5.0, 20.0, "max")
    assert target_max.assess({"ms": 3.0})["meets_target"] is True
    assert target_max.assess({"ms": 21.0})["blocked"] is True
    checks, blocked = assess_targets(
        {"recall": 0.75}, (Target("recall", 0.8, 0.7, "min"),)
    )
    assert checks["recall"]["meets_target"] is False
    assert blocked is False


def test_format_report_prints_checks_and_hard_fail() -> None:
    checks, blocked = assess_targets(
        {"gate_a_p99_ms": 25.0}, (Target("gate_a_p99_ms", 5.0, 20.0, "max"),)
    )
    text = format_report(
        {
            "dataset": "latency",
            "gate_a_p99_ms": 25.0,
            "checks": checks,
            "hard_fail": blocked,
        }
    )
    assert "dataset: latency" in text
    assert "gate_a_p99_ms: 25.0000" in text
    assert "BLOCKED" in text
    assert "hard_fail: true" in text


def test_runner_latency_and_missing_dataset(tmp_path: Path) -> None:
    report = run_eval("latency", limit=2, seed=7)
    assert report["dataset"] == "latency"
    assert report["seed"] == 7
    assert report["claims_per_batch"] == 4
    assert isinstance(report["checks"], dict)

    with pytest.raises(PeiRagError, match="not found"):
        run_eval("ragtruth", data=tmp_path / "missing.jsonl")
    with pytest.raises(PeiRagError, match="does not use --data"):
        run_eval("latency", data=tmp_path / "unused.jsonl")
    with pytest.raises(PeiRagError, match="unknown dataset"):
        run_eval("unknown")


def test_runner_uses_supplied_verifier_and_sample(tmp_path: Path) -> None:
    path = tmp_path / "ragtruth.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(record)
            for record in [
                {
                    "id": f"doc{index}",
                    "context": (
                        "Bad claim is present here in context. "
                        "Good claim is present here."
                    ),
                    "spans": [
                        {
                            "text": "Bad claim is present here.",
                            "label": "hallucinated",
                        },
                        {
                            "text": "Good claim is present here.",
                            "label": "faithful",
                        },
                    ],
                }
                for index in range(3)
            ]
        ),
        encoding="utf-8",
    )

    report = run_eval(
        "ragtruth",
        data=path,
        limit=2,
        seed=42,
        verifier=lambda claim, *_: claim.point.startswith("Good"),
    )

    assert report["records"] == 2
    assert report["spans"] == 4
    assert report["hallucination_recall"] == 1.0
    assert report["true_claim_acceptance"] == 1.0
    assert report["hard_fail"] is False
    assert report["schema_invalid"] == 0


def test_claim_verifier_uses_gate_a_and_gate_b_without_critic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_preset("lite")
    context = "A context sentence that is long enough to be quoted."
    parent = parent_for_context(context)
    claim = claim_for(
        "A context sentence that is long.", context, parent.parent_id
    )
    assert claim is not None
    assert claim.interpretation == claim.point
    verify = build_claim_verifier(cfg)

    monkeypatch.setattr(
        nli_gate,
        "get_nli",
        lambda cfg: pytest.fail("Gate A should reject before loading NLI"),
    )
    assert verify(claim, "A different context sentence long enough.") is False

    monkeypatch.setattr(nli_gate, "get_nli", lambda cfg: object())
    monkeypatch.setattr(
        nli_gate,
        "score_claims",
        lambda claims, cfg: [
            GateBResult(
                claim_id=claim.claim_id,
                passed=True,
                entailment=0.95,
                neutral=0.04,
                contradiction=0.01,
                code="PASS",
                model_tag="fake",
            )
        ],
    )
    assert verify(claim, context) is True
