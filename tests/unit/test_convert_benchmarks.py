"""Convert real RAGTruth and FaithBench files into eval JSONL."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "convert_benchmarks.py"


def _load_converter() -> ModuleType:
    spec = importlib.util.spec_from_file_location("convert_benchmarks", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["convert_benchmarks"] = module
    spec.loader.exec_module(module)
    return module


converter = _load_converter()


def _dump_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_converters_are_available_from_the_public_package(tmp_path: Path) -> None:
    import benchmarks

    source = tmp_path / "samples.jsonl"
    _dump_jsonl(
        source,
        [{"source": "Context one is present.", "summary": "Summary one.", "label": 1}],
    )
    records = benchmarks.convert_faithbench([source])
    output = tmp_path / "out" / "faithbench.jsonl"

    assert benchmarks.write_jsonl(output, records) == 1
    (record,) = _read_jsonl(output)
    assert record["label"] == "faithful"
    assert record["context"] == "Context one is present."


def test_ragtruth_raw_pair_converts_annotations_and_faithful_sentences(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    response = (
        "Revenue grew 21.5% in 2021 across every region. "
        "This invented claim is false in the source."
    )
    start = response.index("invented claim")
    end = response.index(" in the source")
    responses = tmp_path / "response.jsonl"
    _dump_jsonl(
        responses,
        [
            {
                "id": "r1",
                "source_id": "s1",
                "split": "test",
                "quality": "good",
                "labels": [
                    {
                        "start": start,
                        "end": end,
                        "text": "invented claim is false",
                        "label_type": "Evident Baseless Info",
                        "implicit_true": False,
                    },
                    {
                        "start": start,
                        "end": end,
                        "text": "invented claim is false",
                        "label_type": "Evident Baseless Info",
                        "implicit_true": True,
                    },
                ],
                "response": response,
            },
            {
                "id": "r2",
                "source_id": "s1",
                "split": "train",
                "quality": "good",
                "labels": [],
                "response": "Train record is filtered out.",
            },
            {
                "id": "r3",
                "source_id": "s1",
                "split": "test",
                "quality": "truncated",
                "labels": [],
                "response": "Truncated response is filtered out.",
            },
        ],
    )
    sources = tmp_path / "source_info.jsonl"
    _dump_jsonl(
        sources,
        [
            {
                "source_id": "s1",
                "task_type": "QA",
                "source": "MARCO",
                "source_info": {
                    "question": "How did revenue grow?",
                    "passages": "passage 1: Revenue grew 21% in 2021.",
                },
            }
        ],
    )
    output = tmp_path / "out" / "ragtruth.jsonl"

    code = converter.main(
        [
            "ragtruth",
            "--responses",
            str(responses),
            "--source-info",
            str(sources),
            "--output",
            str(output),
        ]
    )

    assert code == 0
    assert "wrote 1 record(s)" in capsys.readouterr().out
    (record,) = _read_jsonl(output)
    assert record["id"] == "r1"
    assert record["context"] == "passage 1: Revenue grew 21% in 2021."
    assert record["question"] == "How did revenue grow?"
    spans = record["spans"]
    assert isinstance(spans, list)
    assert {
        "text": "Revenue grew 21.5% in 2021 across every region.",
        "label": "faithful",
        "implicit_true": False,
    } in spans
    assert {
        "text": "invented claim is false",
        "label": "hallucinated",
        "implicit_true": False,
    } in spans
    assert {
        "text": "invented claim is false",
        "label": "faithful",
        "implicit_true": True,
    } in spans
    # The sentence overlapping an annotation is not emitted as a faithful span.
    assert not any(
        span["text"] == "This invented claim is false in the source."
        for span in spans
    )


def test_ragtruth_merged_jsonl_supports_split_all_and_reference(
    tmp_path: Path,
) -> None:
    merged = tmp_path / "test.jsonl"
    _dump_jsonl(
        merged,
        [
            {
                "id": "m1",
                "split": "train",
                "quality": "good",
                "reference": "Context has enough text for faithful quote matching.",
                "question": "What happened?",
                "labels": [
                    {
                        "text": "Missing claim span",
                        "implicit_true": False,
                    }
                ],
                "response": "A faithful sentence appears here.",
            }
        ],
    )
    output = tmp_path / "out.jsonl"

    assert (
        converter.main(
            ["ragtruth", "--input", str(merged), "--split", "all", "--output", str(output)]
        )
        == 0
    )
    (record,) = _read_jsonl(output)
    assert record["context"] == "Context has enough text for faithful quote matching."
    assert record["question"] == "What happened?"
    spans = record["spans"]
    assert isinstance(spans, list)
    assert any(span["label"] == "hallucinated" for span in spans)
    assert any(span["label"] == "faithful" for span in spans)

    output_test = tmp_path / "out-test.jsonl"
    assert (
        converter.main(
            ["ragtruth", "--input", str(merged), "--output", str(output_test)]
        )
        == 0
    )
    assert _read_jsonl(output_test) == []


def test_faithbench_raw_batches_and_binarized_jsonl(tmp_path: Path) -> None:
    batch = tmp_path / "batch_1.json"
    batch.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "sample_id": 0,
                        "source": "Poseidon grossed 181 million on a budget of 160 million.",
                        "summary": "Poseidon grossed 181 million with a budget of 160 million.",
                        "annotations": [],
                    },
                    {
                        "sample_id": 1,
                        "source": "The film was released in 2006.",
                        "summary": "The film was released in 2010.",
                        "annotations": [{"label": ["Unwanted", "Unwanted.Intrinsic"]}],
                    },
                    {
                        "sample_id": 2,
                        "source": "The film was released in 2006.",
                        "summary": "The film was released in 2006 by Warner.",
                        "annotations": [{"label": ["Benign"]}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    binarized = tmp_path / "binarized.jsonl"
    _dump_jsonl(
        binarized,
        [
            {"source": "Context one is present.", "summary": "Summary one.", "label": 1},
            {"source": "Context two is present.", "summary": "Summary two.", "label": 0},
        ],
    )
    output = tmp_path / "faithbench.jsonl"

    code = converter.main(
        [
            "faithbench",
            "--input",
            str(batch),
            str(binarized),
            "--output",
            str(output),
        ]
    )

    assert code == 0
    records = _read_jsonl(output)
    assert len(records) == 5
    assert records[0]["id"] == "0"
    assert records[0]["context"] == "Poseidon grossed 181 million on a budget of 160 million."
    assert records[0]["label"] == "faithful"
    assert records[1]["label"] == "unfaithful"
    assert records[2]["label"] == "faithful"
    assert records[3]["label"] == "faithful"
    assert records[3]["context"] == "Context one is present."
    assert records[4]["label"] == "unfaithful"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"samples": []}, "no records"),
        ({"samples": [1]}, "sample 0 must be a JSON object"),
        ([1], "sample 0 must be a JSON object"),
        (
            {
                "samples": [
                    {"source": "Context.", "summary": "Summary.", "label": "maybe"}
                ]
            },
            "unsupported label",
        ),
        (
            {
                "samples": [
                    {"source": "Context.", "summary": "Summary.", "label": 2}
                ]
            },
            "unsupported label",
        ),
        (
            {"samples": [{"source": "Context.", "summary": "Summary."}]},
            "missing label and annotations",
        ),
        (
            {
                "samples": [
                    {
                        "source": "Context.",
                        "summary": "Summary.",
                        "annotations": "bad",
                    }
                ]
            },
            "annotations must be a list",
        ),
        (
            {
                "samples": [
                    {
                        "source": "Context.",
                        "summary": "Summary.",
                        "annotations": ["bad"],
                    }
                ]
            },
            "annotation 0 must be an object",
        ),
        (
            {
                "samples": [
                    {
                        "source": "Context.",
                        "summary": "Summary.",
                        "annotations": [{}],
                    }
                ]
            },
            "annotation 0 has no label",
        ),
        (
            {
                "samples": [
                    {
                        "source": "Context.",
                        "summary": "Summary.",
                        "annotations": [{"label": [1]}],
                    }
                ]
            },
            "annotation 0 label items must be strings",
        ),
        (
            {
                "samples": [
                    {
                        "source": "Context.",
                        "summary": "Summary.",
                        "annotations": [{"label": 3}],
                    }
                ]
            },
            "annotation 0 label must be a string or list",
        ),
    ],
)
def test_converter_rejects_malformed_faithbench_input(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    payload: object,
    message: str,
) -> None:
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "out.jsonl"

    code = converter.main(
        ["faithbench", "--input", str(batch), "--output", str(output)]
    )

    assert code == 1
    assert message in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("responses", "sources", "message"),
    [
        (
            [{"split": "test", "source_id": "s1", "labels": ["bad"], "response": "Text."}],
            [{"source_id": "s1", "source_info": "Context."}],
            "RAGTruth record has no id",
        ),
        (
            [
                {
                    "id": "r1",
                    "split": "test",
                    "labels": [],
                    "response": "Text.",
                }
            ],
            [{"source_id": "s1", "source_info": "Context."}],
            "record 0 has no source_id",
        ),
        (
            [
                {
                    "id": "r1",
                    "split": "test",
                    "source_id": "s1",
                    "labels": ["bad"],
                    "response": "Text.",
                }
            ],
            [{"source_id": "s1", "source_info": "Context."}],
            "label 0 must be an object",
        ),
        (
            [
                {
                    "id": "r1",
                    "split": "test",
                    "source_id": "s1",
                    "labels": [{"text": "Text.", "implicit_true": "false"}],
                    "response": "Text.",
                }
            ],
            [{"source_id": "s1", "source_info": "Context."}],
            "implicit_true must be a boolean",
        ),
        (
            [
                {
                    "id": "r1",
                    "split": "test",
                    "source_id": "s1",
                    "labels": [{"start": "0", "end": 4}],
                    "response": "Text.",
                }
            ],
            [{"source_id": "s1", "source_info": "Context."}],
            "start and end must both be integers",
        ),
        (
            [
                {
                    "id": "r1",
                    "split": "test",
                    "source_id": "s1",
                    "labels": [{"start": 0, "end": 99}],
                    "response": "Text.",
                }
            ],
            [{"source_id": "s1", "source_info": "Context."}],
            "outside the response",
        ),
        (
            [
                {
                    "id": "r1",
                    "split": "test",
                    "source_id": "s1",
                    "labels": [],
                    "response": "Text.",
                }
            ],
            [{"source_info": "Context."}],
            "record 0 has no source_id",
        ),
        (
            [
                {
                    "id": "r1",
                    "split": "test",
                    "source_id": "s1",
                    "labels": [],
                    "response": "Text.",
                }
            ],
            [
                {"source_id": "s1", "source_info": "A."},
                {"source_id": "s1", "source_info": "B."},
            ],
            "duplicate source_id",
        ),
    ],
)
def test_converter_rejects_malformed_ragtruth_input(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    responses: list[dict[str, object]],
    sources: list[dict[str, object]],
    message: str,
) -> None:
    responses_path = tmp_path / "responses.jsonl"
    sources_path = tmp_path / "sources.jsonl"
    _dump_jsonl(responses_path, responses)
    _dump_jsonl(sources_path, sources)
    output = tmp_path / "out.jsonl"

    code = converter.main(
        [
            "ragtruth",
            "--split",
            "all",
            "--responses",
            str(responses_path),
            "--source-info",
            str(sources_path),
            "--output",
            str(output),
        ]
    )

    assert code == 1
    assert message in capsys.readouterr().err
    assert not output.exists()


def test_converter_reports_input_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert converter.main(["ragtruth", "--output", str(tmp_path / "x.jsonl")]) == 1
    assert "ragtruth needs" in capsys.readouterr().err

    missing = tmp_path / "missing.json"
    code = converter.main(
        ["faithbench", "--input", str(missing), "--output", str(tmp_path / "y.jsonl")]
    )
    assert code == 1
    assert "error:" in capsys.readouterr().err

    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n", encoding="utf-8")
    assert (
        converter.main(
            ["faithbench", "--input", str(bad), "--output", str(tmp_path / "z.jsonl")]
        )
        == 1
    )
    assert "invalid JSON" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        converter.main(["ragtruth", "--responses", str(missing)])
    assert exc.value.code == 2
