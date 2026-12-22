#!/usr/bin/env python3
"""Convert official RAGTruth and FaithBench files into the eval JSONL format.

RAGTruth (raw pair):
    python scripts/convert_benchmarks.py ragtruth \
        --responses response.jsonl --source-info source_info.jsonl \
        --output data/benchmarks/ragtruth.jsonl

RAGTruth (merged baseline JSONL):
    python scripts/convert_benchmarks.py ragtruth --input test.jsonl \
        --output data/benchmarks/ragtruth.jsonl

FaithBench (one or more release batch JSON files, or binarized JSONL):
    python scripts/convert_benchmarks.py faithbench \
        --input data_for_release/batch_*.json \
        --output data/benchmarks/faithbench.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from benchmarks.faithbench import FaithBenchRecord  # noqa: E402
from benchmarks.ragtruth import RAGTruthRecord  # noqa: E402

_SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")
        records.append(value)
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def _read_faithbench(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"{path}: no records")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return _read_jsonl(path)
    if isinstance(value, dict) and "samples" in value:
        samples = value["samples"]
        if not isinstance(samples, list):
            raise ValueError(f"{path}: 'samples' must be a list")
        return [sample for sample in samples if isinstance(sample, dict)]
    if isinstance(value, list):
        return [sample for sample in value if isinstance(sample, dict)]
    if isinstance(value, dict):
        return [value]
    raise ValueError(f"{path}: expected a JSON object, list, or JSONL")


def _source_text(source_info: object) -> str:
    if isinstance(source_info, str):
        return source_info
    if isinstance(source_info, dict):
        passages = source_info.get("passages")
        if isinstance(passages, str):
            return passages
        return json.dumps(source_info, ensure_ascii=False, sort_keys=True)
    raise ValueError("source_info must be a string or object")


def _source_question(record: Mapping[str, Any]) -> str:
    question = record.get("question")
    if isinstance(question, str) and question.strip():
        return question
    info = record.get("source_info")
    if isinstance(info, dict):
        nested = info.get("question")
        if isinstance(nested, str):
            return nested
    return ""


def _sentence_spans(
    response: str, labels: Sequence[Mapping[str, Any]]
) -> list[dict[str, object]]:
    intervals: list[tuple[int, int]] = []
    for label in labels:
        start, end = label.get("start"), label.get("end")
        if isinstance(start, int) and isinstance(end, int) and end > start:
            intervals.append((start, end))
    spans: list[dict[str, object]] = []
    start = 0
    ends = [match.end() for match in _SENTENCE_END.finditer(response)] + [len(response)]
    for raw_end in ends:
        raw = response[start:raw_end]
        text = raw.strip()
        if text:
            span_start = start + len(raw) - len(raw.lstrip())
            span_end = span_start + len(text)
            if not any(
                span_start < label_end and span_end > label_start
                for label_start, label_end in intervals
            ):
                spans.append(
                    {"text": text, "label": "faithful", "implicit_true": False}
                )
        start = raw_end
    return spans


def _ragtruth_record(record: Mapping[str, Any]) -> dict[str, object]:
    response = record.get("response")
    if not isinstance(response, str):
        raise ValueError("RAGTruth record has no response text")
    context = record.get("reference")
    if not isinstance(context, str) or not context.strip():
        context = _source_text(record.get("source_info"))
    labels = record.get("labels") or []
    if not isinstance(labels, list):
        raise ValueError("RAGTruth labels must be a list")
    label_items = [label for label in labels if isinstance(label, dict)]
    spans = _sentence_spans(response, label_items)
    for label in label_items:
        text = label.get("text")
        if not isinstance(text, str) or not text.strip():
            start, end = label.get("start"), label.get("end")
            if isinstance(start, int) and isinstance(end, int):
                text = response[start:end]
        if not isinstance(text, str) or not text.strip():
            continue
        implicit = bool(label.get("implicit_true", False))
        spans.append(
            {
                "text": text,
                "label": "faithful" if implicit else "hallucinated",
                "implicit_true": implicit,
            }
        )
    if not spans:
        raise ValueError("RAGTruth record produced no spans")
    record_id = record.get("id")
    if record_id is None or str(record_id) == "":
        raise ValueError("RAGTruth record has no id")
    converted = {
        "id": str(record_id),
        "context": context,
        "question": _source_question(record),
        "spans": spans,
    }
    return RAGTruthRecord.model_validate(converted).model_dump(mode="json")


def _ragtruth_merged(records: Iterable[Mapping[str, Any]]) -> list[dict[str, object]]:
    converted: list[dict[str, object]] = []
    for record in records:
        quality = record.get("quality")
        if quality is not None and quality != "good":
            continue
        converted.append(_ragtruth_record(record))
    return converted


def convert_ragtruth(
    *,
    responses: Path | None = None,
    source_info: Path | None = None,
    merged: Path | None = None,
    split: str = "test",
) -> list[dict[str, object]]:
    if merged is not None:
        records = _read_jsonl(merged)
        if split != "all":
            records = [
                record
                for record in records
                if "split" not in record or record["split"] == split
            ]
        return _ragtruth_merged(records)
    if responses is None or source_info is None:
        raise ValueError("ragtruth needs --input or both --responses and --source-info")
    sources = {
        str(record["source_id"]): record
        for record in _read_jsonl(source_info)
        if "source_id" in record
    }
    converted: list[dict[str, object]] = []
    for response in _read_jsonl(responses):
        if split != "all" and response.get("split") != split:
            continue
        source_id = str(response.get("source_id"))
        if source_id not in sources:
            raise ValueError(
                f"response {response.get('id')} references unknown source {source_id}"
            )
        merged_record = {**sources[source_id], **response}
        if merged_record.get("quality") not in (None, "good"):
            continue
        converted.append(_ragtruth_record(merged_record))
    return converted


def _faithbench_label(sample: Mapping[str, Any]) -> str:
    if "label" in sample:
        raw = sample["label"]
        if isinstance(raw, bool):
            return "faithful" if raw else "unfaithful"
        if isinstance(raw, int):
            return "faithful" if raw == 1 else "unfaithful"
        text = str(raw).strip().casefold()
        if text in {"faithful", "unfaithful"}:
            return text
        if text in {"1", "true"}:
            return "faithful"
        if text in {"0", "false"}:
            return "unfaithful"
    annotations = sample.get("annotations") or []
    labels: list[str] = []
    if isinstance(annotations, list):
        for annotation in annotations:
            if not isinstance(annotation, dict):
                continue
            raw_labels = annotation.get("label")
            if isinstance(raw_labels, list):
                labels.extend(str(item) for item in raw_labels)
            elif raw_labels is not None:
                labels.append(str(raw_labels))
    hallucinated = any(
        label.casefold().startswith("unwanted")
        or "questionable" in label.casefold()
        or "hallucinat" in label.casefold()
        for label in labels
    )
    return "unfaithful" if hallucinated else "faithful"


def _faithbench_record(
    sample: Mapping[str, Any], path: Path, index: int
) -> dict[str, object]:
    context = sample.get("source")
    if context is None:
        context = sample.get("context")
    if not isinstance(context, str) or not context.strip():
        raise ValueError(f"{path}: sample {index} has no source text")
    summary = sample.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError(f"{path}: sample {index} has no summary")
    raw_id = sample.get("id")
    if raw_id is None:
        raw_id = sample.get("sample_id")
    if raw_id is None:
        raw_id = f"{path.stem}-{index}"
    converted = {
        "id": str(raw_id),
        "context": context,
        "summary": summary,
        "label": _faithbench_label(sample),
    }
    return FaithBenchRecord.model_validate(converted).model_dump(mode="json")


def convert_faithbench(paths: Sequence[Path]) -> list[dict[str, object]]:
    converted: list[dict[str, object]] = []
    for path in paths:
        for index, sample in enumerate(_read_faithbench(path)):
            converted.append(_faithbench_record(sample, path, index))
    return converted


def write_jsonl(path: Path, records: Iterable[dict[str, object]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="dataset", required=True)
    ragtruth = subcommands.add_parser("ragtruth", help="convert RAGTruth files")
    ragtruth.add_argument("--responses", type=Path, help="official response.jsonl")
    ragtruth.add_argument("--source-info", type=Path, help="official source_info.jsonl")
    ragtruth.add_argument("--input", type=Path, help="merged baseline JSONL (test.jsonl)")
    ragtruth.add_argument(
        "--split", default="test", choices=("train", "test", "all"), help="raw split"
    )
    ragtruth.add_argument("--output", type=Path, required=True)
    faithbench = subcommands.add_parser("faithbench", help="convert FaithBench files")
    faithbench.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="release batch JSON files or binarized JSONL files",
    )
    faithbench.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.dataset == "ragtruth":
            if args.input is not None and (
                args.responses is not None or args.source_info is not None
            ):
                raise ValueError("use either --input or --responses/--source-info, not both")
            if args.input is None and (
                args.responses is None or args.source_info is None
            ):
                raise ValueError(
                    "ragtruth needs --input or both --responses and --source-info"
                )
            records = convert_ragtruth(
                responses=args.responses,
                source_info=args.source_info,
                merged=args.input,
                split=args.split,
            )
        else:
            records = convert_faithbench(args.input)
        count = write_jsonl(args.output, records)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {count} record(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
