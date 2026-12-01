"""Diagnostic metrics exclude both sides' singletons; official scoring requires the supplied Perl scorer."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
from numbers import Integral
from pathlib import Path
import re
import subprocess
from urllib.parse import quote

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import Document


_METRICS = ("muc", "b3", "ceafe")


def _clusters(clusters, *, label: str, node_count: int | None = None):
    """Validate before dropping singletons, so malformed partitions cannot hide."""
    if clusters is None or isinstance(clusters, (str, bytes)):
        raise ValueError(f"{label}: expected a sequence of nonempty clusters")
    result, seen = [], set()
    try:
        iterator = iter(clusters)
    except TypeError as exc:
        raise ValueError(f"{label}: expected an iterable of clusters") from exc
    for cluster in iterator:
        if isinstance(cluster, (str, bytes)):
            raise ValueError(f"{label}: each cluster must be a sequence of mentions")
        try:
            members = tuple(cluster)
        except TypeError as exc:
            raise ValueError(f"{label}: each cluster must be iterable") from exc
        if not members:
            raise ValueError(f"{label}: empty clusters are not allowed")
        for mention in members:
            if not isinstance(mention, Hashable):
                raise ValueError(f"{label}: mention IDs must be hashable")
            if node_count is not None and (
                isinstance(mention, bool)
                or not isinstance(mention, Integral)
                or not 0 <= mention < node_count
            ):
                raise ValueError(f"{label}: invalid graph node index {mention!r}")
            if mention in seen:
                raise ValueError(f"{label}: duplicate cluster membership for {mention!r}")
            seen.add(mention)
        if len(members) > 1:
            result.append(frozenset(members))
    return result


def _membership(clusters):
    return {mention: index for index, cluster in enumerate(clusters) for mention in cluster}


def _muc(clusters, other_membership):
    numerator = denominator = 0
    for cluster in clusters:
        partitions = {other_membership[m] for m in cluster if m in other_membership}
        missing = sum(m not in other_membership for m in cluster)
        numerator += len(cluster) - len(partitions) - missing
        denominator += len(cluster) - 1
    return numerator, denominator


def _b3(clusters, other_membership):
    numerator, denominator = 0.0, 0
    for cluster in clusters:
        overlaps = Counter(other_membership[m] for m in cluster if m in other_membership)
        numerator += sum(size * size for size in overlaps.values()) / len(cluster)
        denominator += len(cluster)
    return numerator, denominator


def _ceafe(predicted, gold):
    similarity = 0.0
    if predicted and gold:
        scores = np.array([
            [2.0 * len(g & p) / (len(g) + len(p)) for p in predicted]
            for g in gold
        ], dtype=np.float64)
        rows, columns = linear_sum_assignment(-scores)
        similarity = float(scores[rows, columns].sum())
    return similarity, len(predicted), similarity, len(gold)


@dataclass
class _Counts:
    precision_numerator: float = 0.0
    precision_denominator: float = 0.0
    recall_numerator: float = 0.0
    recall_denominator: float = 0.0

    def add(self, pn, pd, rn, rd):
        self.precision_numerator += pn
        self.precision_denominator += pd
        self.recall_numerator += rn
        self.recall_denominator += rd

    def compute(self):
        precision = self.precision_numerator / self.precision_denominator if self.precision_denominator else 0.0
        recall = self.recall_numerator / self.recall_denominator if self.recall_denominator else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"precision": 100 * precision, "recall": 100 * recall, "f1": 100 * f1}


class CorefEvaluator:
    """Aggregate per-document counts before computing percentages; zero denominators produce zero."""

    def __init__(self):
        self._counts = {name: _Counts() for name in _METRICS}

    def update(self, predicted_clusters, gold_clusters):
        predicted = _clusters(predicted_clusters, label="prediction")
        gold = _clusters(gold_clusters, label="gold")
        predicted_membership, gold_membership = _membership(predicted), _membership(gold)
        # Compute everything before mutation; an invalid update cannot partially count.
        counts = {
            "muc": (*_muc(predicted, gold_membership), *_muc(gold, predicted_membership)),
            "b3": (*_b3(predicted, gold_membership), *_b3(gold, predicted_membership)),
            "ceafe": _ceafe(predicted, gold),
        }
        for name, values in counts.items():
            self._counts[name].add(*values)

    def compute(self) -> dict:
        result = {name: counts.compute() for name, counts in self._counts.items()}
        result["average_f1"] = sum(result[name]["f1"] for name in _METRICS) / 3
        result["evaluator"] = "local-diagnostic"
        return result


def _field(value: str) -> str:
    """Percent-encode IDs without whitespace, delimiters, or lossy replacement."""
    return quote(value, safe="/._-:")


def write_conll(
    documents: Iterable[Document],
    predictions: Mapping[str, Sequence[Sequence[int]]] | None,
    path: str | Path,
) -> Path:
    """Write all fixed graph nodes as 12-column CoNLL rows; missing prediction keys mean no links."""
    documents = list(documents)
    doc_ids = [doc.doc_id for doc in documents]
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("CoNLL documents must have unique doc_id values")
    if predictions is not None:
        if not isinstance(predictions, Mapping):
            raise ValueError("predictions must map doc_id to clusters, or be None for gold")
        extra = set(predictions) - set(doc_ids)
        if extra:
            raise ValueError(f"Predictions contain unknown document IDs: {sorted(extra, key=str)!r}")
    lines = []
    for doc in documents:
        clusters = doc.gold_clusters if predictions is None else predictions.get(doc.doc_id, [])
        if clusters is None:
            raise ValueError(f"{doc.doc_id}: gold AMR clusters are not annotated")
        retained = _clusters(clusters, label=doc.doc_id, node_count=len(doc.node_ids))
        # Canonical ordering makes cluster numbering independent of decoder order.
        retained = sorted((sorted(c) for c in retained), key=lambda c: tuple(c))
        labels = {node: f"({cluster_id})" for cluster_id, c in enumerate(retained, 1) for node in c}
        doc_key = _field(doc.doc_id)
        lines.append(f"#begin document ({doc_key}); part 000")
        previous_sentence, position = None, 0
        for index, node_id in enumerate(doc.node_ids):
            sentence = doc.node_sentence_ids[index]
            if sentence != previous_sentence:
                if previous_sentence is not None:
                    lines.append("")
                previous_sentence, position = sentence, 0
            fields = [
                doc_key, "0", str(position), _field(node_id), "NN", "*",
                "-", "-", "-", _field(doc.speakers[index]), "*", labels.get(index, "-"),
            ]
            lines.append("\t".join(fields))
            position += 1
        lines.extend(["", "#end document", ""])
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


_PERCENTAGE = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*%"


def _parse_coreference(output: str, metric: str) -> dict:
    # Some scorer versions print per-document lines before the final corpus summary.
    lines = [line for line in output.splitlines() if re.match(r"^\s*Coreference\s*:", line, re.I)]
    if not lines:
        raise RuntimeError(f"Official scorer returned no Coreference summary for {metric}")
    result = {}
    for field, name in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")):
        match = re.search(rf"\b{field}\s*:\s*(?:\([^)]*\)\s*)?{_PERCENTAGE}", lines[-1], re.I)
        if match is None:
            raise RuntimeError(f"Official scorer has malformed {metric} {field}: {lines[-1]!r}")
        value = float(match.group(1))
        if not math.isfinite(value) or not 0 <= value <= 100:
            raise RuntimeError(f"Official scorer has out-of-range {metric} {field}: {value}")
        result[name] = value
    return result


def official_score(gold_path: str | Path, pred_path: str | Path, scorer_path: str | Path) -> dict:
    """Run a supplied Perl scorer; its SHA256 identifies the file but does not authenticate its origin."""
    gold, prediction, scorer = (Path(p).resolve() for p in (gold_path, pred_path, scorer_path))
    for label, candidate in (("gold CoNLL", gold), ("predicted CoNLL", prediction), ("official Perl scorer", scorer)):
        if not candidate.is_file():
            raise FileNotFoundError(f"Missing {label} file: {candidate}")
    digest = hashlib.sha256(scorer.read_bytes()).hexdigest()
    result = {}
    for name, scorer_metric in (("muc", "muc"), ("b3", "bcub"), ("ceafe", "ceafe")):
        command = ["perl", str(scorer), scorer_metric, str(gold), str(prediction), "none"]
        try:
            process = subprocess.run(
                command, shell=False, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=120, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Official scorer timed out for {scorer_metric} after 120 seconds") from exc
        except OSError as exc:
            raise RuntimeError(f"Cannot run the official scorer; ensure Perl is installed and executable: {exc}") from exc
        if process.returncode:
            detail = (process.stderr or process.stdout or "no diagnostic output").strip()
            raise RuntimeError(f"Official scorer failed for {scorer_metric} (exit {process.returncode}): {detail[:4000]}")
        result[name] = _parse_coreference(process.stdout, scorer_metric)
    result["average_f1"] = sum(result[name]["f1"] for name in _METRICS) / 3
    result["evaluator"] = "official"
    result["scorer_sha256"] = digest
    return result
