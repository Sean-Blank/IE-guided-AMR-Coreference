import hashlib
import subprocess
from types import SimpleNamespace

import pytest

from damr.data import Document
from damr.evaluation import CorefEvaluator, official_score, write_conll


def _evaluate(predicted, gold):
    evaluator = CorefEvaluator()
    evaluator.update(predicted, gold)
    result = evaluator.compute()
    assert result["evaluator"] == "local-diagnostic"
    assert result["average_f1"] == pytest.approx(sum(result[m]["f1"] for m in ("muc", "b3", "ceafe")) / 3)
    return result


def _assert_metric(result, name, precision, recall, f1):
    assert result[name] == pytest.approx({"precision": precision * 100, "recall": recall * 100, "f1": f1 * 100})


def test_perfect_and_order_independent():
    result = _evaluate([[4, 2, 3], [1, 0]], [[0, 1], [2, 3, 4]])
    for metric in ("muc", "b3", "ceafe"):
        _assert_metric(result, metric, 1, 1, 1)


@pytest.mark.parametrize("predicted,gold", [([], []), ([], [[0, 1]]), ([[0, 1]], []), ([[0]], [[0]]), ([[0]], [[1]])])
def test_empty_and_singleton_only(predicted, gold):
    result = _evaluate(predicted, gold)
    for metric in ("muc", "b3", "ceafe"):
        _assert_metric(result, metric, 0, 0, 0)


def test_no_documents_is_zero():
    assert CorefEvaluator().compute()["average_f1"] == 0


def test_split_hand_calculated():
    result = _evaluate([[0, 1], [2, 3]], [[0, 1, 2, 3]])
    _assert_metric(result, "muc", 1, 2 / 3, 4 / 5)
    _assert_metric(result, "b3", 1, 1 / 2, 2 / 3)
    _assert_metric(result, "ceafe", 1 / 3, 2 / 3, 4 / 9)


def test_merge_hand_calculated():
    result = _evaluate([[0, 1, 2, 3]], [[0, 1], [2, 3]])
    _assert_metric(result, "muc", 2 / 3, 1, 4 / 5)
    _assert_metric(result, "b3", 1 / 2, 1, 2 / 3)
    _assert_metric(result, "ceafe", 2 / 3, 1 / 3, 4 / 9)


def test_missing_mention_penalized_without_filtering_gold():
    result = _evaluate([[0, 1]], [[0, 1, 2]])
    _assert_metric(result, "muc", 1, 1 / 2, 2 / 3)
    _assert_metric(result, "b3", 1, 4 / 9, 8 / 13)
    _assert_metric(result, "ceafe", 4 / 5, 4 / 5, 4 / 5)


def test_spurious_mention_penalized():
    result = _evaluate([[0, 1, 99]], [[0, 1]])
    _assert_metric(result, "muc", 1 / 2, 1, 2 / 3)
    _assert_metric(result, "b3", 4 / 9, 1, 8 / 13)
    _assert_metric(result, "ceafe", 4 / 5, 4 / 5, 4 / 5)


def test_missing_whole_gold_cluster_still_in_denominators():
    result = _evaluate([[0, 1]], [[0, 1], [2, 3]])
    for metric in ("muc", "b3", "ceafe"):
        _assert_metric(result, metric, 1, 1 / 2, 2 / 3)


def test_disjoint_mentions_score_zero():
    result = _evaluate([[5, 6]], [[0, 1]])
    assert result["average_f1"] == 0


def test_singletons_dropped_on_both_sides_before_any_metric():
    assert _evaluate([[0, 1], [2], [9]], [[0, 1, 2], [8]]) == _evaluate([[0, 1]], [[0, 1, 2]])
    assert _evaluate([[0, 1, 2], [9]], [[0, 1], [2], [8]]) == _evaluate([[0, 1, 2]], [[0, 1]])
    assert _evaluate([[0, 1], [4]], [[0, 1], [5]])["average_f1"] == 100


def test_corpus_aggregation_is_counts_not_document_f1_average():
    evaluator = CorefEvaluator()
    evaluator.update([[0, 1]], [[0, 1]])
    evaluator.update([], [[0, 1, 2, 3]])
    result = evaluator.compute()
    _assert_metric(result, "muc", 1, 1 / 4, 2 / 5)
    _assert_metric(result, "b3", 1, 1 / 3, 1 / 2)
    _assert_metric(result, "ceafe", 1, 1 / 2, 2 / 3)
    assert result["average_f1"] != 50
    assert evaluator.compute() == result


def test_reused_node_ids_do_not_match_across_documents():
    evaluator = CorefEvaluator()
    evaluator.update([], [[0, 1]])
    evaluator.update([[0, 1]], [])
    assert evaluator.compute()["average_f1"] == 0


def test_ceafe_uses_optimal_one_to_one_assignment():
    # Overlaps [[2, 2], [2, 0]] require off-diagonal matching rather than greedy assignment.
    result = _evaluate([[0, 1, 4, 5], [2, 3]], [[0, 1, 2, 3], [4, 5]])
    _assert_metric(result, "ceafe", 2 / 3, 2 / 3, 2 / 3)


@pytest.mark.parametrize("clusters", [[[0, 0]], [[0], [0, 1]], [[0], [0]], [[]], [[[0], [1]]]])
@pytest.mark.parametrize("side", ["gold", "prediction"])
def test_bad_membership_is_rejected_before_accumulating(clusters, side):
    evaluator = CorefEvaluator()
    evaluator.update([[0, 1]], [[0, 1]])
    before = evaluator.compute()
    with pytest.raises(ValueError):
        evaluator.update(clusters if side == "prediction" else [], clusters if side == "gold" else [])
    assert evaluator.compute() == before


def _document(doc_id="sample", clusters=()):
    raw = {"format": "damr-1", "doc_id": doc_id, "source_doc_id": doc_id, "corpus": "synthetic",
           "split": "test", "synthetic": True, "sentences": []}
    for sid in range(2):
        raw["sentences"].append({
            "id": f"s{sid}", "tokens": ["First", "second"], "speaker": "a speaker",
            "nodes": [{"id": f"n{sid * 2 + i}", "concept": "person", "align": [i], "type": "ent"} for i in range(2)],
            "root": f"n{sid * 2}", "edges": [],
        })
    if clusters is not None:
        raw["amr_clusters"] = [[f"n{i}" for i in cluster] for cluster in clusters]
    return Document.from_dict(raw)


def _rows(path):
    return [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]


def test_conll_full_inventory_twelve_columns_and_empty_documents(tmp_path):
    documents = [_document("first", [[0, 2]]), _document("no-links"), _document("missing-prediction", [[1, 3]])]
    path = tmp_path / "predicted.conll"
    write_conll(documents, {"first": [[2, 0]], "no-links": []}, path)
    rows = _rows(path)
    assert len(rows) == 12
    assert all(len(row) == 12 for row in rows)
    assert [row[2] for row in rows] == ["0", "1", "0", "1"] * 3
    assert [row[3] for row in rows] == ["n0", "n1", "n2", "n3"] * 3
    assert [row[-1] for row in rows[:4]] == ["(1)", "-", "(1)", "-"]
    assert all(row[-1] == "-" for row in rows[4:])
    text = path.read_text(encoding="utf-8")
    assert text.count("#begin document") == text.count("#end document") == 3
    assert "a%20speaker" in text


def test_conll_gold_inventory_is_independent_of_predictions(tmp_path):
    document = _document(clusters=[[0, 1, 2], [3]])
    gold, prediction = tmp_path / "gold.conll", tmp_path / "prediction.conll"
    write_conll([document], None, gold)
    write_conll([document], {document.doc_id: [[0, 1], [3]]}, prediction)
    gold_rows, pred_rows = _rows(gold), _rows(prediction)
    assert [row[:-1] for row in gold_rows] == [row[:-1] for row in pred_rows]
    assert [row[-1] for row in gold_rows] == ["(1)", "(1)", "(1)", "-"]
    assert [row[-1] for row in pred_rows] == ["(1)", "(1)", "-", "-"]


def test_conll_is_deterministic_under_cluster_order_and_escapes_ids(tmp_path):
    document = _document("unsafe doc);\n#end document")
    a, b = tmp_path / "a.conll", tmp_path / "b.conll"
    write_conll([document], {document.doc_id: [[2, 3], [0, 1]]}, a)
    write_conll([document], {document.doc_id: [[1, 0], [3, 2]]}, b)
    assert a.read_bytes() == b.read_bytes()
    assert a.read_text().count("#end document") == 1
    assert "%0A%23end%20document" in a.read_text()
    assert all(len(row) == 12 for row in _rows(a))


@pytest.mark.parametrize("predicted", [[[0, 4]], [[-1]], [[True]], [[0], [0]], [[]]])
def test_conll_rejects_invalid_indices_even_in_singletons(tmp_path, predicted):
    with pytest.raises(ValueError):
        write_conll([_document()], {"sample": predicted}, tmp_path / "out.conll")


def test_conll_rejects_unknown_or_duplicate_documents_and_missing_gold(tmp_path):
    with pytest.raises(ValueError, match="unknown document"):
        write_conll([_document()], {"unknown": []}, tmp_path / "out.conll")
    with pytest.raises(ValueError, match="unique"):
        write_conll([_document(), _document()], {}, tmp_path / "out.conll")
    with pytest.raises(ValueError, match="annotated"):
        write_conll([_document(clusters=None)], None, tmp_path / "out.conll")


def _scorer_files(tmp_path):
    paths = [tmp_path / "gold file.conll", tmp_path / "pred file;literal.conll", tmp_path / "scorer script;literal.pl"]
    for path in paths:
        path.write_text("test stub, never executed\n", encoding="utf-8")
    return paths


def test_official_scorer_uses_safe_argv_and_coreference_not_mention_scores(tmp_path, monkeypatch):
    gold, predicted, scorer = _scorer_files(tmp_path)
    requested = []
    values = {"muc": (80.0, 60.0, 68.5714), "bcub": (50.0, 75.0, 60.0), "ceafe": (40.0, 40.0, 40.0)}

    def run(argv, **kwargs):
        requested.append(argv[2])
        assert argv == ["perl", str(scorer.resolve()), argv[2], str(gold.resolve()), str(predicted.resolve()), "none"]
        assert kwargs["shell"] is False
        assert kwargs["timeout"] == 120
        precision, recall, f1 = values[argv[2]]
        stdout = ("Identification of Mentions: Recall: 100% Precision: 100% F1: 100%\n"
                  "Coreference: Recall: 1% Precision: 1% F1: 1%\n"
                  f"Coreference: Recall: (3 / 4) {recall}% Precision: (4 / 5) {precision}% F1: {f1}%\n")
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr("damr.evaluation.subprocess.run", run)
    result = official_score(gold, predicted, scorer)
    assert requested == ["muc", "bcub", "ceafe"]
    for name, argument in (("muc", "muc"), ("b3", "bcub"), ("ceafe", "ceafe")):
        p, r, f = values[argument]
        assert result[name] == {"precision": p, "recall": r, "f1": f}
    assert result["average_f1"] == pytest.approx((68.5714 + 60 + 40) / 3)
    assert result["evaluator"] == "official"
    assert result["scorer_sha256"] == hashlib.sha256(scorer.read_bytes()).hexdigest()


@pytest.mark.parametrize("stdout", ["Identification of Mentions: Recall: 100% Precision: 100% F1: 100%",
                                     "Coreference: Recall: 10% Precision: 10%",
                                     "Coreference: Recall: 101% Precision: 10% F1: 10%",
                                     "Coreference: Recall: NaN% Precision: 10% F1: 10%"])
def test_official_malformed_or_non_coreference_output_is_error(tmp_path, monkeypatch, stdout):
    paths = _scorer_files(tmp_path)
    monkeypatch.setattr("damr.evaluation.subprocess.run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=stdout, stderr=""))
    with pytest.raises(RuntimeError, match="Official"):
        official_score(*paths)


@pytest.mark.parametrize("failure", [FileNotFoundError("perl"), subprocess.TimeoutExpired("perl", 120), OSError("cannot launch")])
def test_official_launch_failures_are_explicit(tmp_path, monkeypatch, failure):
    paths = _scorer_files(tmp_path)

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr("damr.evaluation.subprocess.run", fail)
    with pytest.raises(RuntimeError):
        official_score(*paths)


def test_official_nonzero_exit_is_error(tmp_path, monkeypatch):
    paths = _scorer_files(tmp_path)
    monkeypatch.setattr("damr.evaluation.subprocess.run", lambda *a, **k: SimpleNamespace(returncode=2, stdout="", stderr="bad CoNLL"))
    with pytest.raises(RuntimeError, match="exit.*2.*bad CoNLL"):
        official_score(*paths)


def test_official_missing_scorer_is_error(tmp_path):
    gold, predicted, _ = _scorer_files(tmp_path)
    with pytest.raises(FileNotFoundError, match="Perl scorer"):
        official_score(gold, predicted, tmp_path / "not installed.pl")
