from copy import deepcopy

import pytest

from damr.config import ModelConfig
from damr.data import Document, Vocabulary, check_disjoint, check_training_split, project_teacher, structural_edges


def sample():
    return {"format": "damr-1", "doc_id": "x", "source_doc_id": "x", "corpus": "synthetic", "split": "train", "synthetic": True,
            "sentences": [
                {"id": "s1", "tokens": ["A", "waited"], "root": "s1/w", "nodes": [
                    {"id": "s1/w", "concept": "wait-01", "align": [1], "type": "ver"},
                    {"id": "s1/a", "concept": "person", "align": [0], "type": "ent"}], "edges": [["s1/w", ":ARG0", "s1/a"]]},
                {"id": "s2", "tokens": ["They", "paused"], "root": "s2/p", "nodes": [
                    {"id": "s2/p", "concept": "pause-01", "align": [1], "type": "ver"},
                    {"id": "s2/t", "concept": "they", "align": [0], "type": "ent"}], "edges": [["s2/p", ":ARG0", "s2/t"]]}],
            "amr_clusters": [["s1/a", "s2/t"]],
            "teacher": {"mentions": [{"id": "m1", "sentence_id": "s1", "start": 0, "end": 1, "kind": "entity"},
                                     {"id": "m2", "sentence_id": "s2", "start": 0, "end": 1, "kind": "entity"}],
                        "clusters": {"entity": [["m1", "m2"]], "event": []}}}


def test_offsets_and_separate_projection_channels():
    doc = Document.from_dict(sample())
    assert doc.node_alignments == [[1], [0], [3], [2]]
    assert doc.teacher_mentions[1].start == 2
    assert project_teacher(doc) == {"entity": {(1, 3)}, "event": set()}
    assert structural_edges(doc) == {(0, 1), (0, 2), (2, 3)}
    assert structural_edges(doc, False) == {(0, 1), (2, 3)}


def test_many_to_many_projection_unions_alignment():
    raw = sample()
    raw["sentences"][0]["nodes"][0]["align"] = [0, 1]
    doc = Document.from_dict(raw)
    assert project_teacher(doc)["entity"] == {(0, 3), (1, 3)}


def test_missing_teacher_is_not_empty_teacher():
    raw = sample()
    raw.pop("teacher")
    with pytest.raises(ValueError, match="teacher predictions"):
        project_teacher(Document.from_dict(raw))
    raw["teacher"] = {"mentions": [], "clusters": {"entity": [], "event": []}}
    assert project_teacher(Document.from_dict(raw)) == {"entity": set(), "event": set()}


@pytest.mark.parametrize("mutate", [
    lambda r: r["sentences"][0]["nodes"][0].update(align=[-1]),
    lambda r: r["sentences"][0]["nodes"][0].update(align=[2]),
    lambda r: r["sentences"][0]["nodes"][0].update(align=[True]),
    lambda r: r["sentences"][0]["nodes"][0].update(type="event"),
    lambda r: r["sentences"][0].update(root="missing"),
    lambda r: r["sentences"][0]["edges"].append(["s1/w", ":ARG1", "s2/t"]),
    lambda r: r["amr_clusters"].append(["s1/a"]),
    lambda r: r["teacher"]["mentions"][0].update(end=3),
    lambda r: r["teacher"]["mentions"][0].update(text="Wrong"),
    lambda r: r["teacher"]["mentions"][0].update(kind="event"),
])
def test_invalid_annotation_rejected(mutate):
    raw = sample()
    mutate(raw)
    with pytest.raises(ValueError):
        Document.from_dict(raw)


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("metadata", [False, True])
def test_implicit_type_cannot_duplicate_an_explicit_role(inverse, metadata):
    raw = sample()
    node = raw["sentences"][0]["nodes"][0]
    node["type"] = "ver0"
    if metadata:
        node["implicit_role"] = {"parent": node["id"], "role": "ARG0"}
    if inverse:
        raw["sentences"][0]["edges"] = [["s1/a", ":ARG0-of", "s1/w"]]
    with pytest.raises(ValueError, match="duplicate an explicit"):
        Document.from_dict(raw)


def test_lp_cannot_be_training_even_if_relabelled():
    raw = sample()
    raw["corpus"] = "LP"
    with pytest.raises(ValueError, match="held-out"):
        check_training_split([Document.from_dict(raw)], "train")


def test_disjoint_checks_identity_and_text():
    first = Document.from_dict(sample())
    raw = deepcopy(first.raw)
    raw.update(doc_id="renamed", source_doc_id="renamed", split="test")
    second = Document.from_dict(raw)
    with pytest.raises(ValueError, match="leakage"):
        check_disjoint([first], [second])


def test_vocab_never_includes_unseen_heldout_words():
    vocab = Vocabulary.build([Document.from_dict(sample())])
    assert "unseen-heldout" not in vocab.tokens
    assert vocab.concepts["<unk>"] == 1
    assert Vocabulary.from_dict(vocab.to_dict()) == vocab


def test_config_rejects_unknown_fields_and_invalid_attention():
    with pytest.raises(TypeError):
        ModelConfig(unknown=True)
    with pytest.raises(ValueError):
        ModelConfig(hidden_dim=17, gat_heads=4)
