from copy import deepcopy
import json

import pytest

from damr.data import Document
from damr.document_graph import merge_document


def _raw():
    return {
        "format": "damr-1", "doc_id": "synthetic-graph", "source_doc_id": "synthetic-graph",
        "corpus": "synthetic", "split": "test", "synthetic": True,
        "sentences": [
            {"id": "s0", "tokens": ["He", "sees", "something"], "speaker": "narrator",
             "root": "see",
             "nodes": [{"id": "he", "concept": "he", "type": "ent", "align": [0], "variable": "h"},
                       {"id": "see", "concept": "see-01", "type": "ver", "align": [1], "variable": "s"},
                       {"id": "thing", "concept": "thing", "type": "ent", "align": [2], "variable": "o"}],
             "edges": [["see", ":ARG0", "he"], ["see", ":ARG1", "thing"]],
             "attributes": [["see", ":polarity", "-"]],
             "penman": "(s / see-01 :polarity - :ARG0 (h / he) :ARG1 (o / thing))"},
            {"id": "s1", "tokens": ["The", "prince", "smiles"], "speaker": "narrator",
             "root": "smile",
             "nodes": [{"id": "prince", "concept": "prince", "type": "ent", "align": [1], "variable": "p"},
                       {"id": "smile", "concept": "smile-01", "type": "ver", "align": [2], "variable": "s"},
                       {"id": "name", "concept": "name", "type": "func", "align": [], "variable": "n"}],
             "edges": [["smile", ":ARG0", "prince"], ["prince", ":name", "name"]],
             "attributes": [["name", ":op1", '"Little"'], ["name", ":op2", '"Prince"'],
                            ["prince", ":wiki", '"The_Little_Prince"']],
             "penman": '(s / smile-01 :ARG0 (p / prince :name (n / name :op1 "Little" :op2 "Prince") :wiki "The_Little_Prince"))'},
        ],
        "amr_clusters": [["he", "prince"]],
    }


def _doc(raw=None):
    return Document.from_dict(_raw() if raw is None else raw)


_TYPES = [1, 2, 1, 1, 2, 0]


def test_merge_prefers_nonpronoun_and_redirects_roles_preserving_attributes():
    doc = _doc()
    original = deepcopy(doc.raw)
    merged = merge_document(doc, [[0, 3]], _TYPES)
    assert len(merged["nodes"]) == 5
    node = next(node for node in merged["nodes"] if node["id"] == "prince")
    assert node["concept"] == "prince"
    assert node["aliases"] == ["he", "prince"]
    assert node["concept_aliases"] == ["he", "prince"]
    assert node["document_alignments"] == [0, 4]
    assert [p["sentence_id"] for p in node["sources"]] == ["s0", "s1"]
    assert ["see", ":ARG0", "prince"] in merged["edges"]
    assert ["see", ":ARG1", "thing"] in merged["edges"]
    assert ["smile", ":ARG0", "prince"] in merged["edges"]
    assert ["prince", ":name", "name"] in merged["edges"]
    assert ["name", ":op1", '"Little"'] in merged["attributes"]
    assert ["see", ":polarity", "-"] in merged["attributes"]
    assert merged["roots"] == ["see", "smile"]
    assert merged["node_map"]["he"] == "prince"
    assert merged["source_sentences"][0]["penman"] == original["sentences"][0]["penman"]
    assert doc.raw == original
    json.dumps(merged, allow_nan=False)
    assert "generated_text" not in merged


def test_predicted_types_not_gold_types_or_clusters_control_merging():
    raw = _raw()
    expected = merge_document(_doc(raw), [[0, 1, 3]], [1, 5, 1, 1, 2, 0])
    raw["amr_clusters"] = []
    for sentence in raw["sentences"]:
        for node in sentence["nodes"]:
            node["type"] = "func"
    actual = merge_document(_doc(raw), [[0, 1, 3]], [1, 5, 1, 1, 2, 0])
    assert actual == expected
    assert actual["node_map"]["see"] == "see"
    assert ["see", ":ARG2", "prince"] in actual["edges"]


def test_cluster_and_member_permutations_do_not_change_export():
    doc = _doc()
    assert merge_document(doc, [[0, 3], [1, 4]], _TYPES) == merge_document(doc, [[4, 1], [3, 0]], _TYPES)


def test_events_merge_normally_when_not_implicit_participants():
    merged = merge_document(_doc(), [[1, 4]], _TYPES)
    assert merged["node_map"]["smile"] == "see"
    assert merged["roots"] == ["see", "see"]
    assert merged["root_provenance"][1] == {"sentence_id": "s1", "original_root": "smile", "root": "see"}
    assert ["see", ":ARG0", "prince"] in merged["edges"]
    assert merged["implicit_roles"] == []


def test_named_nonpronoun_is_preferred_then_document_order():
    raw = _raw()
    raw["sentences"][0]["nodes"][0]["concept"] = "person"
    merged = merge_document(_doc(raw), [[0, 3]], _TYPES)
    assert merged["node_map"]["he"] == "prince"
    raw["sentences"][1]["edges"] = [["smile", ":ARG0", "prince"]]
    merged = merge_document(_doc(raw), [[3, 0]], _TYPES)
    assert merged["node_map"]["prince"] == "he"


def test_pronoun_only_chain_falls_back_to_earliest_member():
    raw = _raw()
    raw["sentences"][1]["nodes"][0]["concept"] = "him"
    raw["sentences"][1]["edges"] = [["smile", ":ARG0", "prince"]]
    merged = merge_document(_doc(raw), [[3, 0]], _TYPES)
    assert merged["node_map"]["prince"] == "he"


@pytest.mark.parametrize("role_index", [0, 1, 2])
def test_implicit_role_resolves_participant_without_merging_predicate(role_index):
    raw = _raw()
    role = f":ARG{role_index}"
    raw["sentences"][0]["edges"] = [edge for edge in raw["sentences"][0]["edges"] if edge[1] != role]
    labels = list(_TYPES)
    labels[1] = 3 + role_index
    merged = merge_document(_doc(raw), [[1, 3]], labels)
    assert len(merged["nodes"]) == 6
    assert merged["node_map"]["see"] == "see"
    assert merged["node_map"]["prince"] == "prince"
    assert ["see", role, "prince"] in merged["edges"]
    assert merged["implicit_roles"] == [{"predicate": "see", "source_node": "see", "role": role,
                                           "cluster_id": 1, "target": "prince", "status": "resolved"}]
    assert merged["unresolved_implicit_roles"] == []
    assert merged["coreference_clusters"][0]["explicit_members"] == ["prince"]
    assert merged["coreference_clusters"][0]["implicit_members"] == ["see"]
    record = next(r for r in merged["edge_provenance"] if r["edge"] == ["see", role, "prince"])
    assert record["sources"] == [{"kind": "predicted_implicit_role", "source_node": "see", "cluster_id": 1}]


def test_implicit_chain_also_collapses_multiple_explicit_members():
    merged = merge_document(_doc(), [[0, 1, 3]], [1, 5, 1, 1, 2, 0])
    assert merged["node_map"]["he"] == "prince"
    assert merged["node_map"]["see"] == "see"
    assert ["see", ":ARG2", "prince"] in merged["edges"]
    assert len(merged["nodes"]) == 5
    assert next(n for n in merged["nodes"] if n["id"] == "prince")["aliases"] == ["he", "prince"]


def test_implicit_only_cluster_keeps_distinct_predicates_and_unresolved_slots():
    merged = merge_document(_doc(), [[1, 4]], [1, 3, 1, 1, 4, 0])
    assert len(merged["nodes"]) == 6
    assert merged["roots"] == ["see", "smile"]
    assert len(merged["unresolved_implicit_roles"]) == 2
    assert all(slot["reason"] == "no_explicit_representative" and slot["cluster_id"] == 1
               for slot in merged["unresolved_implicit_roles"])
    assert merged["coreference_clusters"][0]["representative"] is None
    assert merged["coreference_clusters"][0]["implicit_members"] == ["see", "smile"]
    assert merged["edges"] == [edge for sentence in _raw()["sentences"] for edge in sentence["edges"]]


def test_unclustered_implicit_node_is_not_silently_lost():
    merged = merge_document(_doc(), [], [1, 5, 1, 1, 2, 0])
    assert merged["unresolved_implicit_roles"][0]["predicate"] == "see"
    assert merged["unresolved_implicit_roles"][0]["cluster_id"] is None
    assert merged["unresolved_implicit_roles"][0]["role"] == ":ARG2"


def test_existing_argument_conflict_is_preserved_and_reported():
    merged = merge_document(_doc(), [[1, 3]], [1, 3, 1, 1, 2, 0])
    assert ["see", ":ARG0", "he"] in merged["edges"]
    assert ["see", ":ARG0", "prince"] not in merged["edges"]
    slot = merged["unresolved_implicit_roles"][0]
    assert slot["reason"] == "existing_argument_conflict"
    assert slot["existing_targets"] == ["he"] and slot["target"] == "prince"


@pytest.mark.parametrize("inverse", [False, True])
def test_existing_same_argument_in_either_direction_is_not_duplicated(inverse):
    raw = _raw()
    if inverse:
        raw["sentences"][0]["edges"][0] = ["he", ":ARG0-of", "see"]
    merged = merge_document(_doc(raw), [[0, 1]], [1, 3, 1, 1, 2, 0])
    assert merged["implicit_roles"][0]["status"] == "already_explicit"
    assert merged["unresolved_implicit_roles"] == []
    assert len(merged["edges"]) == 4
    if inverse:
        assert ["he", ":ARG0-of", "see"] in merged["edges"]
        assert ["see", ":ARG0", "he"] not in merged["edges"]


def test_duplicate_roles_and_self_loops_keep_all_provenance():
    raw = _raw()
    raw["sentences"][0]["edges"] += [["see", ":ARG0", "thing"], ["he", ":mod", "thing"]]
    merged = merge_document(_doc(raw), [[0, 2]], _TYPES)
    # 'thing' is a nonpronoun while 'he' is a pronoun.
    assert ["thing", ":mod", "thing"] in merged["edges"]
    record = next(r for r in merged["edge_provenance"] if r["edge"] == ["see", ":ARG0", "thing"])
    assert len(record["sources"]) == 2
    assert {tuple(s["original_edge"]) for s in record["sources"]} == {("see", ":ARG0", "he"), ("see", ":ARG0", "thing")}


def test_attributes_redirect_deduplicate_and_preserve_conflicting_literals():
    raw = _raw()
    raw["sentences"][0]["attributes"] += [["he", ":wiki", '"The_Little_Prince"'], ["he", ":wiki", '"Other"']]
    merged = merge_document(_doc(raw), [[0, 3]], _TYPES)
    assert ["prince", ":wiki", '"Other"'] in merged["attributes"]
    assert merged["attributes"].count(["prince", ":wiki", '"The_Little_Prince"']) == 1
    record = next(r for r in merged["attribute_provenance"] if r["attribute"] == ["prince", ":wiki", '"The_Little_Prince"'])
    assert len([s for s in record["sources"] if "penman_attribute_index" not in s]) == 2
    assert {s["sentence_id"] for s in record["sources"]} == {"s0", "s1"}


def test_penman_literals_can_be_recovered_only_from_explicit_variable_mapping():
    raw = _raw()
    del raw["sentences"][0]["attributes"]
    merged = merge_document(_doc(raw), [], _TYPES)
    assert ["see", ":polarity", "-"] in merged["attributes"]
    provenance = next(r for r in merged["attribute_provenance"] if r["attribute"] == ["see", ":polarity", "-"])
    assert provenance["sources"][0]["variable"] == "s"


def test_unmapped_penman_literals_raise_instead_of_guessing():
    raw = _raw()
    del raw["sentences"][0]["attributes"]
    for node in raw["sentences"][0]["nodes"]:
        del node["variable"]
    doc = _doc(raw)
    original = deepcopy(doc.raw)
    with pytest.raises(ValueError, match="PENMAN literal sources are unmapped"):
        merge_document(doc, [], _TYPES)
    assert doc.raw == original


def test_complete_normalized_literals_need_no_penman_variable_mapping():
    raw = _raw()
    for sentence in raw["sentences"]:
        for node in sentence["nodes"]:
            del node["variable"]
    merged = merge_document(_doc(raw), [[0, 3]], _TYPES)
    assert merged["attributes"] == [a for s in raw["sentences"] for a in s["attributes"]]
    assert merged["source_sentences"][0]["penman"] == raw["sentences"][0]["penman"]


def test_invalid_penman_is_explicit_error_not_a_lossless_export():
    raw = _raw()
    del raw["sentences"][0]["attributes"]
    raw["sentences"][0]["penman"] = "not a PENMAN graph"
    with pytest.raises(ValueError, match="cannot decode original PENMAN attributes"):
        merge_document(_doc(raw), [], _TYPES)


@pytest.mark.parametrize("clusters,types", [([[0, 0]], _TYPES), ([[0], [0, 1]], _TYPES), ([[6]], _TYPES),
                                          ([[5, 0]], _TYPES), ([], [1]), ([], [1, 2, 1, 1, -100, 0]),
                                          ([], [True, 2, 1, 1, 2, 0]), ([], [1, 2, 1, 1, 6, 0])])
def test_invalid_predictions_are_rejected(clusters, types):
    with pytest.raises(ValueError):
        merge_document(_doc(), clusters, types)


@pytest.mark.parametrize("attribute", [["not-a-node", ":op1", "x"], ["he", "op1", "x"], ["he", ":op1"],
                                       ["he", ":op1", {"not": "a scalar"}]])
def test_malformed_normalized_attributes_are_not_silently_dropped(attribute):
    raw = _raw()
    raw["sentences"][0]["attributes"] = [attribute]
    with pytest.raises(ValueError):
        merge_document(_doc(raw), [], _TYPES)
