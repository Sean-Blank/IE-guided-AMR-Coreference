from copy import deepcopy
import json

import pytest

from damr.convert import export_baseline, import_baseline, import_msamr
from damr.data import Document


@pytest.fixture
def baseline():
    return [{
        "doc_id": "synthetic-doc", "source_doc_id": "synthetic-source", "synthetic": True,
        "metadata": {"note": "synthetic format example, not LP gold"},
        "data": [
            {"id_info": "s1 ::speaker Alice ::order 1 ::post p1",
             "token": "Bo  wants to go .", "token_len": 5,
             "amr": '(w / want-01 :ARG0 (b / boy :name (n / name :op1 "Bo") :quant 2) :ARG1 (g / go-01 :ARG0 b))',
             "concept": ["want-01", "boy", "go-01", "name"], "concept_len": 4,
             "alignment": [1, 0, ["2", "3"], -1],
             "edge": [["ARG0", 0, 1], ["ARG1", 0, 2], ["name", 1, 3], ["ARG0", 2, 1]]},
            {"id_info": "s2 ::speaker Bob ::order 2",
             "token": "Later , slept .", "token_len": 4,
             "amr": '(s / sleep-01 :time (l / later) :mode expressive)',
             "concept": ["sleep-01", "later"], "concept_len": 2,
             "alignment": [2, "0"], "edge": [["time", 0, 1]]},
        ],
        "cluster": [[[0, 1, -1], [1, 0, 0]], [[0, 2, -1]]],
    }]


def write_baseline(tmp_path, records):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


@pytest.fixture
def native_sources():
    # Source graph order and XML element order deliberately differ from order=.
    amr = '''# ::id s2 ::speaker source-speaker ::order 9
# ::tok Later , slept .
# ::synthetic true
# ::source_doc_id synthetic-source
(s / sleep-01~e.2 :time~e.0 (l / later~e.0) :mode expressive)

# ::id s1 ::speaker Alice ::order 8 ::post p1
# ::tok Bo wants to go .
# ::snt Bo wants to go.
# ::synthetic true
# ::source_doc_id synthetic-source
(w / want-01~e.1
   :ARG0 (b / boy~e.0
      :name (n / name :op1 "Bo (Jr.)"~e.0)
      :quant 2
      :ARG0-of (g / go-01~e.2,3))
   :ARG1 g~e.3)
'''
    xml = '''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE msamr SYSTEM "msamr.dtd">
<document version="example">
  <sentences docid="synthetic-doc" annotator="synthetic">
    <amr id="s2" order="2" speaker="Bob"/>
    <amr id="s1" order="1"/>
  </sentences>
  <relations>
    <identity>
      <identchain relationid="rel-0">
        <mention id="s1" variable="b" concept="boy">Bo</mention>
        <implicitrole id="s2" parentvariable="s" parentconcept="sleep-01" argument="ARG0"/>
      </identchain>
    </identity>
    <singletons>
      <identchain relationid="singleton-0"><mention id="s1" variable="g" concept="go-01"/></identchain>
    </singletons>
    <bridging>
      <setmember relationid="bridge-0"><superset id="rel-0"/><member id="singleton-0"/></setmember>
    </bridging>
  </relations>
</document>
'''
    return amr, xml


def write_native(tmp_path, sources):
    amr_path, xml_path = tmp_path / "input.amr", tmp_path / "input.xml"
    amr_path.write_text(sources[0], encoding="utf-8")
    xml_path.write_text(sources[1], encoding="utf-8")
    return amr_path, xml_path


def test_baseline_roundtrip_preserves_source_fields_indices_and_role_tags(tmp_path, baseline):
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    assert isinstance(doc, Document)
    assert doc.synthetic and doc.source_doc_id == "synthetic-source"
    assert doc.node_ids == ["s1/n0", "s1/n1", "s1/n2", "s1/n3", "s2/n0", "s2/n1"]
    assert doc.tokens == ["Bo", "wants", "to", "go", ".", "Later", ",", "slept", "."]
    assert doc.node_alignments == [[1], [0], [2, 3], [], [7], [5]]
    assert doc.gold_clusters == [[1, 4], [2]]
    assert doc.raw["sentences"][1]["nodes"][0]["implicit_role"] == {"parent": "s2/n0", "role": "ARG0"}
    assert sorted(doc.raw["sentences"][0]["attributes"]) == sorted([
        ["s1/n1", ":quant", "2"], ["s1/n3", ":op1", '"Bo"'],
    ])
    assert "text_gold" not in doc.raw and "teacher" not in doc.raw
    target = tmp_path / "export.json"
    export_baseline([doc], target)
    assert json.loads(target.read_text(encoding="utf-8")) == baseline
    reloaded, = import_baseline(target, "LP", "test")
    assert reloaded.gold_clusters == doc.gold_clusters
    assert reloaded.node_ids == doc.node_ids


def test_baseline_order_survives_native_node_and_sentence_reordering(tmp_path, baseline):
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    changed = deepcopy(doc.raw)
    changed["sentences"].reverse()
    for sentence in changed["sentences"]:
        sentence["nodes"].reverse()
    target = tmp_path / "reordered.json"
    export_baseline([Document.from_dict(changed)], target)
    assert json.loads(target.read_text()) == baseline


def test_five_way_labels_are_not_six_way_gold(tmp_path, baseline):
    baseline[0]["data"][0]["concept_type"] = [0, 1, 2, 4]
    baseline[0]["data"][1]["concept_type"] = [2, 0]
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    assert doc.node_types == [-100] * 6
    assert all("type" not in n for s in doc.raw["sentences"] for n in s["nodes"])
    assert doc.raw["metadata"]["annotation_requirements"]["six_way_types"]["missing_node_ids"] == doc.node_ids
    assert doc.raw["sentences"][0]["metadata"]["baseline"]["concept_type"] == [0, 1, 2, 4]
    target = tmp_path / "five_way.json"
    export_baseline([doc], target)
    assert json.loads(target.read_text()) == baseline


def test_explicit_six_way_names_and_node_ids_are_respected(tmp_path, baseline):
    baseline[0]["data"][0]["node_ids"] = ["s1::w", "s1::b", "s1::g", "s1::n"]
    baseline[0]["data"][0]["concept_type"] = ["ver", "ent", "ver", "func"]
    baseline[0]["data"][1]["node_ids"] = ["s2::s", "s2::l"]
    baseline[0]["data"][1]["concept_type"] = ["ver0", "func"]
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    assert doc.node_ids == ["s1::w", "s1::b", "s1::g", "s1::n", "s2::s", "s2::l"]
    assert doc.node_types == [2, 1, 2, 0, 3, 0]
    assert "annotation_requirements" not in doc.raw["metadata"]
    target = tmp_path / "labeled.json"
    export_baseline([doc], target)
    assert json.loads(target.read_text()) == baseline


def test_type_labels_are_doc_and_node_keyed(tmp_path, baseline):
    labels = {"synthetic-doc": {"s1/n0": "ver", "s1/n1": "ent", "s1/n2": 2,
                                "s1/n3": "func", "s2/n0": "ver0", "s2/n1": 0}}
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test", labels)
    assert doc.node_types == [2, 1, 2, 0, 3, 0]
    labels["synthetic-doc"]["missing"] = "ent"
    with pytest.raises(ValueError, match="unknown node"):
        import_baseline(tmp_path / "baseline.json", "LP", "test", labels)


@pytest.mark.parametrize("mention", [
    [-1, 0, -1], [2, 0, -1], [0, -1, -1], [0, 4, -1],
    [True, 0, -1], [0, False, -1], [0, 0, True], [0, 0, -2], [0, 0, 3],
    ["0", 0, -1], [0, "0", -1], [0, 0, "-1"],
])
def test_baseline_rejects_invalid_cluster_indices_tags(tmp_path, baseline, mention):
    baseline[0]["cluster"] = [[mention]]
    with pytest.raises(ValueError):
        import_baseline(write_baseline(tmp_path, baseline), "LP", "test")


@pytest.mark.parametrize("field,value", [
    ("token_len", 99), ("token_len", True), ("concept_len", 99),
    ("alignment", [-2, 0, 3, -1]), ("alignment", [1, 5, 3, -1]),
    ("alignment", [1, [-1], 3, -1]), ("alignment", [True, 0, 3, -1]),
    ("alignment", [1, [0, 0], 3, -1]), ("alignment", [1, 0, 3]),
    ("edge", [["ARG0", -1, 1]]), ("edge", [["ARG0", 0, 4]]),
    ("root", -1), ("node_ids", ["a"]),
])
def test_baseline_rejects_bad_counts_ranges_and_types(tmp_path, baseline, field, value):
    baseline[0]["data"][0][field] = value
    with pytest.raises(ValueError):
        import_baseline(write_baseline(tmp_path, baseline), "LP", "test")


@pytest.mark.parametrize("extra", [[1, 0, -1], [1, 0, 1], [1, 0, 0]])
def test_baseline_rejects_explicit_implicit_multi_role_and_chain_conflicts(tmp_path, baseline, extra):
    baseline[0]["cluster"].append([extra])
    with pytest.raises(ValueError, match=r"conflicting reference s2/n0.*cluster\[0\]"):
        import_baseline(write_baseline(tmp_path, baseline), "LP", "test")


def test_baseline_rejects_implicit_role_with_explicit_edge(tmp_path, baseline):
    baseline[0]["cluster"] = [[[0, 0, 0]]]
    with pytest.raises(ValueError, match="duplicates an explicit argument"):
        import_baseline(write_baseline(tmp_path, baseline), "LP", "test")


def test_baseline_rejects_attribute_as_a_mention_node(tmp_path, baseline):
    source = baseline[0]["data"][0]
    source["concept"].append("2")
    source["concept_len"] += 1
    source["alignment"].append(-1)
    source["edge"].append(["quant", 1, 4])
    with pytest.raises(ValueError, match="attribute-expanded"):
        import_baseline(write_baseline(tmp_path, baseline), "LP", "test")


def test_inverse_edges_are_normalized_and_source_spelling_survives_export(tmp_path, baseline):
    baseline[0]["data"][0]["edge"][0] = ["ARG0-of", 1, 0]
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    assert doc.raw["sentences"][0]["edges"][0] == ["s1/n0", ":ARG0", "s1/n1"]
    target = tmp_path / "inverse.json"
    export_baseline([doc], target)
    assert json.loads(target.read_text()) == baseline


def test_native_xml_order_inline_alignments_constants_and_metadata(tmp_path, native_sources):
    amr, xml = write_native(tmp_path, native_sources)
    doc = import_msamr(amr, xml, "LP", "test")
    assert [s["id"] for s in doc.raw["sentences"]] == ["s1", "s2"]
    assert doc.doc_id == "synthetic-doc" and doc.source_doc_id == "synthetic-source"
    assert doc.synthetic and doc.corpus == "LP" and doc.split == "test"
    assert doc.node_ids == ["s1::w", "s1::b", "s1::g", "s1::n", "s2::s", "s2::l"]
    assert doc.node_alignments == [[1], [0], [2, 3], [], [7], [5]]
    assert doc.node_types == [-100] * 6
    assert doc.speakers == ["Alice"] * 4 + ["Bob"] * 2
    assert doc.gold_clusters == [[1, 4], [2]]
    first, second = doc.raw["sentences"]
    assert ["s1::g", ":ARG0", "s1::b"] in first["edges"]
    assert ["s1::n", ":op1", '"Bo (Jr.)"'] in first["attributes"]
    assert ["s1::b", ":quant", "2"] in first["attributes"]
    assert ["s2::s", ":mode", "expressive"] in second["attributes"]
    assert '"Bo (Jr.)"~e.0' in first["penman"]
    assert first["metadata"]["headers"]["id"] == "s1"
    assert second["metadata"]["role_alignments"][0]["align"] == [0]
    assert len(doc.raw["metadata"]["nonidentity_relations"]) == 1
    assert "bridge-0" in doc.raw["metadata"]["nonidentity_relations"][0]
    assert doc.raw["metadata"]["xml"] == native_sources[1]
    assert "text_gold" not in doc.raw and "teacher" not in doc.raw


def test_native_headers_provide_explicit_types_not_predicate_heuristics(tmp_path, native_sources):
    amr, xml = native_sources
    amr = amr.replace("# ::tok Bo wants to go .", '# ::tok Bo wants to go .\n# ::node_types {"w":"ver", "b":"ent", "n":"func", "g":"ver"}')
    amr = amr.replace("# ::tok Later , slept .", '# ::tok Later , slept .\n# ::node_types {"s":"ver0", "l":"func"}')
    doc = import_msamr(*write_native(tmp_path, (amr, xml)), "LP", "test")
    assert doc.node_types == [2, 1, 2, 0, 3, 0]
    target = tmp_path / "native_baseline.json"
    export_baseline([doc], target)
    restored, = import_baseline(target, "LP", "test")
    assert restored.node_ids == doc.node_ids
    assert restored.node_types == doc.node_types
    assert restored.gold_clusters == doc.gold_clusters
    assert restored.raw["sentences"][0]["attributes"] == doc.raw["sentences"][0]["attributes"]


@pytest.mark.parametrize("old,new,error", [
    ('argument="ARG0"', 'argument="ARG3"', "ARG3"),
    ('parentvariable="s"', 'parentvariable="missing"', "unknown variable"),
    ('parentconcept="sleep-01"', 'parentconcept="other-01"', "concept does not match"),
    ('order="2"', 'order="1"', "duplicate sentence orders"),
    ('order="2"', 'order="-1"', "orders must"),
    ('<amr id="s2"', '<amr id="missing"', "missing AMR sentences"),
])
def test_native_invalid_references_are_not_dropped(tmp_path, native_sources, old, new, error):
    amr, xml = native_sources
    with pytest.raises(ValueError, match=error):
        import_msamr(*write_native(tmp_path, (amr, xml.replace(old, new))), "LP", "test")


@pytest.mark.parametrize("extra", [
    '<mention id="s2" variable="s"/>',
    '<implicitrole id="s2" parentvariable="s" argument="ARG1"/>',
    '<implicitrole id="s2" parentvariable="s" argument="ARG0"/>',
])
def test_native_rejects_unrepresentable_annotations_with_reference(tmp_path, native_sources, extra):
    amr, xml = native_sources
    xml = xml.replace("</identity>", f'<identchain relationid="other">{extra}</identchain></identity>')
    with pytest.raises(ValueError, match=r"conflicting reference s2::s.*rel-0"):
        import_msamr(*write_native(tmp_path, (amr, xml)), "LP", "test")


def test_native_missing_tokenization_is_not_silently_invented(tmp_path, native_sources):
    amr, xml = native_sources
    amr = amr.replace("# ::tok Bo wants to go .\n", "")
    with pytest.raises(ValueError, match="missing ::tok"):
        import_msamr(*write_native(tmp_path, (amr, xml)), "LP", "test")


def test_native_alignment_out_of_bounds_fails(tmp_path, native_sources):
    amr, xml = native_sources
    amr = amr.replace("sleep-01~e.2", "sleep-01~e.200")
    with pytest.raises(ValueError, match="outside"):
        import_msamr(*write_native(tmp_path, (amr, xml)), "LP", "test")


def test_xml_grouping_ignores_amrs_from_other_documents(tmp_path, native_sources):
    amr, xml = native_sources
    amr += '\n# ::id unrelated\n# ::tok Other .\n(x / other~e.0)\n'
    doc = import_msamr(*write_native(tmp_path, (amr, xml)), "LP", "test")
    assert len(doc.roots) == 2 and "other" not in doc.concepts


def test_bridging_mentions_are_not_identity(tmp_path, native_sources):
    amr, xml = native_sources
    xml = xml.replace('<setmember relationid="bridge-0">', '<setmember relationid="bridge-0"><mention id="s2" variable="s"/>')
    doc = import_msamr(*write_native(tmp_path, (amr, xml)), "LP", "test")
    assert len(doc.gold_clusters) == 2
    assert 'variable="s"' in doc.raw["metadata"]["nonidentity_relations"][0]


def test_types_conflicting_with_implicit_role_are_rejected(tmp_path, baseline):
    with pytest.raises(ValueError, match="conflicts with six-way type"):
        import_baseline(write_baseline(tmp_path, baseline), "LP", "test", {"synthetic-doc": {"s2/n0": "ver"}})


def test_ambiguous_variable_mapping_requires_source_ids(tmp_path):
    baseline = [{"doc_id": "ambiguous", "data": [{
        "id_info": "s1", "token": "People", "concept": ["group", "person", "person"],
        "alignment": [-1, 0, 0], "edge": [["member", 0, 1], ["member", 0, 2]],
        "amr": '(g / group :member (p / person :name (n / name)))',
    }]}]
    source = baseline[0]["data"][0]
    source["amr"] = '(g / group :member (p / person :wiki "A") :member (q / person :wiki "B"))'
    with pytest.raises(ValueError, match="ambiguous baseline variable mapping"):
        import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    source["node_ids"] = ["s1::g", "s1::p", "s1::q"]
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    assert ["s1::p", ":wiki", '"A"'] in doc.raw["sentences"][0]["attributes"]


def test_missing_coreference_is_not_an_empty_gold_annotation(tmp_path, baseline):
    del baseline[0]["cluster"]
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "predict")
    assert doc.gold_clusters is None
    target = tmp_path / "unlabeled.json"
    export_baseline([doc], target)
    assert "cluster" not in json.loads(target.read_text())[0]


def test_export_updates_graph_instead_of_using_stale_penman(tmp_path, baseline):
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    raw = deepcopy(doc.raw)
    raw["sentences"][0]["nodes"][1]["concept"] = "person"
    raw["sentences"][0]["attributes"].append(["s1/n1", ":polarity", "-"])
    target = tmp_path / "updated.json"
    export_baseline([Document.from_dict(raw)], target)
    restored, = import_baseline(target, "LP", "test")
    assert restored.concepts[1] == "person"
    assert ["s1/n1", ":polarity", "-"] in restored.raw["sentences"][0]["attributes"]
    assert restored.gold_clusters == doc.gold_clusters


def test_xml_provenance_without_duplicate_amr_headers(tmp_path, native_sources):
    amr, xml = native_sources
    amr = amr.replace("# ::synthetic true\n", "").replace("# ::source_doc_id synthetic-source\n", "")
    xml = xml.replace('<document version="example">', '<document version="example" synthetic="true" source_doc_id="xml-source">')
    doc = import_msamr(*write_native(tmp_path, (amr, xml)), "LP", "test")
    assert doc.synthetic and doc.source_doc_id == "xml-source"


def test_native_baseline_export_keeps_nonidentity_provenance(tmp_path, native_sources):
    doc = import_msamr(*write_native(tmp_path, native_sources), "LP", "test")
    target = tmp_path / "native-export.json"
    export_baseline([doc], target)
    record, = json.loads(target.read_text())
    assert record["metadata"]["nonidentity_relations"] == doc.raw["metadata"]["nonidentity_relations"]
    assert record["metadata"]["xml"] == native_sources[1]
    restored, = import_baseline(target, "LP", "test")
    assert restored.synthetic and restored.source_doc_id == doc.source_doc_id
    assert restored.node_types == [-100] * len(doc.node_ids)


def test_baseline_metadata_provenance_roundtrips_without_new_fields(tmp_path, baseline):
    source = baseline[0]
    source["metadata"]["synthetic"] = source.pop("synthetic")
    source["metadata"]["source_doc_id"] = source.pop("source_doc_id")
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    assert doc.synthetic and doc.source_doc_id == "synthetic-source"
    target = tmp_path / "metadata-export.json"
    export_baseline([doc], target)
    assert json.loads(target.read_text()) == baseline


def test_plain_native_graph_exports_without_fabricated_types(tmp_path):
    raw = {
        "format": "damr-1", "doc_id": "tiny", "source_doc_id": "tiny", "corpus": "LP", "split": "test",
        "sentences": [{"id": "s1", "tokens": ["Bo", "slept", "."], "root": "s1::s",
                       "nodes": [{"id": "s1::s", "concept": "sleep-01", "align": [1]},
                                 {"id": "s1::b", "concept": "boy", "align": [0]}],
                       "edges": [["s1::s", ":ARG0", "s1::b"]],
                       "attributes": [["s1::b", ":wiki", '"Bo"']]}],
    }
    target = tmp_path / "plain.json"
    export_baseline([Document.from_dict(raw)], target)
    doc, = import_baseline(target, "LP", "test")
    assert doc.node_ids == ["s1::s", "s1::b"] and doc.node_types == [-100, -100]
    assert doc.gold_clusters is None
    assert doc.raw["sentences"][0]["attributes"] == raw["sentences"][0]["attributes"]


def test_explicit_numeric_six_way_schema_is_unambiguous(tmp_path, baseline):
    baseline[0]["type_schema"] = "damr-six-way"
    baseline[0]["data"][0]["concept_type"] = [2, 1, 2, 0]
    baseline[0]["data"][1]["concept_type"] = [3, 0]
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    assert doc.node_types == [2, 1, 2, 0, 3, 0]


@pytest.fixture
def native_export_record():
    return {"format": "damr-1", "doc_id": "native", "source_doc_id": "native", "corpus": "LP", "split": "predict", "synthetic": True,
            "sentences": [{"id": "s1", "tokens": ["He", "sees"], "root": "s1::s",
                           "nodes": [{"id": "s1::s", "variable": "s", "concept": "see-01", "align": [1]},
                                     {"id": "s1::h", "variable": "h", "concept": "he", "align": [0]}],
                           "edges": [["s1::s", ":ARG0", "s1::h"]]}]}


@pytest.mark.parametrize("via_xml", [False, True])
def test_single_node_edgeless_native_export(tmp_path, native_export_record, via_xml):
    if via_xml:
        amr = "# ::id s1\n# ::tok Hello\n(h / hello~e.0)\n"
        xml = '<document><sentences docid="single"><amr id="s1" order="1"/></sentences></document>'
        doc = import_msamr(*write_native(tmp_path, (amr, xml)), "LP", "predict")
    else:
        raw = native_export_record
        sentence = raw["sentences"][0]
        sentence.update(tokens=["Hello"], root="s1::h", nodes=[{"id": "s1::h", "concept": "hello", "align": [0]}], edges=[])
        doc = Document.from_dict(raw)
    target = tmp_path / "single.json"
    export_baseline([doc], target)
    restored, = import_baseline(target, "LP", "predict")
    assert restored.concepts == ["hello"] and restored.edges == []
    assert restored.node_alignments == [[0]]


@pytest.mark.parametrize("variable_location", ["variable", "metadata", "generated"])
def test_symmetric_nodes_keep_literal_ownership_through_export(tmp_path, native_export_record, variable_location):
    raw = native_export_record
    sentence = raw["sentences"][0]
    sentence.update(root="s1/g", nodes=[{"id": "s1/g", "concept": "group"}, {"id": "s1/p", "concept": "person"}, {"id": "s1/q", "concept": "person"}],
                    edges=[["s1/g", ":member", "s1/p"], ["s1/g", ":member", "s1/q"]],
                    attributes=[["s1/p", ":wiki", '"A"'], ["s1/q", ":wiki", '"B"']])
    for node, variable in zip(sentence["nodes"], ("g", "p", "q")):
        if variable_location == "variable":
            node["variable"] = variable
        elif variable_location == "metadata":
            node["metadata"] = {"variable": variable}
    target = tmp_path / "symmetric.json"
    export_baseline([Document.from_dict(raw)], target)
    payload = json.loads(target.read_text())[0]["data"][0]
    assert len(payload["variables"]) == 3
    restored, = import_baseline(target, "LP", "predict")
    assert restored.node_ids == [n["id"] for n in sentence["nodes"]]
    assert restored.raw["sentences"][0]["attributes"] == sentence["attributes"]


def test_penman_only_negation_is_preserved(tmp_path, native_export_record):
    raw = native_export_record
    raw["sentences"][0]["penman"] = "(s / see-01 :ARG0 (h / he) :polarity -)"
    target = tmp_path / "negative.json"
    export_baseline([Document.from_dict(raw)], target)
    restored, = import_baseline(target, "LP", "predict")
    assert restored.raw["sentences"][0]["attributes"] == [["s1::s", ":polarity", "-"]]


@pytest.mark.parametrize("variable", ["w", "imperative", None])
def test_variables_cannot_turn_bare_constants_into_edges(tmp_path, native_export_record, variable):
    raw = native_export_record
    sentence = raw["sentences"][0]
    sentence.update(root="imperative", nodes=[{"id": "imperative", "concept": "wait-01"}, {"id": "subject", "variable": "p", "concept": "you"}],
                    edges=[["imperative", ":ARG0", "subject"]],
                    attributes=[["imperative", ":mode", "imperative"], ["subject", ":wiki", "n0"]])
    if variable is not None:
        sentence["nodes"][0]["variable"] = variable
    target = tmp_path / "constants.json"
    export_baseline([Document.from_dict(raw)], target)
    restored, = import_baseline(target, "LP", "predict")
    assert restored.raw["sentences"][0]["edges"] == sentence["edges"]
    assert sorted(restored.raw["sentences"][0]["attributes"]) == sorted(sentence["attributes"])
    assert not ({"imperative", "n0"} & set(json.loads(target.read_text())[0]["data"][0]["variables"]))


def test_canonical_speaker_correction_survives_export(tmp_path, baseline):
    baseline[0]["data"][0]["speaker"] = "Alice"
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    raw = deepcopy(doc.raw)
    raw["sentences"][0]["speaker"] = "Bob"
    target = tmp_path / "speaker.json"
    export_baseline([Document.from_dict(raw)], target)
    restored, = import_baseline(target, "LP", "test")
    assert restored.speakers[:4] == ["Bob"] * 4
    assert json.loads(target.read_text())[0]["data"][0]["speaker"] == "Bob"


@pytest.mark.parametrize("type_source", ["names", "numeric_sentence", "numeric_document"])
def test_removing_all_six_way_labels_does_not_restore_archived_labels(tmp_path, baseline, type_source):
    first = baseline[0]["data"][0]
    first["concept_type"] = ["ver", "ent", "ver", "func"] if type_source == "names" else [2, 1, 2, 0]
    if type_source == "numeric_sentence":
        first["type_schema"] = "damr-six-way"
    elif type_source == "numeric_document":
        baseline[0]["type_schema"] = "damr-six-way"
    doc, = import_baseline(write_baseline(tmp_path, baseline), "LP", "test")
    raw = deepcopy(doc.raw)
    for sentence in raw["sentences"]:
        for node in sentence["nodes"]:
            node.pop("type", None)
    target = tmp_path / "labels-removed.json"
    export_baseline([Document.from_dict(raw)], target)
    restored, = import_baseline(target, "LP", "test")
    assert restored.node_types == [-100] * len(doc.node_ids)
    assert "concept_type" not in json.loads(target.read_text())[0]["data"][0]


def test_unclustered_implicit_role_survives_without_inventing_type_gold(tmp_path, native_export_record):
    raw = native_export_record
    raw["sentences"][0]["nodes"][0]["implicit_role"] = {"parent": "s1::s", "role": "ARG1"}
    target = tmp_path / "slot.json"
    export_baseline([Document.from_dict(raw)], target)
    restored, = import_baseline(target, "LP", "predict")
    assert restored.gold_clusters is None and restored.node_types == [-100, -100]
    assert restored.raw["sentences"][0]["nodes"][0]["implicit_role"] == {"parent": "s1::s", "role": "ARG1"}
    record = json.loads(target.read_text())[0]["data"][0]
    assert record["implicit_roles"] == ["ARG1", None]
    assert "concept_type" not in record
    cleared = deepcopy(restored.raw)
    cleared["sentences"][0]["nodes"][0].pop("implicit_role")
    export_baseline([Document.from_dict(cleared)], target)
    after, = import_baseline(target, "LP", "predict")
    assert all("implicit_role" not in n for n in after.raw["sentences"][0]["nodes"])
