"""Export merged graphs, not generated text; implicit-role predicates never collapse into their participants."""

from __future__ import annotations

from copy import deepcopy
import json
from numbers import Integral

import penman

from .data import Document, TYPE_NAMES


_PRONOUNS = frozenset({
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself",
    "she", "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "this", "that", "these", "those", "who", "whom", "whose",
})


def _predictions(doc, clusters, types):
    count = len(doc.node_ids)
    if len(types) != count or any(
        isinstance(t, bool) or not isinstance(t, Integral) or not 0 <= t < len(TYPE_NAMES)
        for t in types
    ):
        raise ValueError(f"{doc.doc_id}: predicted_types must contain one six-way integer label per graph node")
    if clusters is None or isinstance(clusters, (str, bytes)):
        raise ValueError("predicted_clusters must be a sequence of nonempty node-index clusters")
    seen, normalized = set(), []
    for cluster in clusters:
        if isinstance(cluster, (str, bytes)):
            raise ValueError("Each predicted cluster must be a sequence of graph node indices")
        members = list(cluster)
        if not members:
            raise ValueError("Empty predicted clusters are not permitted")
        for node in members:
            if isinstance(node, bool) or not isinstance(node, Integral) or not 0 <= node < count:
                raise ValueError(f"Invalid predicted graph node index: {node!r}")
            if node in seen:
                raise ValueError(f"Duplicate cluster membership for graph node {node}")
            if types[node] == 0:
                raise ValueError(f"Functional node {doc.node_ids[node]!r} cannot be a coreference mention")
            seen.add(node)
        normalized.append(sorted(int(node) for node in members))
    return sorted(normalized, key=tuple), [int(t) for t in types]


def _attribute_triples(sentence):
    """Retain literals through explicit attributes or recorded variable mappings; never guess unmapped sources."""
    node_ids = {node["id"] for node in sentence["nodes"]}
    structured = []
    for index, triple in enumerate(sentence.get("attributes", [])):
        if not isinstance(triple, (list, tuple)) or len(triple) != 3:
            raise ValueError(f"{sentence['id']}: attributes must be [source, :role, literal] triples")
        structured.append((list(triple), {"sentence_id": sentence["id"], "attribute_index": index}))
    for node in sentence["nodes"]:
        attributes = node.get("attributes", [])
        if isinstance(attributes, dict):
            attributes = list(attributes.items())
        for index, pair in enumerate(attributes):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"{node['id']}: node attributes must contain [:role, literal] pairs")
            structured.append(([node["id"], *pair], {"sentence_id": sentence["id"], "node_id": node["id"], "attribute_index": index}))
    for triple, provenance in structured:
        source, role, value = triple
        if not isinstance(source, str) or source not in node_ids or not isinstance(role, str) or not role.startswith(":"):
            raise ValueError(f"{sentence['id']}: invalid attribute source or role: {triple!r}")
        if not isinstance(value, (str, int, float, bool, type(None))):
            raise ValueError(f"{sentence['id']}: PENMAN attribute values must be JSON scalar literals")
        # Disallow NaN/Infinity rather than export nonstandard JSON as a literal.
        json.dumps(value, allow_nan=False)
        yield triple, provenance

    text = sentence.get("penman")
    if text is None:
        return
    if not isinstance(text, str):
        raise ValueError(f"{sentence['id']}: penman must be a string")
    try:
        graph = penman.decode(text)
    except Exception as exc:
        raise ValueError(f"{sentence['id']}: cannot decode original PENMAN attributes") from exc
    variables = {}
    for node in sentence["nodes"]:
        variable = node.get("variable", node.get("penman_variable", node["id"]))
        if not isinstance(variable, str) or variable in variables:
            raise ValueError(f"{sentence['id']}: PENMAN variables must be unique strings")
        variables[variable] = node["id"]
    # Unmapped variables are safe only when the complete literal multiset is already explicit.
    if any(attribute.source not in variables for attribute in graph.attributes()):
        raw_literals = sorted((a.role, str(a.target)) for a in graph.attributes())
        recorded_literals = sorted((t[1], str(t[2])) for t, _ in structured)
        if raw_literals == recorded_literals:
            return
        raise ValueError(
            f"{sentence['id']}: PENMAN literal sources are unmapped; retain node.variable "
            "or all sentence attributes with document-unique node IDs"
        )
    for index, attribute in enumerate(graph.attributes()):
        yield [variables[attribute.source], attribute.role, attribute.target], {
            "sentence_id": sentence["id"], "penman_attribute_index": index,
            "variable": attribute.source,
        }


def merge_document(doc: Document, predicted_clusters, predicted_types: list[int]) -> dict:
    """Merge predicted ordinary identities while keeping unresolved implicit slots and redirected source provenance."""
    clusters, types = _predictions(doc, predicted_clusters, predicted_types)
    indices = {node_id: index for index, node_id in enumerate(doc.node_ids)}
    raw_nodes = [node for sentence in doc.raw["sentences"] for node in sentence["nodes"]]
    named_nodes = {
        indices[source] for sentence in doc.raw["sentences"]
        for source, role, _ in sentence["edges"] if role == ":name"
    }
    representative = list(range(len(doc.node_ids)))
    chain_for_node, chains = {}, []
    for cluster_id, members in enumerate(clusters, 1):
        explicit = [node for node in members if types[node] < 3]
        implicit = [node for node in members if types[node] >= 3]
        selected = None
        if explicit:
            selected = min(explicit, key=lambda node: (
                doc.concepts[node].casefold() in _PRONOUNS,
                node not in named_nodes,
                node,
            ))
            for node in explicit:
                representative[node] = selected
        for node in members:
            chain_for_node[node] = cluster_id
        chains.append({
            "id": cluster_id,
            "members": [doc.node_ids[node] for node in members],
            "explicit_members": [doc.node_ids[node] for node in explicit],
            "implicit_members": [doc.node_ids[node] for node in implicit],
            "representative": doc.node_ids[selected] if selected is not None else None,
        })
    node_map = {node_id: doc.node_ids[representative[index]] for index, node_id in enumerate(doc.node_ids)}
    groups = {}
    for index, rep in enumerate(representative):
        groups.setdefault(rep, []).append(index)
    nodes = []
    for rep, members in groups.items():
        sources = []
        for index in members:
            # Gold type/slot labels must not masquerade as predictions in provenance.
            source = {key: deepcopy(value) for key, value in raw_nodes[index].items() if key not in {"type", "implicit_role"}}
            source.update({
                "node_index": index,
                "sentence_id": doc.raw["sentences"][doc.node_sentence_ids[index]]["id"],
                "predicted_type": TYPE_NAMES[types[index]],
                "document_alignments": list(doc.node_alignments[index]),
            })
            sources.append(source)
        nodes.append({
            "id": doc.node_ids[rep], "concept": doc.concepts[rep],
            "type": TYPE_NAMES[types[rep]],
            "aliases": [doc.node_ids[index] for index in members],
            "concept_aliases": list(dict.fromkeys(doc.concepts[index] for index in members)),
            "document_alignments": sorted({token for index in members for token in doc.node_alignments[index]}),
            "sources": sources,
        })

    edge_records = {}

    def add_edge(triple, provenance):
        key = tuple(triple)
        entry = edge_records.setdefault(key, {"edge": list(triple), "sources": []})
        entry["sources"].append(provenance)

    for sentence in doc.raw["sentences"]:
        for edge_index, edge in enumerate(sentence["edges"]):
            source, role, target = edge
            add_edge([node_map[source], role, node_map[target]], {
                "sentence_id": sentence["id"], "edge_index": edge_index,
                "original_edge": list(edge), "kind": "structural",
            })

    implicit_roles = []
    for index, kind in enumerate(types):
        if kind < 3:
            continue
        source_node = doc.node_ids[index]
        predicate, role = node_map[source_node], f":ARG{kind - 3}"
        cluster_id = chain_for_node.get(index)
        target = chains[cluster_id - 1]["representative"] if cluster_id is not None else None
        existing = sorted({
            target_node if source == predicate else source
            for source, relation, target_node in edge_records
            if (source == predicate and relation == role)
            or (target_node == predicate and relation == role + "-of")
        })
        slot = {
            "source_node": source_node, "predicate": predicate, "role": role,
            "cluster_id": cluster_id, "target": target,
        }
        if target is None:
            slot.update(status="unresolved", reason="no_explicit_representative", existing_targets=existing)
        elif existing and target not in existing:
            slot.update(status="unresolved", reason="existing_argument_conflict", existing_targets=existing)
        elif target in existing:
            slot.update(status="already_explicit", existing_targets=existing)
        else:
            add_edge([predicate, role, target], {
                "kind": "predicted_implicit_role", "source_node": source_node,
                "cluster_id": cluster_id,
            })
            slot["status"] = "resolved"
        implicit_roles.append(slot)

    attribute_records = {}
    for sentence in doc.raw["sentences"]:
        for triple, provenance in _attribute_triples(sentence):
            source, role, value = triple
            redirected = [node_map[source], role, deepcopy(value)]
            key = (node_map[source], role, json.dumps(value, ensure_ascii=False, sort_keys=True))
            entry = attribute_records.setdefault(key, {"attribute": redirected, "sources": []})
            entry["sources"].append({**provenance, "original_attribute": deepcopy(triple)})

    source_sentences = deepcopy(doc.raw["sentences"])
    for sentence in source_sentences:
        for node in sentence["nodes"]:
            node.pop("type", None)
            node.pop("implicit_role", None)
    roots = [node_map[doc.node_ids[root]] for root in doc.roots]
    return {
        "format": "damr-merged-1", "doc_id": doc.doc_id,
        "source_doc_id": doc.source_doc_id, "corpus": doc.corpus,
        "split": doc.split, "synthetic": doc.synthetic,
        "tokens": list(doc.tokens), "token_sentence_ids": list(doc.token_sentence_ids),
        "nodes": nodes,
        "edges": [entry["edge"] for entry in edge_records.values()],
        "edge_provenance": list(edge_records.values()),
        "attributes": [entry["attribute"] for entry in attribute_records.values()],
        "attribute_provenance": list(attribute_records.values()),
        "roots": roots,
        "root_provenance": [
            {"sentence_id": sentence["id"], "original_root": sentence["root"], "root": root}
            for sentence, root in zip(doc.raw["sentences"], roots)
        ],
        "node_map": node_map, "coreference_clusters": chains,
        "implicit_roles": implicit_roles,
        "unresolved_implicit_roles": [deepcopy(slot) for slot in implicit_roles if slot["status"] == "unresolved"],
        "source_sentences": source_sentences,
    }
