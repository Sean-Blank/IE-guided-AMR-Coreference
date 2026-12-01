"""Preserve source annotations without inventing tokenization or six-way types; reject unrepresentable role collisions."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import penman
from penman.models.amr import model as AMR_MODEL
from penman.models.noop import model as SURFACE_MODEL
from penman.surface import Alignment, alignments, role_alignments

from .data import Document, TYPE_NAMES, validate_document


_HEADER = re.compile(r"(?:^|\s)::([A-Za-z][\w-]*)\s*")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _string(value, reference):
    _require(isinstance(value, str) and bool(value.strip()), f"{reference}: expected a nonempty string")
    return value


def _integer(value, reference):
    _require(isinstance(value, int) and not isinstance(value, bool), f"{reference}: expected an integer")
    return value


def _index(value, size, reference):
    value = _integer(value, reference)
    _require(0 <= value < size, f"{reference}: index {value} outside [0, {size})")
    return value


def _headers(text):
    result = {}
    for line in text.splitlines():
        if not line.lstrip().startswith("#"):
            continue
        matches = list(_HEADER.finditer(line.lstrip()[1:]))
        content = line.lstrip()[1:]
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            key, value = match.group(1), content[match.end():end].strip()
            _require(key not in result or result[key] == value, f"Conflicting ::{key} headers")
            result[key] = value
    return result


def _baseline_headers(value):
    _string(value, "baseline id_info")
    return _headers("# " + (value if value.lstrip().startswith("::id") else "::id " + value))


def _tokens(value, reference):
    # Whitespace separates the already-tokenized source; punctuation is NOT split.
    result = value.split() if isinstance(value, str) else deepcopy(value)
    _require(isinstance(result, list) and bool(result), f"{reference}: tokens must be a nonempty list or tokenized string")
    for token in result:
        _string(token, reference)
    return result


def _alignment(value, token_count, reference):
    if isinstance(value, int) and not isinstance(value, bool) and value == -1:
        return []
    values = value if isinstance(value, list) else [value]
    result = []
    for item in values:
        if isinstance(item, str) and re.fullmatch(r"[0-9]+", item):
            item = int(item)
        result.append(_index(item, token_count, reference))
    _require(len(result) == len(set(result)), f"{reference}: duplicate token alignment")
    return result


def _edge(source, relation, target):
    _string(relation, "edge relation")
    role = relation if relation.startswith(":") else ":" + relation
    _require(not any(c.isspace() for c in role) and len(role) > 1, "Invalid edge relation")
    return AMR_MODEL.deinvert((source, AMR_MODEL.canonicalize_role(role), target))


def _decode(text, reference):
    _string(text, f"{reference}: PENMAN")
    try:
        graphs = list(penman.iterdecode(text, model=SURFACE_MODEL))
    except (penman.exceptions.PenmanError, ValueError, IndexError) as exc:
        raise ValueError(f"{reference}: invalid PENMAN: {exc}") from exc
    _require(len(graphs) == 1, f"{reference}: expected exactly one PENMAN graph")
    graph = graphs[0]
    instances = graph.instances()
    variables = [triple.source for triple in instances]
    _require(bool(variables) and len(variables) == len(set(variables)), f"{reference}: duplicate or missing variable/concept declarations")
    for triple in instances:
        _string(triple.target, f"{reference}/{triple.source}: concept")
    _require(graph.top in variables, f"{reference}: invalid graph root")
    return graph


def _semantic_edge(triple):
    source, role, target = _edge(*triple)
    # Match equivalent AMR spellings without changing the retained source roles.
    return (target, ":mod", source) if role == ":domain" else (source, role, target)


def _variable_map(graph, concepts, edges, root, ids, reference):
    """Recover variable identities from labeled topology; reject ambiguity rather than guessing list order."""
    instances = {triple.source: triple.target for triple in graph.instances()}
    _require(len(instances) == len(concepts), f"{reference}: concept count differs from PENMAN variable count; attribute-expanded nodes are unsupported")
    native_edges = Counter(_semantic_edge(tuple(triple)) for triple in graph.edges())
    baseline_edges = Counter(_semantic_edge(triple) for triple in edges)
    _require(sum(native_edges.values()) == len(edges), f"{reference}: baseline edges do not match the PENMAN graph")
    variables = list(instances)

    def signature(node, edge_counts, names):
        result = Counter()
        for (a, role, b), count in edge_counts.items():
            if a == node:
                result[("out", role, names[b].casefold())] += count
            if b == node:
                result[("in", role, names[a].casefold())] += count
        return result

    native_signatures = {v: signature(v, native_edges, instances) for v in variables}
    baseline_signatures = {i: signature(i, baseline_edges, concepts) for i in range(len(concepts))}
    roles = {edge[1] for edge in native_edges}
    candidates = {}
    for index, concept in enumerate(concepts):
        hint = ids[index] if ids is not None else None
        candidates[index] = [v for v in variables
                             if instances[v].casefold() == concept.casefold()
                             and (hint is None or v == hint)
                             and ((index == root) == (v == graph.top))
                             and baseline_signatures[index] == native_signatures[v]]
        _require(bool(candidates[index]), f"{reference}/n{index}: cannot match baseline concept/edges to a PENMAN variable")
    solutions = []
    assignments = {}
    used = set()

    def search():
        if len(solutions) >= 2:
            return
        if len(assignments) == len(concepts):
            mapped = Counter((assignments[a], role, assignments[b]) for a, role, b in baseline_edges.elements())
            if mapped == native_edges:
                solutions.append(dict(assignments))
            return
        remaining = [i for i in candidates if i not in assignments]
        index = min(remaining, key=lambda i: len([v for v in candidates[i] if v not in used]))
        for variable in candidates[index]:
            if variable in used:
                continue
            pairs = list(assignments.items()) + [(index, variable)]
            if any(baseline_edges[(index, role, j)] != native_edges[(variable, role, v)]
                   or baseline_edges[(j, role, index)] != native_edges[(v, role, variable)]
                   for j, v in pairs for role in roles):
                continue
            assignments[index] = variable
            used.add(variable)
            search()
            used.remove(variable)
            del assignments[index]
            if len(solutions) >= 2:
                break

    search()
    _require(bool(solutions), f"{reference}: baseline graph and original PENMAN disagree")
    _require(len(solutions) == 1, f"{reference}: ambiguous baseline variable mapping; supply variables or node_ids ending in ::variable")
    return solutions[0]


def _type(value, reference):
    if value is None or (isinstance(value, int) and not isinstance(value, bool) and value == -100):
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        _require(0 <= value < len(TYPE_NAMES), f"{reference}: invalid six-way type index")
        return TYPE_NAMES[value]
    _require(isinstance(value, str) and value in TYPE_NAMES, f"{reference}: expected one of {TYPE_NAMES}")
    return value


def _set_type(node, value, reference):
    value = _type(value, reference)
    if value is None:
        return
    _require("type" not in node or node["type"] == value, f"{reference}: conflicting six-way types for {node['id']}")
    node["type"] = value
    if value in {"ver0", "ver1", "ver2"}:
        role = {"parent": node["id"], "role": "ARG" + value[-1]}
        _require(node.get("implicit_role", role) == role, f"{reference}: conflicting implicit roles for {node['id']}")
        node["implicit_role"] = role


def _apply_types(raw, labels):
    if labels is None:
        return
    _require(isinstance(labels, dict) and all(isinstance(key, str) and key.strip() and isinstance(value, dict) for key, value in labels.items()),
             "type_labels must map doc_id to node_id -> six-way class")
    selected = labels.get(raw["doc_id"], {})
    _require(isinstance(selected, dict), f"{raw['doc_id']}: type_labels entry must be a node-ID mapping")
    nodes = {n["id"]: n for s in raw["sentences"] for n in s["nodes"]}
    for nid, value in selected.items():
        _require(nid in nodes, f"{raw['doc_id']}: type_labels references unknown node {nid!r}")
        _set_type(nodes[nid], value, f"{raw['doc_id']}: type_labels[{nid!r}]")


def _claim(node, role, chain, reference, claimed, sentence):
    nid = node["id"]
    if nid in claimed:
        previous_role, previous_chain, previous_ref = claimed[nid]
        raise ValueError(f"{reference}: conflicting reference {nid}; {previous_ref} already uses "
                         f"{previous_role or 'explicit mention'} in {previous_chain}, now "
                         f"{role or 'explicit mention'} in {chain}. One six-class node cannot "
                         "be both explicit and implicit, have two roles, or occur twice/in two chains.")
    existing = node.get("implicit_role")
    if role is None:
        _require(existing is None, f"{reference}: conflicting explicit mention and implicit role for {nid}")
    else:
        _require(role in {"ARG0", "ARG1", "ARG2"}, f"{reference}: unsupported implicit {role}; the paper's six-class head supports only ARG0/ARG1/ARG2 (no ARG3+)")
        slot = {"parent": nid, "role": role}
        _require(existing is None or existing == slot, f"{reference}: conflicting implicit roles for {nid}")
        expected = "ver" + role[-1]
        _require(node.get("type", expected) == expected, f"{reference}: implicit {role} conflicts with six-way type {node.get('type')} for {nid}")
        _require(not any(a == nid and r == ":" + role for a, r, _ in sentence["edges"]), f"{reference}: implicit {role} for {nid} duplicates an explicit argument")
        node["implicit_role"] = slot
    _require(node.get("type") != "func", f"{reference}: functional node {nid} cannot be a gold coreference mention")
    claimed[nid] = (role, chain, reference)
    return nid


def _finish(raw):
    missing = [n["id"] for s in raw["sentences"] for n in s["nodes"] if "type" not in n]
    if missing:
        raw["metadata"].setdefault("annotation_requirements", {})["six_way_types"] = {
            "missing_node_ids": missing,
            "reason": "Annotate func/ent/ver/ver0/ver1/ver2 explicitly. Baseline five-way labels, predicate suffixes, and cluster membership are not six-way gold labels.",
        }
    raw["metadata"]["unaligned_node_ids"] = [n["id"] for s in raw["sentences"] for n in s["nodes"] if not n["align"]]
    return Document.from_dict(raw)


def _attributes(graph, variable_ids):
    return [[variable_ids[t.source], t.role, t.target] for t in graph.attributes()]


def import_baseline(path, corpus, split, type_labels=None) -> list[Document]:
    """Preserve baseline indices and provenance; only explicit six-way annotations supply node types."""
    records = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    _require(isinstance(records, list) and bool(records), "Baseline input must be a nonempty JSON array")
    results, seen_docs = [], set()
    for record in records:
        _require(isinstance(record, dict), "Baseline document must be an object")
        doc_id = _string(record.get("doc_id"), "baseline doc_id")
        _require(doc_id not in seen_docs, f"Duplicate baseline doc_id: {doc_id}")
        seen_docs.add(doc_id)
        source_metadata = record.get("metadata", {})
        _require(isinstance(source_metadata, dict), f"{doc_id}: metadata must be an object")
        data = record.get("data")
        _require(isinstance(data, list) and bool(data), f"{doc_id}: data must be a nonempty list")
        raw = {"format": "damr-1", "doc_id": doc_id,
               "source_doc_id": record.get("source_doc_id", source_metadata.get("source_doc_id", doc_id)),
               "synthetic": record.get("synthetic", source_metadata.get("synthetic", False)),
               "corpus": corpus, "split": split, "sentences": [],
               "metadata": {"source_format": "baseline", "source_metadata": deepcopy(source_metadata),
                            "baseline": {k: deepcopy(v) for k, v in record.items() if k not in {"data", "cluster"}}}}
        seen_ids = set()
        for sent_index, source in enumerate(data):
            ref = f"{doc_id}/data[{sent_index}]"
            _require(isinstance(source, dict), f"{ref}: sentence must be an object")
            header = _baseline_headers(source.get("id_info"))
            sid = _string(header.get("id"), f"{ref}: sentence id")
            _require(sid not in seen_ids, f"{ref}: duplicate sentence ID {sid}")
            seen_ids.add(sid)
            tokens = _tokens(source.get("token"), ref)
            concepts = source.get("concept")
            _require(isinstance(concepts, list) and bool(concepts), f"{ref}: concept must be a nonempty list")
            for concept in concepts:
                _string(concept, f"{ref}: concept")
            for key, size in (("token_len", len(tokens)), ("concept_len", len(concepts))):
                if key in source:
                    _require(_integer(source[key], ref + "/" + key) == size, f"{ref}: {key} does not match actual count {size}")
            alignment = source.get("alignment")
            _require(isinstance(alignment, list) and len(alignment) == len(concepts), f"{ref}: alignment count must match concept count")
            ids = source.get("node_ids", [f"{sid}/n{i}" for i in range(len(concepts))])
            _require(isinstance(ids, list) and len(ids) == len(concepts), f"{ref}: node_ids count must match concepts")
            for nid in ids:
                _string(nid, ref + "/node_ids")
            _require(len(set(ids)) == len(ids), f"{ref}: duplicate node IDs")
            root = _index(source.get("root", 0), len(concepts), ref + "/root")
            edges = []
            _require(isinstance(source.get("edge"), list), f"{ref}: edge must be a list")
            for ei, entry in enumerate(source["edge"]):
                er = f"{ref}/edge[{ei}]"
                _require(isinstance(entry, list) and len(entry) == 3, f"{er}: expected [relation, source, target]")
                relation, a, b = entry
                edges.append(_edge(_index(a, len(concepts), er), relation, _index(b, len(concepts), er)))
            nodes = [{"id": nid, "concept": concept, "align": _alignment(alignment[i], len(tokens), f"{ref}/alignment[{i}]"),
                      "metadata": {"baseline_index": i}}
                     for i, (nid, concept) in enumerate(zip(ids, concepts))]
            sentence = {"id": sid, "tokens": tokens, "speaker": source.get("speaker", header.get("speaker", "unknown")),
                        "root": ids[root], "nodes": nodes, "edges": [[ids[a], role, ids[b]] for a, role, b in edges],
                        "metadata": {"baseline_index": sent_index, "baseline": deepcopy(source), "headers": header}}
            if "amr" in source:
                graph = _decode(source["amr"], ref)
                hints = source.get("variables")
                if hints is not None:
                    _require(isinstance(hints, list) and len(hints) == len(nodes) and all(isinstance(v, str) for v in hints), f"{ref}: variables must match concept count")
                elif "node_ids" in source:
                    variables = set(graph.variables())
                    hints = [nid.rsplit("::", 1)[-1] if "::" in nid and nid.rsplit("::", 1)[-1] in variables else None for nid in ids]
                mapping = _variable_map(graph, concepts, edges, root, hints, ref)
                variable_ids = {var: ids[i] for i, var in mapping.items()}
                for i, node in enumerate(nodes):
                    node["variable"] = mapping[i]
                    node["metadata"]["variable"] = mapping[i]
                sentence["penman"] = source["amr"]
                sentence["attributes"] = _attributes(graph, variable_ids)
                sentence["metadata"]["penman"] = source["amr"]
                sentence["metadata"]["attributes"] = deepcopy(sentence["attributes"])
            if "concept_type" in source:
                values = source["concept_type"]
                _require(isinstance(values, list) and len(values) == len(nodes), f"{ref}: concept_type count must match concepts")
                schema = source.get("type_schema", record.get("type_schema"))
                if schema == "damr-six-way" or any(isinstance(value, str) for value in values):
                    for node, value in zip(nodes, values):
                        _set_type(node, value, ref + "/concept_type")
                else:
                    _require(all(value is None or (isinstance(value, int) and not isinstance(value, bool) and value in {-100, -1, 0, 1, 2, 3, 4}) for value in values), f"{ref}: invalid legacy five-way labels; mark six-way indices with type_schema='damr-six-way'")
            if "implicit_roles" in source:
                slots = source["implicit_roles"]
                _require(isinstance(slots, list) and len(slots) == len(nodes), f"{ref}: implicit_roles must have one optional role per concept")
                for node, role in zip(nodes, slots):
                    if role is None:
                        continue
                    _require(isinstance(role, str) and role in {"ARG0", "ARG1", "ARG2"}, f"{ref}: unsupported implicit role")
                    slot = {"parent": node["id"], "role": role}
                    _require(node.get("implicit_role", slot) == slot, f"{ref}: conflicting implicit roles")
                    node["implicit_role"] = slot
            raw["sentences"].append(sentence)
        _apply_types(raw, type_labels)
        if "cluster" in record:
            clusters = record["cluster"]
            _require(isinstance(clusters, list), f"{doc_id}: cluster must be a list")
            raw["amr_clusters"] = []
            claimed = {}
            for ci, cluster in enumerate(clusters):
                cr = f"{doc_id}/cluster[{ci}]"
                _require(isinstance(cluster, list) and bool(cluster), f"{cr}: empty or invalid cluster")
                members = []
                for mi, mention in enumerate(cluster):
                    mr = f"{cr}[{mi}]"
                    _require(isinstance(mention, list) and len(mention) == 3, f"{mr}: expected [sentence, node, roleTag]")
                    si, ni, tag = mention
                    sentence = raw["sentences"][_index(si, len(data), mr + "/sentence")]
                    node = sentence["nodes"][_index(ni, len(sentence["nodes"]), mr + "/node")]
                    _integer(tag, mr + "/roleTag")
                    _require(tag in {-1, 0, 1, 2}, f"{mr}: unsupported roleTag {tag}; -1 is explicit and only ARG0/ARG1/ARG2 (0/1/2) are supported, not ARG3+")
                    role = None if tag == -1 else f"ARG{tag}"
                    members.append(_claim(node, role, cr, mr, claimed, sentence))
                raw["amr_clusters"].append(members)
        results.append(_finish(raw))
    return results


def _penman_blocks(text):
    """Keep source spelling while finding graph boundaries outside strings."""
    pending, graph_lines = [], []
    depth, quoted, escaped = 0, False, False
    for line_number, line in enumerate(text.splitlines(keepends=True), 1):
        if not graph_lines and (not line.strip() or line.lstrip().startswith("#")):
            pending.append(line)
            continue
        if not graph_lines:
            _require(line.lstrip().startswith("("), f"AMR line {line_number}: expected a PENMAN graph")
        graph_lines.append(line)
        for char in line:
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char == "#":
                break
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                _require(depth >= 0, f"AMR line {line_number}: unbalanced parentheses")
        if depth == 0 and not quoted:
            yield "".join(pending), "".join(graph_lines).rstrip("\r\n")
            pending, graph_lines = [], []
    _require(not graph_lines and depth == 0 and not quoted, "Incomplete PENMAN graph at end of input")
    _require(not _headers("".join(pending)), "AMR metadata at end of input has no graph")


def _tag(element):
    return element.tag.rsplit("}", 1)[-1]


def _native_sentence(sid, headers, original, header_text, xml_sentence):
    _require("tok" in headers, f"{sid}: missing ::tok tokenization. Supply the original tokenized/aligned AMR; ::snt is not silently retokenized and no aligner is fabricated.")
    tokens = _tokens(headers["tok"], f"{sid}/::tok")
    graph = _decode(original, sid)
    variable_ids = {t.source: f"{sid}::{t.source}" for t in graph.instances()}
    surface_align = alignments(graph)
    node_align = {v: [] for v in variable_ids}
    for triple, alignment in surface_align.items():
        values = _alignment(list(alignment.indices), len(tokens), f"{sid}: alignment {triple}")
        variable = triple[0] if triple[1] == ":instance" else triple[2]
        if variable in node_align:
            node_align[variable].extend(values)
    nodes = [{"id": variable_ids[t.source], "variable": t.source, "concept": t.target,
              "align": sorted(set(node_align[t.source])), "metadata": {"variable": t.source}}
             for t in graph.instances()]
    if "node_types" in headers:
        try:
            values = json.loads(headers["node_types"])
        except json.JSONDecodeError as exc:
            raise ValueError(f"{sid}: ::node_types must be a JSON object") from exc
        _require(isinstance(values, dict) and set(values) <= set(variable_ids), f"{sid}: ::node_types must map existing AMR variables to six-way classes")
        for node in nodes:
            variable = node["metadata"]["variable"]
            if variable in values:
                _set_type(node, values[variable], f"{sid}/::node_types/{variable}")
    edges = [_edge(*triple) for triple in graph.edges()]
    neighbors = {variable: [] for variable in variable_ids}
    for source, _, target in edges:
        neighbors[source].append(target)
        neighbors[target].append(source)
    order, seen = [graph.top], {graph.top}
    for variable in order:
        for neighbor in neighbors[variable]:
            if neighbor not in seen:
                order.append(neighbor)
                seen.add(neighbor)
    _require(len(order) == len(nodes), f"{sid}: disconnected sentence graph")
    # Antecedent distances and contextual concept features depend on the baselines' BFS ordering.
    rank = {variable_ids[variable]: i for i, variable in enumerate(order)}
    nodes.sort(key=lambda node: rank[node["id"]])
    attrs = _attributes(graph, variable_ids)
    role_alignment = []
    for triple, alignment in role_alignments(graph).items():
        role_alignment.append({"triple": list(triple), "align": _alignment(list(alignment.indices), len(tokens), f"{sid}: role alignment")})
    sentence = {"id": sid, "tokens": tokens, "nodes": nodes,
                "speaker": xml_sentence.attrib.get("speaker", headers.get("speaker", "unknown")),
                "root": variable_ids[graph.top],
                "edges": [[variable_ids[a], role, variable_ids[b]] for a, role, b in edges],
                "penman": original, "attributes": attrs,
                "metadata": {"headers": headers, "penman": original, "attributes": deepcopy(attrs),
                             "penman_source": header_text + original, "xml": dict(xml_sentence.attrib),
                             "surface_alignments": [{"triple": list(t), "align": list(a.indices)} for t, a in surface_align.items()],
                             "role_alignments": role_alignment}}
    return sentence


def import_msamr(amr_path, xml_path, corpus, split, type_labels=None) -> Document:
    """Import one XML-ordered document with original tokenization, alignments, constants and nonidentity provenance."""
    text = Path(amr_path).read_text(encoding="utf-8-sig")
    xml_text = Path(xml_path).read_text(encoding="utf-8-sig")
    _require("<!ENTITY" not in xml_text.upper(), "XML entity declarations are unsupported")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid MS-AMR XML: {exc}") from exc
    groups = [e for e in root.iter() if _tag(e) == "sentences"]
    _require(len(groups) == 1, "import_msamr expects one XML sentences/document group")
    group = groups[0]
    entries = [e for e in group if _tag(e) in {"amr", "sentence"}]
    _require(bool(entries), "XML document has no sentence entries")
    _require(len(entries) == len(group), "Unsupported XML sentence entry")
    sentence_ids = [_string(e.attrib.get("id"), "XML sentence ID") for e in entries]
    _require(len(set(sentence_ids)) == len(sentence_ids), "XML has duplicate sentence IDs")
    if any("order" in e.attrib for e in entries):
        _require(all("order" in e.attrib and re.fullmatch(r"[0-9]+", e.attrib["order"]) for e in entries), "XML sentence orders must all be nonnegative integers, or all omitted")
        _require(len({int(e.attrib["order"]) for e in entries}) == len(entries), "XML has duplicate sentence orders")
        entries.sort(key=lambda e: int(e.attrib["order"]))
    sources = {}
    for header_text, original in _penman_blocks(text):
        header = _headers(header_text)
        sid = _string(header.get("id"), "PENMAN ::id")
        _require(sid not in sources, f"Duplicate PENMAN sentence ID {sid}")
        sources[sid] = (header, original, header_text)
    _require(set(sentence_ids) <= set(sources), f"XML references missing AMR sentences: {sorted(set(sentence_ids) - set(sources))}")
    doc_id = group.attrib.get("docid", root.attrib.get("docid", Path(xml_path).stem))
    selected_headers = [sources[e.attrib["id"]][0] for e in entries]
    source_ids = {h["source_doc_id"] for h in selected_headers if "source_doc_id" in h}
    source_ids.update(e.attrib["source_doc_id"] for e in (root, group) if "source_doc_id" in e.attrib)
    _require(len(source_ids) <= 1, "Conflicting source_doc_id values in one XML document")
    synthetic_values = {h["synthetic"] for h in selected_headers if "synthetic" in h}
    synthetic_values.update(e.attrib["synthetic"] for e in (root, group) if "synthetic" in e.attrib)
    _require(synthetic_values <= {"true", "false"} and len(synthetic_values) <= 1, "synthetic must be consistently true or false in AMR headers and XML")
    raw = {"format": "damr-1", "doc_id": doc_id, "source_doc_id": next(iter(source_ids), doc_id),
           "synthetic": synthetic_values == {"true"}, "corpus": corpus, "split": split,
           "sentences": [_native_sentence(e.attrib["id"], *sources[e.attrib["id"]], e) for e in entries],
           "metadata": {"source_format": "msamr", "xml": xml_text, "xml_document": dict(root.attrib),
                        "xml_sentences": dict(group.attrib), "nonidentity_relations": [], "identity_chains": []}}
    _apply_types(raw, type_labels)
    sentences = {s["id"]: s for s in raw["sentences"]}
    nodes = {s["id"]: {n["metadata"]["variable"]: n for n in s["nodes"]} for s in raw["sentences"]}
    claimed, chain_ids = {}, set()
    relation_groups = [e for e in root if _tag(e) == "relations"]
    _require(len(relation_groups) <= 1, "XML must not contain multiple relations groups")
    if relation_groups:
        raw["amr_clusters"] = []
        for section in relation_groups[0]:
            if _tag(section) not in {"identity", "singletons"}:
                raw["metadata"]["nonidentity_relations"].append(ET.tostring(section, encoding="unicode"))
                continue
            for chain in section:
                _require(_tag(chain) == "identchain", "Unsupported identity element; expected identchain")
                cid = _string(chain.attrib.get("relationid"), "XML identchain relationid")
                _require(cid not in chain_ids, f"Duplicate XML chain ID {cid}")
                chain_ids.add(cid)
                _require(len(chain) > 0, f"XML chain {cid}: empty chain")
                members = []
                for mi, mention in enumerate(chain):
                    tag = _tag(mention)
                    reference = f"{doc_id}/{cid}/{tag}[{mi}]"
                    _require(tag in {"mention", "implicitrole"}, f"{reference}: unsupported identity annotation")
                    sid = mention.attrib.get("id")
                    _require(sid in sentences, f"{reference}: unknown sentence {sid!r}")
                    variable = mention.attrib.get("variable" if tag == "mention" else "parentvariable")
                    _require(variable in nodes[sid], f"{reference}: unknown variable {sid}::{variable}")
                    node = nodes[sid][variable]
                    source_concept = mention.attrib.get("concept" if tag == "mention" else "parentconcept")
                    _require(source_concept is None or source_concept == node["concept"], f"{reference}: concept does not match {node['id']}")
                    role = None
                    if tag == "implicitrole":
                        role = mention.attrib.get("argument", "").removeprefix(":")
                        _require(role in {"ARG0", "ARG1", "ARG2"}, f"{reference}: unsupported implicit {role!r}; only ARG0/ARG1/ARG2 are representable, not ARG3+")
                    members.append(_claim(node, role, cid, reference, claimed, sentences[sid]))
                raw["amr_clusters"].append(members)
                raw["metadata"]["identity_chains"].append({"relationid": cid, "section": _tag(section), "xml": ET.tostring(chain, encoding="unicode")})
    return _finish(raw)


def _source_order(items, reference):
    indices = [item.get("metadata", {}).get("baseline_index") for item in items]
    if all(index is None for index in indices):
        return list(items)
    _require(all(isinstance(i, int) and not isinstance(i, bool) for i in indices)
             and set(indices) == set(range(len(items))), f"{reference}: original baseline indices must remain a complete zero-based permutation")
    return [item for _, item in sorted(zip(indices, items), key=lambda pair: pair[0])]


def _export_penman(sentence, nodes):
    original = sentence.get("penman", sentence.get("metadata", {}).get("baseline", {}).get("amr"))
    source = _decode(original, sentence["id"]) if original is not None else None
    hints = {n["id"]: n.get("variable", n.get("metadata", {}).get("variable", n["id"].rsplit("::", 1)[-1])) for n in nodes}
    if "attributes" in sentence:
        attributes = sentence["attributes"]
    elif source is not None:
        by_variable = {variable: nid for nid, variable in hints.items()}
        _require(len(by_variable) == len(nodes), f"{sentence['id']}: ambiguous source variables for PENMAN literals")
        _require(all(t.source in by_variable for t in source.attributes()), f"{sentence['id']}: retain node.variable to recover PENMAN-only literals")
        attributes = _attributes(source, by_variable)
    else:
        attributes = []
    _require(isinstance(attributes, list), f"{sentence['id']}: attributes must be a list")
    for triple in attributes:
        _require(isinstance(triple, list) and len(triple) == 3, "Attributes must be [source, :role, PENMAN literal] triples")
        a, role, literal = triple
        _require(isinstance(a, str) and a in hints and isinstance(role, str) and role.startswith(":"), "Invalid attribute source or relation")
        _require(isinstance(literal, str) and bool(literal), "PENMAN literals must retain their string spelling")
    reserved = {literal for _, _, literal in attributes}
    variables, used = {}, set()
    for i, node in enumerate(nodes):
        hint = hints[node["id"]]
        if not isinstance(hint, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", hint) is None or hint in used or hint in reserved:
            suffix = i
            hint = f"n{suffix}"
            while hint in used or hint in reserved:
                suffix += 1
                hint = f"n{suffix}"
        variables[node["id"]] = hint
        used.add(hint)
    triples = [(variables[n["id"]], ":instance", n["concept"]) for n in nodes]
    triples += [(variables[a], role, variables[b]) for a, role, b in sentence["edges"]]
    triples += [(variables[a], role, literal) for a, role, literal in attributes]
    graph = penman.Graph(triples, top=variables[sentence["root"]])
    if source is not None:
        # Graph edits must not be exported beside stale source PENMAN.
        concepts = {t.source: t.target.casefold() for t in graph.instances()}
        source_concepts = {t.source: t.target.casefold() for t in source.instances()}
        if (source.top == graph.top and concepts == source_concepts
                and Counter(_semantic_edge(tuple(t)) for t in source.edges()) == Counter(_semantic_edge(tuple(t)) for t in graph.edges())
                and Counter(tuple(t) for t in source.attributes()) == Counter(tuple(t) for t in graph.attributes())):
            return original, variables
    for node in nodes:
        if node.get("align"):
            triple = (variables[node["id"]], ":instance", node["concept"])
            graph.epidata[triple] = [Alignment(tuple(node["align"]), prefix="e.")]
    try:
        return penman.encode(graph, model=AMR_MODEL), variables
    except penman.exceptions.PenmanError as exc:
        raise ValueError(f"{sentence['id']}: cannot encode baseline PENMAN: {exc}") from exc


def _serialize_sentence(sentence, nodes, indices, clustered_nodes, document_type_schema):
    metadata = sentence.get("metadata", {})
    original = metadata.get("baseline", {})
    result = deepcopy(original)
    concepts = [n["concept"] for n in nodes]
    normalized_edges = [[role.removeprefix(":"), indices[a], indices[b]] for a, role, b in sentence["edges"]]
    original_edges = [list(_edge(edge[1], edge[0], edge[2])) for edge in original.get("edge", [])]
    current_edges = [[indices[a], role, indices[b]] for a, role, b in sentence["edges"]]
    result["edge"] = deepcopy(original["edge"]) if "edge" in original and original_edges == current_edges else normalized_edges
    original_headers = _baseline_headers(original["id_info"]) if "id_info" in original else {}
    if original_headers.get("id") != sentence["id"] or original_headers.get("speaker", original.get("speaker", "unknown")) != sentence.get("speaker", "unknown"):
        result["id_info"] = f"{sentence['id']} ::speaker {sentence.get('speaker', 'unknown')}"
    if "speaker" in original:
        result["speaker"] = sentence.get("speaker", "unknown")
    source_tokens = _tokens(original["token"], sentence["id"]) if "token" in original else None
    if source_tokens != sentence["tokens"]:
        result["token"] = deepcopy(sentence["tokens"]) if any(any(c.isspace() for c in t) for t in sentence["tokens"]) else " ".join(sentence["tokens"])
    result["token_len"] = len(sentence["tokens"])
    result["concept"] = concepts
    result["concept_len"] = len(nodes)
    root = indices[sentence["root"]]
    if root != 0 or "root" in original:
        result["root"] = root
    alignment = [n.get("align", []) for n in nodes]
    original_token_count = len(source_tokens) if source_tokens is not None else len(sentence["tokens"])
    original_alignment = [_alignment(value, original_token_count, sentence["id"]) for value in original.get("alignment", [])]
    result["alignment"] = deepcopy(original["alignment"]) if alignment == original_alignment else [a[0] if len(a) == 1 else (a if a else -1) for a in alignment]
    ids = [n["id"] for n in nodes]
    if "node_ids" in original or ids != [f"{sentence['id']}/n{i}" for i in range(len(nodes))]:
        result["node_ids"] = ids
    types = [n.get("type") for n in nodes]
    if any(value is not None for value in types):
        result["concept_type"] = types
    elif original.get("type_schema", document_type_schema) == "damr-six-way" or any(isinstance(value, str) for value in original.get("concept_type", [])):
        result.pop("concept_type", None)
    slots = [n.get("implicit_role", {}).get("role") for n in nodes]
    if "implicit_roles" in original or any(slot is not None and n.get("type") is None and n["id"] not in clustered_nodes for n, slot in zip(nodes, slots)):
        result["implicit_roles"] = slots
    result["amr"], variables = _export_penman(sentence, nodes)
    original_ids = original.get("node_ids", [f"{sentence['id']}/n{i}" for i in range(len(nodes))])
    if not original or "variables" in original or result["amr"] != original.get("amr") or ids != original_ids:
        result["variables"] = [variables[n["id"]] for n in nodes]
    return result


def export_baseline(documents, path):
    """Preserve baseline indices and unchanged spellings without inventing missing supervision."""
    records, doc_ids = [], set()
    for document in documents:
        _require(isinstance(document, Document), "export_baseline expects Document objects")
        raw = document.raw
        validate_document(raw)
        _require(raw["doc_id"] not in doc_ids, f"Duplicate export doc_id {raw['doc_id']}")
        doc_ids.add(raw["doc_id"])
        original = raw.get("metadata", {}).get("baseline", {})
        result = deepcopy(original)
        result["doc_id"] = raw["doc_id"]
        original_metadata = original.get("metadata", {})
        original_source_id = original.get("source_doc_id", original_metadata.get("source_doc_id", raw["doc_id"]))
        if "source_doc_id" in original or raw["source_doc_id"] != original_source_id:
            result["source_doc_id"] = raw["source_doc_id"]
        original_synthetic = original.get("synthetic", original_metadata.get("synthetic", False))
        if "synthetic" in original or raw.get("synthetic", False) != original_synthetic:
            result["synthetic"] = raw.get("synthetic", False)
        if not original and raw.get("metadata"):
            # Old trainers ignore this extension, but XML/bridging provenance must survive export.
            result["metadata"] = deepcopy(raw["metadata"])
        sentences = _source_order(raw["sentences"], raw["doc_id"])
        clustered_nodes = {nid for cluster in raw.get("amr_clusters", []) for nid in cluster}
        locations, result["data"] = {}, []
        for si, sentence in enumerate(sentences):
            nodes = _source_order(sentence["nodes"], sentence["id"])
            indices = {n["id"]: i for i, n in enumerate(nodes)}
            result["data"].append(_serialize_sentence(sentence, nodes, indices, clustered_nodes, original.get("type_schema")))
            for ni, node in enumerate(nodes):
                if "implicit_role" in node:
                    tag = int(node["implicit_role"]["role"][-1])
                elif node.get("type") in {"ver0", "ver1", "ver2"}:
                    tag = int(node["type"][-1])
                else:
                    tag = -1
                locations[node["id"]] = [si, ni, tag]
        if "amr_clusters" in raw:
            result["cluster"] = [[locations[nid] for nid in cluster] for cluster in raw["amr_clusters"]]
        records.append(result)
    _require(bool(records), "Cannot export an empty baseline dataset")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
