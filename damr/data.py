from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path


TYPE_NAMES = ("func", "ent", "ver", "ver0", "ver1", "ver2")
KINDS = ("entity", "event")


@dataclass(frozen=True)
class Mention:
    id: str
    start: int
    end: int
    kind: str


@dataclass
class Document:
    raw: dict
    doc_id: str
    source_doc_id: str
    corpus: str
    split: str
    synthetic: bool
    tokens: list[str]
    token_sentence_ids: list[int]
    node_ids: list[str]
    concepts: list[str]
    node_sentence_ids: list[int]
    node_alignments: list[list[int]]
    roots: list[int]
    edges: list[tuple[int, int]]
    speakers: list[str]
    node_types: list[int]
    gold_clusters: list[list[int]] | None
    text_mentions: list[Mention]
    text_clusters: dict[str, list[list[str]]] | None
    teacher_mentions: list[Mention]
    teacher_clusters: dict[str, list[list[str]]] | None

    @classmethod
    def from_dict(cls, raw):
        validate_document(raw)
        tokens, token_sids, nodes, node_sids, alignments, speakers, roots, edges = [], [], [], [], [], [], [], []
        offsets = {}
        for sid, sentence in enumerate(raw["sentences"]):
            offsets[sentence["id"]] = len(tokens)
            offset = len(tokens)
            tokens.extend(sentence["tokens"])
            token_sids.extend([sid] * len(sentence["tokens"]))
            for node in sentence["nodes"]:
                nodes.append(node)
                node_sids.append(sid)
                alignments.append([offset + i for i in node.get("align", [])])
                speakers.append(sentence.get("speaker", "unknown"))
        indices = {node["id"]: i for i, node in enumerate(nodes)}
        for sentence in raw["sentences"]:
            roots.append(indices[sentence["root"]])
            edges.extend((indices[a], indices[b]) for a, _, b in sentence["edges"] if a != b)
        def mentions(section):
            return [Mention(m["id"], offsets[m["sentence_id"]] + m["start"], offsets[m["sentence_id"]] + m["end"], m["kind"]) for m in raw.get(section, {}).get("mentions", [])]
        return cls(
            raw=raw, doc_id=raw["doc_id"], source_doc_id=raw["source_doc_id"],
            corpus=raw["corpus"], split=raw["split"], synthetic=raw.get("synthetic", False),
            tokens=tokens, token_sentence_ids=token_sids,
            node_ids=[n["id"] for n in nodes], concepts=[n["concept"] for n in nodes],
            node_sentence_ids=node_sids, node_alignments=alignments, roots=roots,
            edges=edges, speakers=speakers,
            node_types=[TYPE_NAMES.index(n["type"]) if "type" in n else -100 for n in nodes],
            gold_clusters=[[indices[n] for n in c] for c in raw["amr_clusters"]] if "amr_clusters" in raw else None,
            text_mentions=mentions("text_gold"), text_clusters=raw.get("text_gold", {}).get("clusters"),
            teacher_mentions=mentions("teacher"), teacher_clusters=raw.get("teacher", {}).get("clusters"),
        )


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _string(value):
    return isinstance(value, str) and bool(value.strip())


def _index(value):
    return isinstance(value, int) and not isinstance(value, bool)


def validate_document(raw):
    _require(isinstance(raw, dict), "A document must be a JSON object")
    _require(raw.get("format") == "damr-1", "format must be damr-1")
    for key in ("doc_id", "source_doc_id", "corpus"):
        _require(_string(raw.get(key)), f"{key} must be a nonempty string")
    _require(raw.get("split") in {"train", "dev", "test", "pretrain", "predict"}, "Invalid split")
    _require(isinstance(raw.get("synthetic", False), bool), "synthetic must be boolean")
    sentences = raw.get("sentences")
    _require(isinstance(sentences, list) and bool(sentences), "sentences must be a nonempty list")
    all_nodes, sent_by_id = {}, {}
    for sentence in sentences:
        _require(isinstance(sentence, dict), "Each sentence must be an object")
        sid = sentence.get("id")
        _require(_string(sid) and sid not in sent_by_id, "Sentence IDs must be unique nonempty strings")
        sent_by_id[sid] = sentence
        tokens = sentence.get("tokens")
        _require(isinstance(tokens, list) and bool(tokens) and all(_string(t) for t in tokens), f"{sid}: tokens must be nonempty strings")
        _require(_string(sentence.get("speaker", "unknown")), f"{sid}: invalid speaker")
        nodes = sentence.get("nodes")
        _require(isinstance(nodes, list) and bool(nodes), f"{sid}: nodes must be nonempty")
        local_nodes = {}
        for node in nodes:
            _require(isinstance(node, dict), f"{sid}: node must be an object")
            nid = node.get("id")
            _require(_string(nid) and nid not in all_nodes, "Node IDs must be document-unique")
            _require(_string(node.get("concept")), f"{nid}: missing concept")
            _require("type" not in node or node["type"] in TYPE_NAMES, f"{nid}: invalid six-way type")
            align = node.get("align", [])
            _require(isinstance(align, list) and all(_index(i) and 0 <= i < len(tokens) for i in align), f"{nid}: align uses sentence-local zero-based token indices")
            _require(len(align) == len(set(align)), f"{nid}: duplicate alignment")
            all_nodes[nid] = node
            local_nodes[nid] = node
        _require(_string(sentence.get("root")) and sentence["root"] in local_nodes, f"{sid}: root is not a local node")
        _require(isinstance(sentence.get("edges"), list), f"{sid}: edges must be a list")
        for edge in sentence["edges"]:
            _require(isinstance(edge, list) and len(edge) == 3, f"{sid}: edge format is [source, :relation, target]")
            a, relation, b = edge
            _require(_string(a) and _string(b) and a in local_nodes and b in local_nodes, f"{sid}: dangling or cross-sentence structural edge")
            _require(_string(relation) and relation.startswith(":"), f"{sid}: relation must start with ':'")
        for node in nodes:
            role = node.get("implicit_role")
            if "implicit_role" not in node:
                if node.get("type") not in {"ver0", "ver1", "ver2"}:
                    continue
                role = {"parent": node["id"], "role": "ARG" + node["type"][-1]}
            _require(isinstance(role, dict) and _string(role.get("parent")) and role["parent"] in local_nodes and _string(role.get("role")) and role["role"] in {"ARG0", "ARG1", "ARG2"}, f"{node['id']}: invalid implicit_role")
            _require(role["parent"] == node["id"], "An implicit-role label reuses its parent predicate's node; do not add virtual graph nodes")
            expected = "ver" + role["role"][-1]
            _require(node.get("type", expected) == expected, "Implicit arguments use ver0/ver1/ver2 on their parent predicate")
            _require(not any((a == role["parent"] and r == ":" + role["role"])
                             or (b == role["parent"] and r == ":" + role["role"] + "-of")
                             for a, r, b in sentence["edges"]), "An implicit role cannot duplicate an explicit argument")
    if "amr_clusters" in raw:
        clusters = raw["amr_clusters"]
        _require(isinstance(clusters, list), "amr_clusters must be a list; omit it for unlabeled prediction")
        seen = set()
        for cluster in clusters:
            _require(isinstance(cluster, list) and bool(cluster), "Empty AMR clusters are not permitted")
            for nid in cluster:
                _require(_string(nid) and nid in all_nodes and nid not in seen, "Unknown or multiply clustered AMR node")
                _require(all_nodes[nid].get("type") != "func", "A gold coreference mention cannot have type func")
                seen.add(nid)
    for section in ("text_gold", "teacher"):
        if section not in raw:
            continue
        content = raw[section]
        _require(isinstance(content, dict) and isinstance(content.get("mentions"), list), f"{section}: mentions must be a list")
        mentions = {}
        for m in content["mentions"]:
            _require(isinstance(m, dict), f"{section}: mention must be an object")
            mid, sid = m.get("id"), m.get("sentence_id")
            _require(_string(mid) and mid not in mentions, f"{section}: duplicate/missing mention ID")
            _require(_string(sid) and sid in sent_by_id, f"{mid}: unknown sentence_id")
            start, end = m.get("start"), m.get("end")
            _require(_index(start) and _index(end) and 0 <= start < end <= len(sent_by_id[sid]["tokens"]), f"{mid}: span must be sentence-local [start, end), zero-based")
            _require(m.get("kind") in KINDS, f"{mid}: kind must be entity or event")
            if "text" in m:
                _require(m["text"] == " ".join(sent_by_id[sid]["tokens"][start:end]), f"{mid}: text does not match token span")
            mentions[mid] = m
        clusters = content.get("clusters")
        _require(isinstance(clusters, dict) and set(clusters) == set(KINDS), f"{section}: clusters must contain entity and event lists")
        seen = set()
        for kind in KINDS:
            _require(isinstance(clusters[kind], list), f"{section}.{kind}: clusters must be a list")
            for cluster in clusters[kind]:
                _require(isinstance(cluster, list) and bool(cluster), "Text clusters must be nonempty")
                for mid in cluster:
                    _require(_string(mid) and mid in mentions and mid not in seen, "Unknown or multiply clustered textual mention")
                    _require(mentions[mid]["kind"] == kind, "Entity and event chains must not mix")
                    seen.add(mid)


def read_documents(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        records = json.loads(text)
        records = records if isinstance(records, list) else [records]
    docs = [Document.from_dict(record) for record in records]
    _require(bool(docs), f"{path}: dataset is empty")
    _require(len({d.doc_id for d in docs}) == len(docs), f"{path}: duplicate doc_id")
    return docs


def write_documents(documents, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [d.raw if isinstance(d, Document) else d for d in documents]
    for record in records:
        validate_document(record)
    if path.suffix == ".jsonl":
        text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    else:
        text = json.dumps(records[0] if len(records) == 1 else records, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")


def project_teacher(doc, cross_sentence_only=False):
    if doc.teacher_clusters is None:
        raise ValueError(f"{doc.doc_id}: teacher predictions are required; missing is not the same as empty predictions")
    by_token = [[] for _ in doc.tokens]
    for node, aligned in enumerate(doc.node_alignments):
        for token in aligned:
            by_token[token].append(node)
    mapped = {m.id: {node for token in range(m.start, m.end) for node in by_token[token]} for m in doc.teacher_mentions}
    result = {kind: set() for kind in KINDS}
    for kind in KINDS:
        for cluster in doc.teacher_clusters[kind]:
            for left, right in combinations(cluster, 2):
                for a, b in product(mapped[left], mapped[right]):
                    if a != b and (not cross_sentence_only or doc.node_sentence_ids[a] != doc.node_sentence_ids[b]):
                        result[kind].add((min(a, b), max(a, b)))
    return result


def structural_edges(doc, connect_roots=True):
    edges = {(min(a, b), max(a, b)) for a, b in doc.edges if a != b}
    if connect_roots:
        edges.update((min(a, b), max(a, b)) for a, b in zip(doc.roots, doc.roots[1:]) if a != b)
    return edges


def check_training_split(documents, expected):
    for doc in documents:
        if doc.split != expected:
            raise ValueError(f"{doc.doc_id}: expected split={expected}, got {doc.split}")
        if doc.corpus.casefold() in {"lp", "little prince", "little-prince"}:
            raise ValueError("LP is a held-out cross-domain test set; do not train or pretrain on it")


def check_disjoint(training, heldout):
    for left in training:
        for right in heldout:
            if (left.doc_id == right.doc_id or left.source_doc_id == right.source_doc_id
                    or tuple(left.tokens) == tuple(right.tokens)):
                raise ValueError(f"Data leakage: {left.doc_id} overlaps held-out {right.doc_id}")


@dataclass
class Vocabulary:
    concepts: dict[str, int]
    chars: dict[str, int]
    tokens: dict[str, int]

    @classmethod
    def build(cls, documents):
        documents = list(documents)
        def table(values):
            return {value: index for index, value in enumerate(["<pad>", "<unk>"] + sorted(set(values) - {"<pad>", "<unk>"}))}
        return cls(table(c for d in documents for c in d.concepts),
                   table(ch for d in documents for c in d.concepts for ch in c),
                   table(t for d in documents for t in d.tokens))

    def to_dict(self):
        return {"concepts": self.concepts, "chars": self.chars, "tokens": self.tokens}

    @classmethod
    def from_dict(cls, value):
        return cls(**value)
