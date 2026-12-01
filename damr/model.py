import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig
from .data import Document, KINDS, TYPE_NAMES, Vocabulary, project_teacher, structural_edges
from .encoders import AlignmentFusion, GraphEncoder, HFWordEncoder, TinyTextEncoder


def antecedent_indices(count, limit, device=None):
    """Nearest preceding candidates, shape (N, min(limit, N-1)); -1 denotes padding."""
    width = min(limit, max(count - 1, 0))
    indices = torch.arange(count, device=device)[:, None] - torch.arange(1, width + 1, device=device)
    return indices.clamp_min(-1)


def marginal_antecedent_loss(scores, antecedents, clusters):
    """Sum logsumexp(all candidates) - logsumexp(gold set); scores[:, 0] is dummy."""
    count = scores.shape[0]
    if scores.shape != (count, antecedents.shape[1] + 1) or antecedents.shape[0] != count:
        raise ValueError("Scores must have exactly one dummy column plus the antecedent columns")
    if count == 0:
        return scores.sum() * 0
    membership = torch.full((count,), -1, dtype=torch.long, device=scores.device)
    for cluster_id, cluster in enumerate(clusters):
        membership[cluster] = cluster_id
    valid = antecedents >= 0
    matches = (membership[:, None] == membership[antecedents.clamp_min(0)])
    gold = valid & matches & (membership[:, None] >= 0)
    gold = torch.cat((~gold.any(dim=1, keepdim=True), gold), dim=1)
    allowed = torch.cat((torch.ones((count, 1), dtype=torch.bool, device=scores.device), valid), dim=1)
    logits = scores.masked_fill(~allowed, -torch.inf)
    denominator = torch.logsumexp(logits, dim=1)
    numerator = torch.logsumexp(logits.masked_fill(~gold, -torch.inf), dim=1)
    return (denominator - numerator).sum()


def decode_clusters(scores, antecedents, type_logits):
    """Decode without labels; exclude predicted func only here and omit unlinked singletons."""
    count = scores.shape[0]
    if count == 0:
        return []
    referential = type_logits.argmax(dim=-1) != TYPE_NAMES.index("func")
    valid = (antecedents >= 0) & referential[antecedents.clamp_min(0)]
    allowed = torch.cat((torch.ones((count, 1), dtype=torch.bool, device=scores.device), valid), dim=1)
    choices = scores.masked_fill(~allowed, -torch.inf).argmax(dim=-1).tolist()
    candidates = antecedents.tolist()
    referential = referential.tolist()
    parents, linked = list(range(count)), set()

    def root(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    for node, choice in enumerate(choices):
        if choice and referential[node]:
            previous = candidates[node][choice - 1]
            parents[root(node)] = root(previous)
            linked.update((node, previous))
    groups = {}
    for node in sorted(linked):
        groups.setdefault(root(node), []).append(node)
    return sorted(groups.values(), key=lambda cluster: cluster[0])


def _ffn(input_dim, output_dim, config):
    layers = []
    for _ in range(config.ffn_depth):
        layers.extend((nn.Linear(input_dim, config.ffn_hidden), nn.ReLU(), nn.Dropout(config.ffn_dropout)))
        input_dim = config.ffn_hidden
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class AntecedentScorer(nn.Module):
    """Chunked pair FFN; returned scores are (N,C+1), candidates (N,C), dummy first."""

    def __init__(self, config, representation_dim, type_size=0, enrichment=False):
        super().__init__()
        self.limit = config.max_antecedents
        self.chunk_size = config.pair_chunk_size
        self.enrichment = enrichment
        self.mention = _ffn(representation_dim + type_size, 1, config)
        self.distance = nn.Linear(1, config.feature_dim)
        self.speaker = nn.Embedding(2, config.feature_dim)
        pair_dim = 2 * representation_dim + 2 * config.feature_dim + (2 if enrichment else 0)
        self.pair = _ffn(pair_dim, 1, config)

    def _pair_chunk(self, representations, left, right, speaker_ids, links):
        distances = (left - right).to(representations.dtype)[:, None] / max(len(representations) - 1, 1)
        same_speaker = (speaker_ids[left] == speaker_ids[right]).long()
        features = [representations[left], representations[right], self.distance(distances),
                    self.speaker(same_speaker)]
        if self.enrichment:
            pairs = list(zip(right.tolist(), left.tolist()))
            features.append(representations.new_tensor([
                [float(pair in links[kind]) for kind in KINDS] for pair in pairs
            ]))
        return self.pair(torch.cat(features, dim=-1)).squeeze(-1)

    def forward(self, representations, speakers, type_posterior=None, links=None):
        count = len(representations)
        if len(speakers) != count:
            raise ValueError("Every candidate requires a speaker identity")
        if self.enrichment and links is None:
            raise ValueError("Inference enrichment requires both entity and event teacher links")
        candidates = antecedent_indices(count, self.limit, representations.device)
        dummy = representations.sum(dim=-1, keepdim=True) * 0
        if candidates.numel() == 0:
            return dummy, candidates
        unary_features = representations if type_posterior is None else torch.cat(
            (representations, type_posterior), dim=-1,
        )
        unary = self.mention(unary_features).squeeze(-1)
        speaker_vocab = {speaker: i for i, speaker in enumerate(sorted(set(speakers)))}
        speaker_ids = torch.tensor([speaker_vocab[s] for s in speakers], dtype=torch.long,
                                   device=representations.device)
        rows, columns = (candidates >= 0).nonzero(as_tuple=True)
        values = []
        for start in range(0, len(rows), self.chunk_size):
            left, column = rows[start:start + self.chunk_size], columns[start:start + self.chunk_size]
            right = candidates[left, column]
            arguments = (representations, left, right, speaker_ids, links)
            if self.training and torch.is_grad_enabled():
                pair = checkpoint(self._pair_chunk, *arguments, use_reentrant=False)
            else:
                pair = self._pair_chunk(*arguments)
            values.append(unary[left] + unary[right] + pair)
        pair_scores = representations.new_full(candidates.shape, -torch.inf)
        pair_scores = pair_scores.index_put((rows, columns), torch.cat(values))
        return torch.cat((dummy, pair_scores), dim=1), candidates


class Model(nn.Module):
    """Paper resolver; forward has no VGAE objective and prediction never reads gold labels."""

    def __init__(self, config: ModelConfig, vocab: Vocabulary):
        super().__init__()
        self.config = config
        self.vocab = vocab
        self.graph_encoder = GraphEncoder(config, vocab)
        representation_dim = 2 * config.hidden_dim
        if config.strategy == "multitask":
            self.text_encoder = TinyTextEncoder(vocab, config.hidden_dim) if config.text_encoder == "tiny" else HFWordEncoder(
                config.text_model, config.segment_size, frozen=False,
                local_files_only=config.local_files_only,
            )
            self.fusion = AlignmentFusion(representation_dim, self.text_encoder.output_dim, config.hidden_dim)
            representation_dim = config.hidden_dim
            self.text_scorer = AntecedentScorer(config, representation_dim)
        self.type_head = nn.Sequential(
            _ffn(representation_dim, config.type_dim, config), nn.Linear(config.type_dim, len(TYPE_NAMES)),
        )
        self.scorer = AntecedentScorer(
            config, representation_dim, type_size=len(TYPE_NAMES), enrichment=config.strategy == "enrichment",
        )

    def forward(self, doc: Document, compute_loss=False):
        """Return clusters, (N,6) type logits, (N,C+1) scores, and (N,C) antecedents."""
        if compute_loss:
            if doc.gold_clusters is None:
                raise ValueError(f"{doc.doc_id}: AMR gold clusters are required for supervised loss")
            if len(doc.node_types) != len(doc.concepts) or any(t not in range(len(TYPE_NAMES)) for t in doc.node_types):
                raise ValueError(f"{doc.doc_id}: every AMR node needs a six-way type label for training")
        local, mean, _ = self.graph_encoder(doc, structural_edges(doc))
        graph = torch.cat((local, mean), dim=-1)
        text = None
        if self.config.strategy == "multitask":
            graph, text = self.fusion(graph, self.text_encoder(doc.tokens), doc.node_alignments)
        type_logits = self.type_head(graph)
        links = project_teacher(doc) if self.config.strategy == "enrichment" else None
        scores, candidates = self.scorer(graph, doc.speakers, type_logits.softmax(dim=-1), links)
        result = {
            "clusters": decode_clusters(scores, candidates, type_logits),
            "type_logits": type_logits, "scores": scores, "antecedents": candidates,
        }
        if compute_loss:
            antecedent = marginal_antecedent_loss(scores, candidates, doc.gold_clusters)
            labels = torch.tensor(doc.node_types, dtype=torch.long, device=graph.device)
            type_loss = F.cross_entropy(type_logits, labels) if len(labels) else type_logits.sum() * 0
            ie = self._text_loss(doc, text) if text is not None else graph.sum() * 0
            result["losses"] = {"antecedent": antecedent, "type": type_loss, "ie": ie}
            result["loss"] = antecedent + type_loss + ie
        return result

    def _text_loss(self, doc, text):
        total = text.sum() * 0
        sentence_speakers = dict(zip(doc.node_sentence_ids, doc.speakers))
        for kind in KINDS:
            source = getattr(self.config, f"{kind}_labels")
            if source == "none":
                continue
            mentions = doc.text_mentions if source == "manual" else doc.teacher_mentions
            clusters = doc.text_clusters if source == "manual" else doc.teacher_clusters
            if clusters is None or kind not in clusters:
                raise ValueError(f"{doc.doc_id}: missing {source} {kind} coreference supervision")
            selected = sorted((m for m in mentions if m.kind == kind), key=lambda m: (m.start, m.end, m.id))
            if not selected:
                continue
            indices = {m.id: i for i, m in enumerate(selected)}
            gold = [[indices[mid] for mid in cluster] for cluster in clusters[kind]]
            spans = torch.stack([text[m.start:m.end].mean(dim=0) for m in selected])
            speakers = [sentence_speakers.get(doc.token_sentence_ids[m.start], "unknown") for m in selected]
            scores, candidates = self.text_scorer(spans, speakers)
            total = total + marginal_antecedent_loss(scores, candidates, gold)
        return total

    def _reconstruction_chunk(self, latent, left, start, stop, sentence_ids, edges, coref, scope):
        right = torch.arange(start, stop, device=latent.device)
        logits = (latent[left] * latent[right]).sum(dim=-1)
        cross = torch.tensor([sentence_ids[left] != sentence_ids[j] for j in range(start, stop)],
                             dtype=torch.bool, device=latent.device)
        edge_mask = ~cross if scope == "sentence" else torch.ones_like(cross)
        coref_mask = cross if scope == "document" else torch.zeros_like(cross)
        edge_targets = logits.new_tensor([float((left, j) in edges) for j in range(start, stop)])
        coref_targets = logits.new_tensor([float((left, j) in coref) for j in range(start, stop)])
        edge_loss = F.binary_cross_entropy_with_logits(logits[edge_mask], edge_targets[edge_mask], reduction="sum")
        coref_loss = F.binary_cross_entropy_with_logits(logits[coref_mask], coref_targets[coref_mask], reduction="sum")
        return edge_loss, coref_loss, int(edge_mask.sum()), int(coref_mask.sum())

    def pretrain_loss(self, doc: Document, scope=None):
        """One Gaussian sample; mean BCE per allowed unordered pair, KL averaged over nodes."""
        scope = self.config.pretrain_scope if scope is None else scope
        if scope not in {"sentence", "document"}:
            raise ValueError("Pretraining scope must be sentence or document")
        edges = structural_edges(doc, connect_roots=scope == "document")
        coref = set()
        if scope == "document":
            projected = project_teacher(doc, cross_sentence_only=True)
            coref = projected["entity"] | projected["event"]
        _, mean, logvar = self.graph_encoder(doc, edges | coref)
        latent = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
        edge_sum = coref_sum = latent.sum() * 0
        edge_count = coref_count = 0
        sentence_ids = tuple(doc.node_sentence_ids)
        for left in range(len(latent) - 1):
            for start in range(left + 1, len(latent), self.config.pair_chunk_size):
                stop = min(start + self.config.pair_chunk_size, len(latent))
                arguments = (latent, left, start, stop, sentence_ids, edges, coref, scope)
                if self.training and torch.is_grad_enabled():
                    edge, coreference, ne, nc = checkpoint(self._reconstruction_chunk, *arguments, use_reentrant=False)
                else:
                    edge, coreference, ne, nc = self._reconstruction_chunk(*arguments)
                edge_sum, coref_sum = edge_sum + edge, coref_sum + coreference
                edge_count, coref_count = edge_count + ne, coref_count + nc
        edge = edge_sum / max(edge_count, 1)
        coreference = coref_sum / max(coref_count, 1)
        kl = -0.5 * (1 + logvar - mean.square() - logvar.exp()).sum(dim=-1)
        kl = kl.mean() if len(kl) else kl.sum()
        return {"loss": edge + kl + coreference, "edge": edge, "kl": kl, "coref": coreference}

    def encoder_state_dict(self):
        """Transfer lexical features and all variational GAT weights, never fusion or scorers."""
        return self.graph_encoder.state_dict()

    def load_encoder_state_dict(self, state):
        return self.graph_encoder.load_state_dict(state, strict=True)
