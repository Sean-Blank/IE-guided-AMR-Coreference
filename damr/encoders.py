from contextlib import nullcontext
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig
from .data import Document, Vocabulary


class HFWordEncoder(nn.Module):
    """Mean-pool fast-tokenizer subwords, retaining every overflow chunk and word ID."""

    def __init__(self, model_name, segment_size=512, frozen=False, local_files_only=True):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=True, local_files_only=local_files_only,
        )
        if not self.tokenizer.is_fast:
            raise ValueError("A fast tokenizer with word_ids is required")
        self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        self.output_dim = self.model.config.hidden_size
        self.segment_size = min(segment_size, 512, self.model.config.max_position_embeddings)
        if self.segment_size <= self.tokenizer.num_special_tokens_to_add(pair=False):
            raise ValueError("segment_size must leave room for subwords after special tokens")
        self.frozen = frozen
        if frozen:
            self.model.requires_grad_(False)
            self.model.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def forward(self, words):
        parameter = next(self.model.parameters())
        if not words:
            return parameter.new_zeros((0, self.output_dim))
        encoded = self.tokenizer(
            list(words), is_split_into_words=True, add_special_tokens=True,
            truncation=True, max_length=self.segment_size, stride=0,
            return_overflowing_tokens=True, return_attention_mask=True,
        )
        pieces, word_indices = [], []
        context = torch.no_grad() if self.frozen else nullcontext()
        with context:
            for chunk in range(len(encoded["input_ids"])):
                if len(encoded["input_ids"][chunk]) > self.segment_size:
                    raise ValueError("Tokenizer produced a segment exceeding the configured limit")
                ids = encoded.word_ids(batch_index=chunk)
                positions = [i for i, word in enumerate(ids) if word is not None]
                word_indices.extend(ids[i] for i in positions)
                inputs = {
                    key: torch.tensor([encoded[key][chunk]], device=parameter.device)
                    for key in self.tokenizer.model_input_names if key in encoded
                }
                hidden = self.model(**inputs).last_hidden_state[0]
                pieces.append(hidden[positions])
            indices = torch.tensor(word_indices, dtype=torch.long, device=parameter.device)
            counts = torch.bincount(indices, minlength=len(words))
            if len(counts) != len(words) or (counts == 0).any():
                raise ValueError("Tokenizer omitted a word; offsets cannot be preserved")
            values = torch.cat(pieces, dim=0)
            pooled = values.new_zeros((len(words), self.output_dim)).index_add(0, indices, values)
            return pooled / counts.to(values.dtype).unsqueeze(1)


class TinyTextEncoder(nn.Module):
    """Explicit offline smoke-test encoder; this is not a pretrained CorefBERT replacement."""

    def __init__(self, vocab: Vocabulary, hidden_dim):
        super().__init__()
        self.tokens = vocab.tokens
        self.output_dim = hidden_dim
        self.embedding = nn.Embedding(len(vocab.tokens), hidden_dim, padding_idx=0)
        self.sequence = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, words):
        ids = torch.tensor([self.tokens.get(w, 1) for w in words], dtype=torch.long,
                           device=self.embedding.weight.device)
        embedded = self.embedding(ids)
        if not words:
            return embedded
        hidden, _ = self.sequence(embedded.unsqueeze(0))
        return self.norm(hidden[0])


class CharacterEncoder(nn.Module):
    """Width-three character CNN, max pooling, one highway layer, and output projection."""

    def __init__(self, config: ModelConfig, vocab: Vocabulary):
        super().__init__()
        self.chars = vocab.chars
        self.embedding = nn.Embedding(len(vocab.chars), config.char_dim, padding_idx=0)
        self.conv = nn.Conv1d(config.char_dim, config.char_filters, kernel_size=3, padding=1)
        self.highway_transform = nn.Linear(config.char_filters, config.char_filters)
        self.highway_gate = nn.Linear(config.char_filters, config.char_filters)
        nn.init.constant_(self.highway_gate.bias, -1.0)
        self.projection = nn.Linear(config.char_filters, config.char_output_dim)

    def forward(self, concepts):
        device = self.embedding.weight.device
        if not concepts:
            return self.projection(self.embedding.weight.new_zeros((0, self.conv.out_channels)))
        width = max(max(map(len, concepts)), 1)
        ids = torch.zeros((len(concepts), width), dtype=torch.long, device=device)
        for row, concept in enumerate(concepts):
            ids[row, :len(concept)] = torch.tensor(
                [self.chars.get(char, 1) for char in concept], dtype=torch.long, device=device,
            )
        lengths = torch.tensor([len(c) for c in concepts], device=device)
        valid = torch.arange(width, device=device)[None, :] < lengths[:, None]
        features = F.relu(self.conv(self.embedding(ids).transpose(1, 2)))
        pooled = features.masked_fill(~valid[:, None, :], -torch.inf).amax(dim=-1)
        pooled = torch.where(lengths[:, None] > 0, pooled, torch.zeros_like(pooled))
        gate = torch.sigmoid(self.highway_gate(pooled))
        highway = gate * F.relu(self.highway_transform(pooled)) + (1 - gate) * pooled
        return self.projection(highway)


class ConceptEncoder(nn.Module):
    """Local lexical features; optional frozen BERT contextualizes the ordered concepts."""

    def __init__(self, config: ModelConfig, vocab: Vocabulary):
        super().__init__()
        self.concepts = vocab.concepts
        self.embedding = nn.Embedding(len(vocab.concepts), config.concept_dim, padding_idx=0)
        self.character = CharacterEncoder(config, vocab)
        self.bert = HFWordEncoder(
            config.bert_model, config.segment_size, frozen=True,
            local_files_only=config.local_files_only,
        ) if config.use_bert else None
        input_dim = config.concept_dim + config.char_output_dim
        if self.bert is not None:
            input_dim += self.bert.output_dim
        self.dropout = nn.Dropout(config.emb_dropout)
        self.projection = nn.Linear(input_dim, config.hidden_dim)
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.scale = math.sqrt(config.hidden_dim)

    def forward(self, concepts):
        ids = torch.tensor([self.concepts.get(c, 1) for c in concepts], dtype=torch.long,
                           device=self.embedding.weight.device)
        features = [self.embedding(ids), self.character(concepts)]
        if self.bert is not None:
            features.append(self.bert(concepts))
        local = self.projection(self.dropout(torch.cat(features, dim=-1)))
        return self.norm(self.scale * local)


def sparse_edge_index(node_count, edges, device):
    """Return directed structural edges plus self-loops, shape (2, 2|E|+N)."""
    directed = {(a, b) for a, b in edges} | {(b, a) for a, b in edges}
    directed.update((i, i) for i in range(node_count))
    if not directed:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    return torch.tensor(sorted(directed), dtype=torch.long, device=device).t().contiguous()


class SparseGAT(nn.Module):
    """Multihead neighbor attention using O((N+E)H) storage, not dense N-by-N attention."""

    def __init__(self, hidden_dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.source_attention = nn.Parameter(torch.empty(heads, self.head_dim))
        self.target_attention = nn.Parameter(torch.empty(heads, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.source_attention)
        nn.init.xavier_uniform_(self.target_attention)

    def forward(self, features, edge_index):
        count = features.shape[0]
        projected = self.projection(self.dropout(features))
        if count == 0:
            return projected + self.bias
        values = projected.view(count, self.heads, self.head_dim)
        source, target = edge_index
        left = (values * self.source_attention).sum(dim=-1)
        right = (values * self.target_attention).sum(dim=-1)
        logits = F.leaky_relu(left[source] + right[target], negative_slope=0.2)
        indices = target[:, None].expand(-1, self.heads)
        maxima = logits.new_full((count, self.heads), -torch.inf)
        maxima.scatter_reduce_(0, indices, logits.detach(), reduce="amax", include_self=True)
        weights = (logits - maxima[target]).exp()
        denominators = weights.new_zeros((count, self.heads)).index_add(0, target, weights)
        attention = self.dropout(weights / denominators[target])
        messages = attention.unsqueeze(-1) * values[source]
        output = values.new_zeros(values.shape).index_add(0, target, messages)
        return output.reshape(count, -1) + self.bias


class GraphEncoder(nn.Module):
    """L-depth variational GAT: L-1 shared layers followed by parallel mean/log-variance heads."""

    def __init__(self, config: ModelConfig, vocab: Vocabulary):
        super().__init__()
        self.lexical = ConceptEncoder(config, vocab)
        self.layers = nn.ModuleList([
            SparseGAT(config.hidden_dim, config.gat_heads, config.gnn_dropout)
            for _ in range(config.gat_layers - 1)
        ])
        self.mean_head = SparseGAT(config.hidden_dim, config.gat_heads, config.gnn_dropout)
        self.logvar_head = SparseGAT(config.hidden_dim, config.gat_heads, config.gnn_dropout)

    def forward(self, doc: Document, edges):
        local = self.lexical(doc.concepts)
        edge_index = sparse_edge_index(len(doc.concepts), edges, local.device)
        hidden = local
        for layer in self.layers:
            hidden = F.elu(layer(hidden, edge_index))
        return local, self.mean_head(hidden, edge_index), self.logvar_head(hidden, edge_index)


class AlignmentFusion(nn.Module):
    """Bidirectional alignment means with one shared fallback and residual LayerNorm."""

    def __init__(self, graph_dim, text_dim, hidden_dim):
        super().__init__()
        self.graph_projection = nn.Linear(graph_dim, hidden_dim)
        self.text_projection = nn.Linear(text_dim, hidden_dim)
        self.fallback = nn.Parameter(torch.zeros(hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, graph, text, alignments):
        graph = self.graph_projection(graph)
        text = self.text_projection(text)
        pairs = [(i, j) for i, aligned in enumerate(alignments) for j in aligned]
        nodes = torch.tensor([i for i, _ in pairs], dtype=torch.long, device=graph.device)
        tokens = torch.tensor([j for _, j in pairs], dtype=torch.long, device=graph.device)
        graph_sum = torch.zeros_like(graph).index_add(0, nodes, text[tokens])
        text_sum = torch.zeros_like(text).index_add(0, tokens, graph[nodes])
        graph_count = torch.bincount(nodes, minlength=len(graph)).to(graph.dtype)[:, None]
        text_count = torch.bincount(tokens, minlength=len(text)).to(text.dtype)[:, None]
        aligned_text = torch.where(graph_count > 0, graph_sum / graph_count.clamp_min(1), self.fallback)
        aligned_graph = torch.where(text_count > 0, text_sum / text_count.clamp_min(1), self.fallback)
        return self.norm(graph + aligned_text), self.norm(text + aligned_graph)
