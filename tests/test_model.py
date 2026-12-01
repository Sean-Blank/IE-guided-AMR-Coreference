from copy import deepcopy
from dataclasses import replace
from itertools import combinations
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from damr.config import ModelConfig
from damr.data import Document, Vocabulary, project_teacher, structural_edges
from damr.encoders import AlignmentFusion, HFWordEncoder, SparseGAT, sparse_edge_index
from damr.model import Model, antecedent_indices, decode_clusters, marginal_antecedent_loss


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def config(**changes):
    values = dict(use_bert=False, text_encoder="tiny", concept_dim=8, char_dim=4,
                  char_filters=8, char_output_dim=6, hidden_dim=8, gat_heads=2,
                  gat_layers=3, ffn_hidden=16, ffn_depth=1, type_dim=4, feature_dim=4,
                  max_antecedents=5, pair_chunk_size=2, gnn_dropout=0,
                  emb_dropout=0, ffn_dropout=0)
    values.update(changes)
    return ModelConfig(**values)


def document():
    sentences, mentions = [], []
    for i, words in enumerate((["Robin", "runs"], ["They", "run"], ["Robin", "rests"])):
        sentences.append({
            "id": f"s{i}", "tokens": words, "speaker": "narrator" if i < 2 else "other",
            "root": f"v{i}", "nodes": [
                {"id": f"v{i}", "concept": "run-01" if i < 2 else "rest-01", "type": "ver", "align": [1]},
                {"id": f"n{i}", "concept": "person", "type": "ent", "align": [0]},
            ], "edges": [[f"v{i}", ":ARG0", f"n{i}"]],
        })
        mentions.extend([
            {"id": f"e{i}", "sentence_id": f"s{i}", "start": 0, "end": 1, "kind": "entity"},
            {"id": f"t{i}", "sentence_id": f"s{i}", "start": 1, "end": 2, "kind": "event"},
        ])
    labels = {"mentions": mentions, "clusters": {"entity": [["e0", "e1", "e2"]], "event": [["t0", "t1"]]}}
    return Document.from_dict({
        "format": "damr-1", "doc_id": "test-fixture", "source_doc_id": "test-source",
        "corpus": "synthetic", "synthetic": True, "split": "train", "sentences": sentences,
        "amr_clusters": [["n0", "n1", "n2"], ["v0", "v1"]],
        "text_gold": deepcopy(labels), "teacher": deepcopy(labels),
    })


def singleton():
    return Document.from_dict({
        "format": "damr-1", "doc_id": "singleton", "source_doc_id": "singleton",
        "corpus": "synthetic", "split": "train", "synthetic": True,
        "sentences": [{"id": "s", "tokens": ["Robin"], "root": "a", "edges": [],
                       "nodes": [{"id": "a", "concept": "person", "type": "ent", "align": [0]}]}],
        "amr_clusters": [], "text_gold": {"mentions": [], "clusters": {"entity": [], "event": []}},
        "teacher": {"mentions": [], "clusters": {"entity": [], "event": []}},
    })


def empty_document():
    return replace(singleton(), tokens=[], token_sentence_ids=[], node_ids=[], concepts=[],
                   node_sentence_ids=[], node_alignments=[], roots=[], edges=[], speakers=[], node_types=[])


def gradient_sum(module):
    return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)


def test_marginal_loss_sums_gold_probabilities_not_gold_log_probabilities():
    candidates = antecedent_indices(4, 3)
    scores = torch.tensor([[0., -torch.inf, -torch.inf, -torch.inf],
                           [0., .2, -torch.inf, -torch.inf],
                           [0., 1., .3, -torch.inf], [0., .5, .6, .7]], requires_grad=True)
    actual = marginal_antecedent_loss(scores, candidates, [[0, 1, 2], [3]])
    expected = (torch.logsumexp(scores[1, :2], 0) - scores[1, 1]
                + torch.logsumexp(scores[2, :3], 0) - torch.logsumexp(scores[2, 1:3], 0)
                + torch.logsumexp(scores[3], 0))
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(scores.grad).all()
    assert scores.grad[2, 1] < 0 and scores.grad[2, 2] < 0


def test_dummy_padding_unclustered_nodes_and_pruned_gold():
    candidates = antecedent_indices(4, 1)
    scores = torch.tensor([[0., 10000.], [0., 0.], [0., 0.], [0., 0.]], requires_grad=True)
    loss = marginal_antecedent_loss(scores, candidates, [[0, 3]])
    torch.testing.assert_close(loss, torch.tensor(3 * math.log(2)))
    loss.backward()
    assert scores.grad[0, 1] == 0
    assert scores.grad[3, 0] < 0
    extreme = scores.detach().clone()
    extreme[1:, 1] = 10000
    assert torch.isfinite(marginal_antecedent_loss(extreme, candidates, [[0, 3]]))


def test_antecedent_cap_and_fixed_dummy_without_type_masking():
    doc = document()
    model = Model(config(max_antecedents=2), Vocabulary.build([doc])).eval()
    with torch.no_grad():
        for parameter in model.type_head.parameters():
            parameter.zero_()
    result = model(doc)
    assert result["antecedents"].tolist() == [[-1, -1], [0, -1], [1, 0], [2, 1], [3, 2], [4, 3]]
    assert result["scores"].shape == (6, 3)
    assert torch.equal(result["scores"][:, 0], torch.zeros(6))
    assert torch.isneginf(result["scores"][:, 1:][result["antecedents"] < 0]).all()
    assert torch.isfinite(result["scores"][:, 1:][result["antecedents"] >= 0]).all()
    assert result["clusters"] == []


def test_decoder_filters_predicted_func_without_modifying_scores():
    candidates = antecedent_indices(4, 3)
    scores = torch.tensor([[0., -torch.inf, -torch.inf, -torch.inf],
                           [0., 9., -torch.inf, -torch.inf],
                           [0., 10., 5., -torch.inf], [0., -1., 12., -2.]])
    original = scores.clone()
    types = F.one_hot(torch.tensor([1, 0, 1, 1]), num_classes=6).float()
    assert decode_clusters(scores, candidates, types) == [[0, 2]]
    torch.testing.assert_close(scores, original)


def test_full_type_posterior_enters_mention_score_and_receives_gradient():
    torch.manual_seed(10)
    doc = document()
    model = Model(config(), Vocabulary.build([doc]))
    captured = []
    handle = model.scorer.mention.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    result = model(doc, compute_loss=True)
    handle.remove()
    assert captured[0].shape == (6, 2 * model.config.hidden_dim + 6)
    torch.testing.assert_close(captured[0][:, -6:], result["type_logits"].softmax(-1))
    result["losses"]["antecedent"].backward()
    assert gradient_sum(model.type_head) > 0


@pytest.mark.parametrize("strategy", ["backbone", "multitask"])
def test_prediction_never_reads_gold_or_teacher_and_is_deterministic(strategy, monkeypatch):
    torch.manual_seed(20)
    doc = document()
    model = Model(config(strategy=strategy), Vocabulary.build([doc])).eval()
    bad = object()
    unlabeled = replace(doc, raw={}, node_types=bad, gold_clusters=bad, text_mentions=bad,
                        text_clusters=bad, teacher_mentions=bad, teacher_clusters=bad)
    monkeypatch.setattr(torch, "randn_like", lambda *args, **kwargs: pytest.fail("Downstream sampling is forbidden"))
    expected, actual, again = model(doc), model(unlabeled), model(unlabeled)
    for key in ("scores", "type_logits", "antecedents"):
        torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
        torch.testing.assert_close(actual[key], again[key], rtol=0, atol=0)
    assert expected["clusters"] == actual["clusters"]
    assert "loss" not in actual and "edge" not in actual and "kl" not in actual


def test_downstream_graph_is_unaugmented_adjacent_roots_not_root_clique():
    doc = document()
    model = Model(config(), Vocabulary.build([doc])).eval()
    seen = []
    handle = model.graph_encoder.register_forward_pre_hook(lambda module, args: seen.append(args[1]))
    model(doc)
    handle.remove()
    assert seen == [{(0, 1), (2, 3), (4, 5), (0, 2), (2, 4)}]
    assert (0, 4) not in seen[0] and (1, 5) not in seen[0]
    assert len(model.graph_encoder.layers) == model.config.gat_layers - 1


def test_sparse_multihead_attention_matches_neighbor_reference():
    torch.manual_seed(4)
    gat = SparseGAT(8, 2, 0).double()
    features = torch.randn(5, 8, dtype=torch.double, requires_grad=True)
    index = sparse_edge_index(5, {(0, 1), (1, 2), (2, 3)}, features.device)
    assert index.shape == (2, 11)
    actual = gat(features, index)
    projected = gat.projection(features).reshape(5, 2, 4)
    source, target = index
    logits = F.leaky_relu((projected * gat.source_attention).sum(-1)[source]
                          + (projected * gat.target_attention).sum(-1)[target], .2)
    expected = torch.stack([
        (logits[target == node].softmax(dim=0).unsqueeze(-1) * projected[source[target == node]]).sum(0)
        for node in range(5)
    ]).reshape(5, 8) + gat.bias
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    assert features.grad.isfinite().all() and features.grad.abs().sum() > 0
    modified = features.detach().clone()
    modified[4] += 100
    torch.testing.assert_close(gat(modified, index)[:4], actual[:4])


def test_fusion_means_shared_fallback_and_gradients_both_directions():
    torch.manual_seed(11)
    fusion = AlignmentFusion(4, 4, 4)
    with torch.no_grad():
        for projection in (fusion.graph_projection, fusion.text_projection):
            projection.weight.copy_(torch.eye(4))
            projection.bias.zero_()
        fusion.fallback.copy_(torch.tensor([1., 2., -1., .5]))
    graph = torch.randn(3, 4, requires_grad=True)
    text = torch.randn(4, 4, requires_grad=True)
    alignments = [[0, 1], [], [1]]
    fused_graph, fused_text = fusion(graph, text, alignments)
    expected_graph = fusion.norm(graph + torch.stack((text[:2].mean(0), fusion.fallback, text[1])))
    expected_text = fusion.norm(text + torch.stack((graph[0], graph[[0, 2]].mean(0), fusion.fallback, fusion.fallback)))
    torch.testing.assert_close(fused_graph, expected_graph)
    torch.testing.assert_close(fused_text, expected_text)
    assert len([name for name, _ in fusion.named_parameters() if "fallback" in name]) == 1
    (fused_graph * torch.randn_like(fused_graph)).sum().backward(retain_graph=True)
    assert text.grad.abs().sum() > 0 and fusion.fallback.grad.abs().sum() > 0
    graph.grad = None
    (fused_text * torch.randn_like(fused_text)).sum().backward()
    assert graph.grad.abs().sum() > 0


def test_multitask_primary_trains_text_and_auxiliary_trains_graph():
    torch.manual_seed(23)
    doc = document()
    model = Model(config(strategy="multitask"), Vocabulary.build([doc]))
    result = model(doc, compute_loss=True)
    (result["losses"]["antecedent"] + result["losses"]["type"]).backward()
    assert gradient_sum(model.text_encoder) > 0
    model.zero_grad(set_to_none=True)
    result = model(doc, compute_loss=True)
    result["losses"]["ie"].backward()
    assert gradient_sum(model.graph_encoder.mean_head) > 0
    assert set(result["losses"]) == {"antecedent", "type", "ie"}
    torch.testing.assert_close(result["loss"], sum(result["losses"].values()))


def test_text_losses_use_category_restricted_candidates():
    doc = document()
    model = Model(config(strategy="multitask"), Vocabulary.build([doc]))
    with torch.no_grad():
        for parameter in model.text_scorer.parameters():
            parameter.zero_()
    seen = []
    handle = model.text_scorer.register_forward_pre_hook(lambda module, args: seen.append(len(args[0])))
    result = model(doc, compute_loss=True)
    handle.remove()
    assert seen == [3, 3]
    expected = 2 * math.log(2) + math.log(3 / 2) + math.log(3)
    torch.testing.assert_close(result["losses"]["ie"], torch.tensor(expected))


def test_text_label_sources_missing_empty_none_and_teacher():
    doc = document()
    model = Model(config(strategy="multitask"), Vocabulary.build([doc]))
    absent = replace(doc, text_mentions=[], text_clusters=None)
    with pytest.raises(ValueError, match="missing manual entity"):
        model(absent, compute_loss=True)
    empty = replace(absent, text_clusters={"entity": [], "event": []})
    assert model(empty, compute_loss=True)["losses"]["ie"].item() == 0
    teacher = Model(config(strategy="multitask", entity_labels="teacher", event_labels="teacher"), Vocabulary.build([doc]))
    assert teacher(absent, compute_loss=True)["losses"]["ie"].item() > 0
    with pytest.raises(ValueError, match="missing teacher entity"):
        teacher(replace(absent, teacher_clusters=None), compute_loss=True)
    disabled = Model(config(strategy="multitask", entity_labels="none", event_labels="none"), Vocabulary.build([doc]))
    result = disabled(replace(absent, teacher_clusters=None), compute_loss=True)
    assert result["losses"]["ie"].item() == 0


def test_supervised_loss_requires_amr_labels_but_prediction_does_not():
    doc = document()
    model = Model(config(), Vocabulary.build([doc]))
    with pytest.raises(ValueError, match="gold clusters"):
        model(replace(doc, gold_clusters=None), compute_loss=True)
    with pytest.raises(ValueError, match="six-way type"):
        model(replace(doc, node_types=[-100] * 6), compute_loss=True)
    assert model(replace(doc, node_types=[-100] * 6, gold_clusters=None))["type_logits"].shape == (6, 6)


def test_enrichment_preserves_two_separate_teacher_bits():
    doc = document()
    model = Model(config(strategy="enrichment"), Vocabulary.build([doc])).eval()
    seen = []
    handle = model.scorer.pair.register_forward_pre_hook(lambda module, args: seen.append(args[0][:, -2:].detach()))
    result = model(doc)
    handle.remove()
    links = project_teacher(doc)
    candidates = result["antecedents"]
    rows, columns = (candidates >= 0).nonzero(as_tuple=True)
    expected = torch.tensor([[float((int(candidates[i, j]), int(i)) in links[kind]) for kind in ("entity", "event")]
                             for i, j in zip(rows, columns)])
    torch.testing.assert_close(torch.cat(seen), expected)
    assert [1., 0.] in expected.tolist() and [0., 1.] in expected.tolist()
    with pytest.raises(ValueError, match="teacher predictions are required"):
        model(replace(doc, teacher_clusters=None))
    empty = replace(doc, teacher_mentions=[], teacher_clusters={"entity": [], "event": []})
    assert torch.isfinite(model(empty)["type_logits"]).all()


class FixedEncoder(nn.Module):
    def __init__(self, mean, logvar):
        super().__init__()
        self.mean = nn.Parameter(mean)
        self.logvar = nn.Parameter(logvar)
        self.seen_edges = None

    def forward(self, doc, edges):
        self.seen_edges = edges
        return torch.zeros_like(self.mean), self.mean, self.logvar


def expected_reconstruction(latent, doc, targets, cross_only=False, within_only=False):
    pairs = [(a, b) for a, b in combinations(range(len(latent)), 2)
             if (not cross_only or doc.node_sentence_ids[a] != doc.node_sentence_ids[b])
             and (not within_only or doc.node_sentence_ids[a] == doc.node_sentence_ids[b])]
    if not pairs:
        return latent.sum() * 0
    logits = torch.stack([(latent[a] * latent[b]).sum() for a, b in pairs])
    return F.binary_cross_entropy_with_logits(logits, logits.new_tensor([float(p in targets) for p in pairs]))


def test_document_vgae_separate_targets_augmented_encoder_and_correct_logvariance(monkeypatch):
    doc = document()
    model = Model(config(pair_chunk_size=2), Vocabulary.build([doc]))
    mean = torch.arange(12, dtype=torch.float32).view(6, 2) / 10 - .5
    logvar = torch.full_like(mean, math.log(2))
    model.graph_encoder = FixedEncoder(mean, logvar)
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    result = model.pretrain_loss(doc)
    edges = structural_edges(doc)
    links = project_teacher(doc, cross_sentence_only=True)
    coref = links["entity"] | links["event"]
    assert model.graph_encoder.seen_edges == edges | coref
    torch.testing.assert_close(result["edge"], expected_reconstruction(mean, doc, edges))
    torch.testing.assert_close(result["coref"], expected_reconstruction(mean, doc, coref, cross_only=True))
    expected_kl = .5 * (mean.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
    torch.testing.assert_close(result["kl"], expected_kl)
    torch.testing.assert_close(result["loss"], result["edge"] + result["kl"] + result["coref"])
    result["loss"].backward()
    assert gradient_sum(model.graph_encoder) > 0 and model.graph_encoder.logvar.grad.abs().sum() > 0


def test_pretraining_samples_using_exp_half_logvariance(monkeypatch):
    doc = singleton()
    doc = replace(doc, concepts=["person", "person"], node_sentence_ids=[0, 0], edges=[(0, 1)])
    model = Model(config(), Vocabulary.build([singleton()]))
    model.graph_encoder = FixedEncoder(torch.zeros(2, 2), torch.full((2, 2), math.log(4)))
    monkeypatch.setattr(torch, "randn_like", torch.ones_like)
    result = model.pretrain_loss(doc, scope="sentence")
    torch.testing.assert_close(result["edge"], F.binary_cross_entropy_with_logits(torch.tensor([8.]), torch.tensor([1.])))


def test_sentence_vgae_removes_root_connectors_and_needs_no_teacher(monkeypatch):
    doc = replace(document(), teacher_clusters=None, teacher_mentions=[])
    model = Model(config(), Vocabulary.build([doc]))
    mean = torch.arange(12, dtype=torch.float32).view(6, 2) / 10
    model.graph_encoder = FixedEncoder(mean, torch.zeros_like(mean))
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    result = model.pretrain_loss(doc, scope="sentence")
    assert model.graph_encoder.seen_edges == {(0, 1), (2, 3), (4, 5)}
    torch.testing.assert_close(result["edge"], expected_reconstruction(mean, doc, set(doc.edges), within_only=True))
    assert result["coref"].item() == 0 and result["coref"].requires_grad
    with pytest.raises(ValueError, match="teacher predictions are required"):
        model.pretrain_loss(doc, scope="document")
    empty_teacher = replace(doc, teacher_clusters={"entity": [], "event": []})
    assert torch.isfinite(model.pretrain_loss(empty_teacher)["loss"])


@pytest.mark.parametrize("strategy", ["backbone", "multitask", "enrichment"])
@pytest.mark.parametrize("make_doc", [empty_document, singleton])
def test_empty_singleton_and_empty_pair_masks(strategy, make_doc):
    doc = make_doc()
    model = Model(config(strategy=strategy), Vocabulary.build([doc]))
    result = model(doc, compute_loss=True)
    assert result["scores"].shape == (len(doc.concepts), 1)
    assert result["type_logits"].shape == (len(doc.concepts), 6)
    assert result["clusters"] == []
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    for scope in ("sentence", "document"):
        model.zero_grad(set_to_none=True)
        pretrain = model.pretrain_loss(doc, scope)
        assert pretrain["edge"].item() == 0 and pretrain["coref"].item() == 0
        assert torch.isfinite(pretrain["loss"])
        pretrain["loss"].backward()


def test_pair_chunking_preserves_scores_losses_and_gradients():
    torch.manual_seed(30)
    doc = document()
    small = Model(config(strategy="multitask", pair_chunk_size=2), Vocabulary.build([doc]))
    large = Model(config(strategy="multitask", pair_chunk_size=1000), Vocabulary.build([doc]))
    large.load_state_dict(small.state_dict())
    seen = []
    handle = small.scorer.pair.register_forward_pre_hook(lambda module, args: seen.append(len(args[0])))
    a, b = small(doc, compute_loss=True), large(doc, compute_loss=True)
    torch.testing.assert_close(a["scores"], b["scores"])
    torch.testing.assert_close(a["loss"], b["loss"])
    a["loss"].backward()
    b["loss"].backward()
    handle.remove()
    assert max(seen) <= 2
    for (name, first), (_, second) in zip(small.named_parameters(), large.named_parameters()):
        if first.grad is None:
            assert second.grad is None, name
        else:
            torch.testing.assert_close(first.grad, second.grad, rtol=1e-4, atol=1e-6, msg=name)


def test_pretraining_pair_chunking_preserves_losses_and_gradients(monkeypatch):
    torch.manual_seed(31)
    doc = document()
    small = Model(config(pair_chunk_size=2), Vocabulary.build([doc]))
    large = Model(config(pair_chunk_size=1000), Vocabulary.build([doc]))
    large.load_state_dict(small.state_dict())
    seen = []
    original = small._reconstruction_chunk

    def record(latent, left, start, stop, *args):
        seen.append(stop - start)
        return original(latent, left, start, stop, *args)

    monkeypatch.setattr(small, "_reconstruction_chunk", record)
    torch.manual_seed(40)
    a = small.pretrain_loss(doc)
    torch.manual_seed(40)
    b = large.pretrain_loss(doc)
    for key in a:
        torch.testing.assert_close(a[key], b[key])
    a["loss"].backward()
    b["loss"].backward()
    assert max(seen) <= 2
    for (name, first), (_, second) in zip(small.named_parameters(), large.named_parameters()):
        if first.grad is None:
            assert second.grad is None, name
        else:
            torch.testing.assert_close(first.grad, second.grad, rtol=2e-4, atol=2e-6, msg=name)


def test_encoder_transfer_excludes_scorers_and_fusion_and_loads_strictly():
    doc = document()
    vocab = Vocabulary.build([doc])
    source = Model(config(), vocab)
    target = Model(config(strategy="multitask"), vocab)
    state = source.encoder_state_dict()
    assert any(key.startswith("lexical.") for key in state)
    assert any(key.startswith("mean_head.") for key in state)
    assert any(key.startswith("logvar_head.") for key in state)
    assert all("scorer" not in key and "fusion" not in key and "text_encoder" not in key for key in state)
    target.load_encoder_state_dict(state)
    for key, value in target.encoder_state_dict().items():
        torch.testing.assert_close(value, state[key])
    missing = dict(state)
    missing.pop(next(iter(missing)))
    with pytest.raises(RuntimeError, match="Missing key"):
        target.load_encoder_state_dict(missing)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        target.load_encoder_state_dict(dict(state, fake=torch.tensor(1.)))


class FakeHFModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4, max_position_embeddings=512)
        self.embedding = nn.Embedding(vocab_size, 4)
        self.dropout = nn.Dropout(.8)
        self.calls = []
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(vocab_size * 4).view(vocab_size, 4).float())

    def forward(self, input_ids, **kwargs):
        self.calls.append((input_ids.shape[1], self.training, torch.is_grad_enabled()))
        return SimpleNamespace(last_hidden_state=self.dropout(self.embedding(input_ids)))


def mock_huggingface(monkeypatch):
    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {word: i for i, word in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "##a", "b"])}
    backend = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]", max_input_chars_per_word=2000))
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                                    pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    loaded = []

    def load(*args, **kwargs):
        model = FakeHFModel(len(vocab))
        loaded.append((args, kwargs, model))
        return model

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", load)
    return loaded


@pytest.mark.parametrize("length,segment_size", [(600, 512), (21, 8)])
def test_hf_chunks_include_specials_preserve_long_words_offsets_and_freezing(monkeypatch, length, segment_size):
    mock_huggingface(monkeypatch)
    encoder = HFWordEncoder("local-test-model", segment_size, frozen=True)
    encoder.train()
    words = ["a" * length, "b", "aaa"]
    actual = encoder(words)
    embedding = encoder.model.embedding.weight
    expected = torch.stack(((embedding[5] + (length - 1) * embedding[6]) / length,
                            embedding[7], (embedding[5] + 2 * embedding[6]) / 3))
    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad and not any(p.requires_grad for p in encoder.model.parameters())
    assert not encoder.model.training
    assert sum(size - 2 for size, _, _ in encoder.model.calls) == length + 4
    assert all(size <= segment_size and not training and not grad for size, training, grad in encoder.model.calls)
    torch.testing.assert_close(actual, encoder(words), rtol=0, atol=0)
    assert encoder([]).shape == (0, 4)


def test_pretrained_text_uses_config_path_and_remains_trainable(monkeypatch):
    loaded = mock_huggingface(monkeypatch)
    doc = document()
    model = Model(config(strategy="multitask", text_encoder="pretrained", text_model="local-corefbert"), Vocabulary.build([doc]))
    assert loaded[0][0] == ("local-corefbert",)
    assert loaded[0][1]["local_files_only"] is True
    model.train()
    model.text_encoder.model.dropout.p = 0
    result = model(doc, compute_loss=True)
    result["loss"].backward()
    assert model.text_encoder.model.training and gradient_sum(model.text_encoder.model) > 0


def test_frozen_concept_bert_stays_eval_inside_training_model(monkeypatch):
    mock_huggingface(monkeypatch)
    doc = document()
    model = Model(config(use_bert=True), Vocabulary.build([doc])).train()
    encoder = model.graph_encoder.lexical.bert
    result = model(doc, compute_loss=True)
    result["loss"].backward()
    assert encoder.model.training is False
    assert all(parameter.grad is None for parameter in encoder.model.parameters())
    assert gradient_sum(model.graph_encoder.lexical.character) > 0
    assert model.graph_encoder.lexical.character.conv.kernel_size == (3,)
    assert model.graph_encoder.lexical.character.projection.out_features == model.config.char_output_dim
