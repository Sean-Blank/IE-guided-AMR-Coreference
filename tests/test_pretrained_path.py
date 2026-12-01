from dataclasses import replace
from pathlib import Path

import pytest
import torch

from damr.config import ModelConfig
from damr.data import Vocabulary, read_documents
from damr.encoders import HFWordEncoder
from damr.model import Model


@pytest.fixture
def local_bert(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordPiece
    from tokenizers.pre_tokenizers import BertPreTokenizer
    from tokenizers.processors import TemplateProcessing
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    vocabulary = {token: i for i, token in enumerate([
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "play", "##ing", "pilot", "prince", ".",
    ])}
    backend = Tokenizer(WordPiece(vocab=vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = BertPreTokenizer()
    backend.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    tokenizer.save_pretrained(tmp_path)
    config = BertConfig(vocab_size=len(vocabulary), hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32, max_position_embeddings=512,
                        hidden_dropout_prob=0.3, attention_probs_dropout_prob=0.3)
    BertModel(config).save_pretrained(tmp_path)
    return str(tmp_path)


def test_actual_fast_tokenizer_overflow_and_frozen_bert(local_bert):
    torch.set_num_threads(1)
    encoder = HFWordEncoder(local_bert, segment_size=512, frozen=True, local_files_only=True)
    encoder.train()
    seen = []
    handle = encoder.model.register_forward_pre_hook(lambda module, args, kwargs: seen.append(kwargs["input_ids"].shape[1]), with_kwargs=True)
    words = ["playing"] * 520
    output = encoder(words)
    handle.remove()
    assert output.shape == (520, 16)
    assert len(seen) == 3 and max(seen) <= 512
    assert not encoder.model.training and not output.requires_grad
    assert all(not parameter.requires_grad for parameter in encoder.model.parameters())
    torch.testing.assert_close(output, encoder(words), rtol=0, atol=0)


def test_pretrained_path_trainable_text_and_frozen_node_features(local_bert):
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1]
    docs = read_documents(root / "examples/train.annotation.json")
    config = replace(ModelConfig.load(root / "configs/smoke.json"), use_bert=True,
                     bert_model=local_bert, text_encoder="pretrained", text_model=local_bert, segment_size=8)
    model = Model(config, Vocabulary.build(docs)).train()
    result = model(docs[0], compute_loss=True)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert all(p.grad is None for p in model.graph_encoder.lexical.bert.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.text_encoder.parameters())
    assert not model.graph_encoder.lexical.bert.model.training
    assert model.text_encoder.model.training
