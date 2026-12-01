from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass
class ModelConfig:
    strategy: str = "backbone"
    use_bert: bool = True
    bert_model: str = "bert-base-cased"
    text_model: str = "checkpoints/CorefBERT-base"
    text_encoder: str = "pretrained"
    local_files_only: bool = True
    segment_size: int = 512
    concept_dim: int = 256
    char_dim: int = 32
    char_filters: int = 256
    char_output_dim: int = 128
    hidden_dim: int = 256
    gat_layers: int = 3
    gat_heads: int = 4
    gnn_dropout: float = 0.3
    emb_dropout: float = 0.3
    ffn_dropout: float = 0.3
    ffn_hidden: int = 1024
    ffn_depth: int = 2
    type_dim: int = 32
    feature_dim: int = 100
    max_antecedents: int = 250
    pair_chunk_size: int = 4096
    entity_labels: str = "manual"
    event_labels: str = "manual"
    pretrain_scope: str = "document"
    learning_rate: float = 0.0005
    epochs: int = 20
    pretrain_epochs: int = 1
    grad_clip: float = 1.0
    seed: int = 1024

    def __post_init__(self):
        for field in ("use_bert", "local_files_only"):
            if type(getattr(self, field)) is not bool:
                raise ValueError(f"{field} must be a JSON boolean, not a string")
        if self.strategy not in {"backbone", "enrichment", "multitask"}:
            raise ValueError("strategy must be backbone, enrichment or multitask")
        if self.text_encoder not in {"pretrained", "tiny"}:
            raise ValueError("text_encoder must be pretrained or tiny (smoke tests only)")
        if self.pretrain_scope not in {"sentence", "document"}:
            raise ValueError("pretrain_scope must be sentence or document")
        for field in ("entity_labels", "event_labels"):
            if getattr(self, field) not in {"manual", "teacher", "none"}:
                raise ValueError(f"{field} must be manual, teacher or none")
        for field in ("concept_dim", "char_dim", "char_filters", "char_output_dim", "hidden_dim", "gat_layers", "gat_heads", "ffn_hidden", "ffn_depth", "type_dim", "feature_dim", "max_antecedents", "pair_chunk_size", "epochs", "pretrain_epochs"):
            if type(getattr(self, field)) is not int or getattr(self, field) <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if self.hidden_dim % self.gat_heads:
            raise ValueError("hidden_dim must be divisible by gat_heads")
        if not 3 <= self.segment_size <= 512:
            raise ValueError("segment_size must include special tokens and be in [3, 512]")
        for field in ("gnn_dropout", "emb_dropout", "ffn_dropout"):
            if not 0 <= getattr(self, field) < 1:
                raise ValueError(f"{field} must be in [0, 1)")
        for field in ("learning_rate", "grad_clip"):
            value = getattr(self, field)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        return asdict(self)
