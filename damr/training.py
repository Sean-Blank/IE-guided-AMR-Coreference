from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import tempfile

import torch

from .config import ModelConfig
from .data import Vocabulary, check_disjoint, check_training_split
from .evaluation import CorefEvaluator, official_score, write_conll
from .model import Model


ENCODER_FIELDS = ("use_bert", "bert_model", "concept_dim", "char_dim", "char_filters", "char_output_dim", "hidden_dim", "gat_layers", "gat_heads")


def seed_everything(seed, threads=4):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    return device


def manifest(documents):
    return [{"doc_id": d.doc_id, "source_doc_id": d.source_doc_id,
             "text_sha256": hashlib.sha256("".join(d.tokens).casefold().encode("utf-8")).hexdigest()}
            for d in documents]


def check_manifest_overlap(records, documents):
    doc_ids = {r["doc_id"] for r in records}
    source_ids = {r["source_doc_id"] for r in records}
    hashes = {r["text_sha256"] for r in records}
    for record in manifest(documents):
        if record["doc_id"] in doc_ids or record["source_doc_id"] in source_ids or record["text_sha256"] in hashes:
            raise ValueError(f"Data leakage: {record['doc_id']} overlaps a training, pretraining or development-selection manifest")


def check_evaluation_split(checkpoint, documents):
    if "development_manifest" not in checkpoint:
        raise ValueError("Checkpoint lacks development-set provenance; retrain before held-out evaluation")
    check_manifest_overlap(checkpoint.get("training_manifest", []) + checkpoint.get("pretraining_manifest", []), documents)
    check_manifest_overlap(checkpoint["development_manifest"], [doc for doc in documents if doc.split != "dev"])


def _new_run_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output directory is not empty: {path}; choose a new run directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_checkpoint(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load_checkpoint(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or value.get("format") != "damr-checkpoint-1":
        raise ValueError("Expected a DAMR checkpoint with config/vocabulary; old baseline weights are not compatible")
    return value


def load_model(path, device="auto"):
    checkpoint = _load_checkpoint(path)
    if checkpoint.get("kind") != "resolver":
        raise ValueError("An encoder-only checkpoint must be fine-tuned before prediction")
    config = ModelConfig(**checkpoint["config"])
    vocab = Vocabulary.from_dict(checkpoint["vocab"])
    model = Model(config, vocab)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(resolve_device(device)).eval()
    return model, checkpoint


def predict(model, documents):
    predictions, types = {}, {}
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for doc in documents:
                result = model(doc, compute_loss=False)
                predictions[doc.doc_id] = result["clusters"]
                types[doc.doc_id] = result["type_logits"].argmax(-1).cpu().tolist()
    finally:
        model.train(was_training)
    return predictions, types


def evaluate_predictions(documents, predictions, scorer=None):
    if set(predictions) != {d.doc_id for d in documents}:
        raise ValueError("Prediction and gold document ID sets must match exactly")
    evaluator = CorefEvaluator()
    for doc in documents:
        if doc.gold_clusters is None:
            raise ValueError(f"{doc.doc_id}: evaluation requires amr_clusters (empty [] is valid gold)")
        evaluator.update(predictions[doc.doc_id], doc.gold_clusters)
    diagnostic = evaluator.compute()
    if scorer is None:
        return diagnostic
    with tempfile.TemporaryDirectory(prefix="damr-conll-") as folder:
        gold, pred = Path(folder) / "gold.conll", Path(folder) / "prediction.conll"
        write_conll(documents, None, gold)
        write_conll(documents, predictions, pred)
        result = official_score(gold, pred, scorer)
    result["local_diagnostic"] = diagnostic
    return result


def prediction_records(documents, predictions, types):
    return [{"doc_id": doc.doc_id, "source_doc_id": doc.source_doc_id,
             "node_ids": doc.node_ids,
             "clusters": [[doc.node_ids[i] for i in cluster] for cluster in predictions[doc.doc_id]],
             "node_types": types[doc.doc_id]} for doc in documents]


def parse_predictions(documents, records):
    if not isinstance(records, list):
        raise ValueError("Predictions must be a JSON list of document records")
    by_id = {}
    for record in records:
        if not isinstance(record, dict) or record.get("doc_id") in by_id:
            raise ValueError("Invalid or duplicate prediction record")
        by_id[record.get("doc_id")] = record
    if set(by_id) != {d.doc_id for d in documents}:
        raise ValueError("Prediction and input document ID sets must match exactly")
    predictions, types = {}, {}
    for doc in documents:
        record = by_id[doc.doc_id]
        if record.get("node_ids") != doc.node_ids or record.get("source_doc_id") != doc.source_doc_id:
            raise ValueError(f"{doc.doc_id}: predictions refer to a different graph inventory/source")
        index = {nid: i for i, nid in enumerate(doc.node_ids)}
        seen, converted = set(), []
        for cluster in record.get("clusters", []):
            if not isinstance(cluster, list) or not cluster:
                raise ValueError("Prediction clusters must be nonempty lists")
            indices = []
            for nid in cluster:
                if not isinstance(nid, str) or nid not in index or nid in seen:
                    raise ValueError(f"Unknown or multiply clustered predicted node: {nid}")
                seen.add(nid)
                indices.append(index[nid])
            converted.append(indices)
        predictions[doc.doc_id] = converted
        node_types = record.get("node_types")
        if not isinstance(node_types, list) or len(node_types) != len(doc.node_ids) or any(type(t) is not int or not 0 <= t < 6 for t in node_types):
            raise ValueError("Each predicted node needs a six-way integer type in node_types")
        types[doc.doc_id] = node_types
    return predictions, types


def _require_gold(documents, training=False):
    for doc in documents:
        if doc.gold_clusters is None:
            raise ValueError(f"{doc.doc_id}: supervised learning/evaluation requires amr_clusters")
        if training and any(label < 0 for label in doc.node_types):
            raise ValueError(f"{doc.doc_id}: annotate ALL six-way node types before supervised training; baseline five-way labels are insufficient")


def _step(loss, model, optimizer, clip):
    if not torch.isfinite(loss).item():
        raise ValueError("Non-finite training loss; inspect input/features before continuing")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()


def pretrain(config, documents, heldout, output, device="auto", threads=4):
    check_training_split(documents, "pretrain")
    if not heldout or any(d.split not in {"dev", "test"} for d in heldout):
        raise ValueError("Pretraining requires held-out dev/test annotation files for exclusion checking")
    if not all(d.synthetic for d in documents):
        coverage = {(d.corpus.casefold(), d.split) for d in heldout}
        required = {("ms-amr", "dev"), ("ms-amr", "test"), ("lp", "test")}
        if not required <= coverage:
            raise ValueError("Supply ALL MS-AMR dev/test and LP test files with --heldout before real-corpus pretraining")
    check_disjoint(documents, heldout)
    check_manifest_overlap(manifest(documents), heldout)
    if config.pretrain_scope == "document" and any(d.teacher_clusters is None for d in documents):
        raise ValueError("DocCorefVGAE requires offline teacher predictions in every pretraining document")
    seed_everything(config.seed, threads)
    config = replace(config, strategy="backbone")
    vocab = Vocabulary.build(documents)
    model = Model(config, vocab).to(resolve_device(device))
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=config.learning_rate)
    directory = _new_run_directory(output)
    history = []
    for epoch in range(1, config.pretrain_epochs + 1):
        model.train()
        order = list(documents)
        random.shuffle(order)
        totals = {name: 0.0 for name in ("loss", "edge", "kl", "coref")}
        for doc in order:
            optimizer.zero_grad(set_to_none=True)
            losses = model.pretrain_loss(doc, scope=config.pretrain_scope)
            _step(losses["loss"], model, optimizer, config.grad_clip)
            for name in totals:
                totals[name] += losses[name].detach().item()
        row = {"epoch": epoch, **{key: value / len(order) for key, value in totals.items()}}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        _save_checkpoint({"format": "damr-checkpoint-1", "kind": "encoder",
                          "config": config.to_dict(), "vocab": vocab.to_dict(),
                          "encoder": model.encoder_state_dict(), "epoch": epoch,
                          "pretraining_scope": config.pretrain_scope,
                          "pretraining_manifest": manifest(documents),
                          "exclusion_manifest": manifest(heldout)}, directory / "encoder.pt")
    (directory / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return directory / "encoder.pt"


def train(config, documents, dev, output, init_encoder=None, from_scratch=False,
          heldout=(), scorer=None, device="auto", threads=4):
    check_training_split(documents, "train")
    if not dev:
        raise ValueError("Checkpoint selection requires a nonempty development split")
    check_training_split(dev, "dev")
    if any(d.split not in {"dev", "test"} for d in heldout):
        raise ValueError("--heldout must contain only dev/test documents")
    _require_gold(documents, training=True)
    _require_gold(dev)
    check_disjoint(documents, list(dev) + list(heldout))
    check_manifest_overlap(manifest(documents), list(dev) + list(heldout))
    heldout_tests = [doc for doc in heldout if doc.split == "test"]
    check_disjoint(dev, heldout_tests)
    check_manifest_overlap(manifest(dev), heldout_tests)
    if init_encoder is None and not from_scratch:
        raise ValueError("Use --init-encoder for paper variants; --from-scratch explicitly enables an unpretrained ablation/smoke run")
    if init_encoder is not None and from_scratch:
        raise ValueError("--init-encoder and --from-scratch are mutually exclusive")
    seed_everything(config.seed, threads)
    initialization = _load_checkpoint(init_encoder) if init_encoder else None
    if initialization:
        if initialization.get("kind") != "encoder":
            raise ValueError("--init-encoder requires an encoder-only pretraining checkpoint")
        pretrained = ModelConfig(**initialization["config"])
        differences = [field for field in ENCODER_FIELDS if getattr(config, field) != getattr(pretrained, field)]
        if differences:
            raise ValueError(f"Encoder configuration mismatch: {', '.join(differences)}")
        if initialization["pretraining_scope"] != config.pretrain_scope:
            raise ValueError("Initialization scope does not match configuration's sentence/document pretraining")
        check_manifest_overlap(initialization["pretraining_manifest"], list(dev) + list(heldout))
        vocab = Vocabulary.from_dict(initialization["vocab"])
    else:
        vocab = Vocabulary.build(documents)
    model = Model(config, vocab).to(resolve_device(device))
    if initialization:
        model.load_encoder_state_dict(initialization["encoder"])
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=config.learning_rate)
    directory = _new_run_directory(output)
    history, best = [], -1.0
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = list(documents)
        random.shuffle(order)
        total_loss = 0.0
        for doc in order:
            optimizer.zero_grad(set_to_none=True)
            result = model(doc, compute_loss=True)
            _step(result["loss"], model, optimizer, config.grad_clip)
            total_loss += result["loss"].detach().item()
        predictions, _ = predict(model, dev)
        metrics = evaluate_predictions(dev, predictions, scorer)
        row = {"epoch": epoch, "train_loss": total_loss / len(order), "dev": metrics}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if metrics["average_f1"] > best:
            best = metrics["average_f1"]
            _save_checkpoint({"format": "damr-checkpoint-1", "kind": "resolver",
                              "config": config.to_dict(), "vocab": vocab.to_dict(),
                              "model": model.state_dict(), "epoch": epoch, "dev_metrics": metrics,
                              "training_manifest": manifest(documents),
                              "development_manifest": manifest(dev),
                              "pretraining_manifest": initialization["pretraining_manifest"] if initialization else [],
                              "pretraining_scope": initialization["pretraining_scope"] if initialization else None,
                              "synthetic_run": all(d.synthetic for d in documents)}, directory / "best.pt")
    (directory / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return directory / "best.pt"
