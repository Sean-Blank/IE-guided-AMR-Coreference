import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from damr.config import ModelConfig
from damr.data import Document, read_documents
from damr.document_graph import merge_document
from damr.training import evaluate_predictions, load_model, predict, prediction_records, pretrain, train


def run(output=None):
    if output is None:
        (ROOT / "runs").mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="smoke-", dir=ROOT / "runs"))
    else:
        output = Path(output).resolve()
        if output.exists() and any(output.iterdir()):
            raise ValueError("Choose an empty output directory")
        output.mkdir(parents=True, exist_ok=True)
    config = ModelConfig.load(ROOT / "configs/smoke.json")
    training = read_documents(ROOT / "examples/train.annotation.json")
    development = read_documents(ROOT / "examples/dev.annotation.json")
    pretraining = read_documents(ROOT / "examples/pretrain.annotation.json")
    lp = read_documents(ROOT / "examples/lp.annotation.json")
    for index, doc in enumerate(development):
        raw = deepcopy(doc.raw)
        raw["teacher"] = {"mentions": [], "clusters": {"entity": [], "event": []},
                          "provenance": {"source": "synthetic-empty-cache-for-interface-test"}}
        development[index] = Document.from_dict(raw)
    encoders = {}
    for scope in ("sentence", "document"):
        encoders[scope] = pretrain(replace(config, pretrain_scope=scope), pretraining,
                                  development + lp, output / (scope + "-pretrain"), "cpu", 1)
    variants = [("inference_enrichment", "enrichment", "sentence"),
                ("multitask", "multitask", "sentence"),
                ("doccorefvgae", "backbone", "document"),
                ("inference_doccorefvgae", "enrichment", "document"),
                ("multitask_doccorefvgae", "multitask", "document")]
    for name, strategy, scope in variants:
        variant = replace(config, strategy=strategy, pretrain_scope=scope)
        checkpoint = train(variant, training, development, output / name,
                           init_encoder=encoders[scope], heldout=lp, device="cpu", threads=1)
        model, _ = load_model(checkpoint, "cpu")
        predictions, types = predict(model, lp)
        records = prediction_records(lp, predictions, types)
        metrics = evaluate_predictions(lp, predictions)
        metrics.update({"synthetic_data": True, "synthetic_training": True,
                        "purpose": "interface smoke test, not paper reproduction"})
        folder = output / name
        (folder / "lp.predictions.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        (folder / "lp.metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        merged = [merge_document(d, predictions[d.doc_id], types[d.doc_id]) for d in lp]
        (folder / "lp.merged.json").write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        unlabeled = []
        for doc in lp:
            raw = deepcopy(doc.raw)
            raw.pop("amr_clusters", None)
            raw.pop("text_gold", None)
            if strategy != "enrichment":
                raw.pop("teacher", None)
            for sentence in raw["sentences"]:
                for node in sentence["nodes"]:
                    node.pop("type", None)
                    node.pop("implicit_role", None)
            unlabeled.append(Document.from_dict(raw))
        assert predict(model, unlabeled) == (predictions, types), "Gold labels or forbidden teacher data affected inference"
    print(json.dumps({"synthetic_smoke_passed": True, "variants": len(variants), "output": str(output)}, ensure_ascii=False))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线CPU验证全部五种配置；随机小模型，不下载权重，不复现论文分数")
    parser.add_argument("--output")
    run(parser.parse_args().output)
