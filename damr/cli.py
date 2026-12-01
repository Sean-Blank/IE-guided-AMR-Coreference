import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

from .config import ModelConfig
from .data import Document, read_documents, write_documents


EXAMPLES = """快速开始（项目根目录）：
  python scripts/run_example.py
  python -m damr validate --data examples/lp.annotation.json
  python -m damr convert --format msamr --input examples/lp.amr --xml examples/lp.coref.xml --corpus LP --split test --output runs/lp.converted.json
  python -m damr pretrain --config configs/doccorefvgae.json --data DATA/pretrain.jsonl --heldout DATA/dev.jsonl DATA/test.jsonl DATA/lp.jsonl --output runs/pretrain
  python -m damr train --config configs/multitask_doccorefvgae.json --train DATA/train.jsonl --dev DATA/dev.jsonl --init-encoder runs/pretrain/encoder.pt --output runs/multitask
  python -m damr evaluate --checkpoint runs/multitask/best.pt --data DATA/lp.jsonl --output runs/lp.metrics.json

正式实验需要已授权语料、完整排除清单、BERT/CorefBERT本地权重及离线教师输出。
本实现按论文六分类、相邻根连接、边缘似然与BCE公式实现，不兼容旧基线权重；
普通GAT多头实现不声称逐位复刻旧基线的定制关系注意力。
--scorer 指向用户提供的官方CoNLL scorer.pl；未提供时只报告本地诊断指标。
LP仅作跨域测试；examples都是合成格式样例。D2S仅提供合并图导出，不伪造摘要结果。
"""


def _positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _output_file(path):
    path = Path(path)
    if path.exists():
        raise ValueError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_json(value, path):
    _output_file(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _heldout(paths):
    return [doc for path in (paths or []) for doc in read_documents(path)]


def build_parser():
    parser = argparse.ArgumentParser(description="论文 IE-guided AMR coreference 的独立可运行实现", epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="校验标注格式、偏移和共指链引用")
    validate.add_argument("--data", required=True)

    convert = sub.add_parser("convert", help="导入旧基线JSON或PENMAN+MS-AMR XML")
    convert.add_argument("--format", choices=["baseline", "msamr"], required=True)
    convert.add_argument("--input", required=True)
    convert.add_argument("--xml", help="msamr模式必需，句子必须有::tok分词")
    convert.add_argument("--corpus", required=True)
    convert.add_argument("--split", choices=["train", "dev", "test", "pretrain", "predict"], required=True)
    convert.add_argument("--type-labels", help="人工六分类JSON：doc_id -> node_id -> 类型名")
    convert.add_argument("--output", required=True)

    legacy = sub.add_parser("export-baseline", help="导出旧基线句内索引与角色标签格式")
    legacy.add_argument("--data", required=True)
    legacy.add_argument("--output", required=True)

    attach = sub.add_parser("attach-teacher", help="导入已缓存的固定IE教师预测，不调用外部API")
    attach.add_argument("--data", required=True)
    attach.add_argument("--predictions", required=True, help="JSON列表：每项含doc_id、sentences(id/tokens)、teacher")
    attach.add_argument("--output", required=True)

    pre = sub.add_parser("pretrain", help="句级VGAE或文档级DocCorefVGAE预训练")
    pre.add_argument("--data", required=True)
    pre.add_argument("--heldout", nargs="+", required=True, help="完整MS-AMR dev/test及LP test标注文件，用于排除泄漏")

    train = sub.add_parser("train", help="训练六分类、共指与可选多任务头，仅dev选模")
    train.add_argument("--train", required=True)
    train.add_argument("--dev", required=True)
    train.add_argument("--heldout", nargs="*", default=[], help="额外test文件，仅检查重叠，不参与选模")
    init = train.add_mutually_exclusive_group(required=True)
    init.add_argument("--init-encoder", help="对应sentence/document预训练checkpoint")
    init.add_argument("--from-scratch", action="store_true", help="明确启用无预训练消融，不能当作完整论文配置")
    train.add_argument("--scorer", help="官方CoNLL scorer.pl；提供后使用官方dev分数选模")
    for command in (pre, train):
        command.add_argument("--config", required=True)
        command.add_argument("--output", required=True, help="新的或空的运行目录")
        command.add_argument("--epochs", type=_positive)
        command.add_argument("--device", default="auto")
        command.add_argument("--threads", type=_positive, default=4)

    for name in ("predict", "evaluate"):
        command = sub.add_parser(name, help="无标签预测" if name == "predict" else "评估完整gold，不按预测提及筛选gold")
        command.add_argument("--checkpoint", required=True)
        command.add_argument("--data", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--device", default="auto")
        command.add_argument("--threads", type=_positive, default=4)
        if name == "evaluate":
            command.add_argument("--scorer")
            command.add_argument("--predictions-output")
            command.add_argument("--conll-dir", help="另存官方scorer输入，新目录")

    score = sub.add_parser("score", help="对保存的预测计算指标")
    score.add_argument("--gold", required=True)
    score.add_argument("--predictions", required=True)
    score.add_argument("--scorer")
    score.add_argument("--output", required=True)

    graphs = sub.add_parser("export-graphs", help="按预测链合并文档图，供外部固定D2S模型使用")
    graphs.add_argument("--data", required=True)
    graphs.add_argument("--predictions", required=True)
    graphs.add_argument("--output", required=True)
    return parser


def _run(args):
    if args.command == "validate":
        from importlib.resources import files
        import jsonschema
        documents = read_documents(args.data)
        schema = json.loads(files("damr").joinpath("annotation.schema.json").read_text(encoding="utf-8"))
        for doc in documents:
            jsonschema.Draft202012Validator(schema).validate(doc.raw)
        print(json.dumps({"valid": True, "documents": len(documents), "nodes": sum(len(d.node_ids) for d in documents), "synthetic": all(d.synthetic for d in documents)}, ensure_ascii=False))
        return
    if args.command == "convert":
        from .convert import import_baseline, import_msamr
        labels = _read_json(args.type_labels) if args.type_labels else None
        if args.format == "msamr":
            if not args.xml:
                raise ValueError("--xml is required for msamr conversion")
            docs = [import_msamr(args.input, args.xml, args.corpus, args.split, labels)]
        else:
            docs = import_baseline(args.input, args.corpus, args.split, labels)
        write_documents(docs, _output_file(args.output))
        print(json.dumps({"documents": len(docs), "missing_type_labels": sum(t < 0 for d in docs for t in d.node_types)}, ensure_ascii=False))
        return
    if args.command == "export-baseline":
        from .convert import export_baseline
        export_baseline(read_documents(args.data), _output_file(args.output))
        return
    if args.command == "attach-teacher":
        documents = read_documents(args.data)
        predictions = _read_json(args.predictions)
        if not isinstance(predictions, list):
            predictions = [predictions]
        by_id = {}
        for item in predictions:
            if not isinstance(item, dict) or item.get("doc_id") in by_id:
                raise ValueError("Invalid or duplicate teacher document")
            by_id[item.get("doc_id")] = item
        if set(by_id) != {d.doc_id for d in documents}:
            raise ValueError("Teacher cache must cover exactly the supplied document IDs")
        merged = []
        for doc in documents:
            item = by_id[doc.doc_id]
            expected = [(s["id"], s["tokens"]) for s in doc.raw["sentences"]]
            actual = [(s.get("id"), s.get("tokens")) for s in item.get("sentences", [])]
            if actual != expected:
                raise ValueError(f"{doc.doc_id}: teacher tokenization/sentence inventory differs")
            if not isinstance(item.get("teacher"), dict):
                raise ValueError(f"{doc.doc_id}: teacher field is required, even for empty predictions")
            raw = deepcopy(doc.raw)
            raw["teacher"] = item["teacher"]
            merged.append(Document.from_dict(raw))
        write_documents(merged, _output_file(args.output))
        return
    if args.command in {"train", "pretrain"}:
        from .training import pretrain, train
        config = ModelConfig.load(args.config)
        if args.epochs:
            config = replace(config, **{"pretrain_epochs" if args.command == "pretrain" else "epochs": args.epochs})
        if args.command == "pretrain":
            result = pretrain(config, read_documents(args.data), _heldout(args.heldout), args.output, args.device, args.threads)
        else:
            result = train(config, read_documents(args.train), read_documents(args.dev), args.output,
                           args.init_encoder, args.from_scratch, _heldout(args.heldout), args.scorer, args.device, args.threads)
        print(f"Checkpoint: {result}")
        return
    from .training import (check_evaluation_split, evaluate_predictions, load_model,
                           parse_predictions, predict, prediction_records, seed_everything)
    if args.command in {"predict", "evaluate"}:
        seed_everything(1024, args.threads)
        docs = read_documents(args.data)
        model, checkpoint = load_model(args.checkpoint, args.device)
        if args.command == "evaluate":
            check_evaluation_split(checkpoint, docs)
        predictions, types = predict(model, docs)
        records = prediction_records(docs, predictions, types)
        if args.command == "predict":
            _write_json(records, args.output)
        else:
            metrics = evaluate_predictions(docs, predictions, args.scorer)
            metrics["synthetic_data"] = all(d.synthetic for d in docs)
            metrics["synthetic_training"] = checkpoint.get("synthetic_run", False)
            _write_json(metrics, args.output)
            print(json.dumps(metrics, ensure_ascii=False))
            if args.predictions_output:
                _write_json(records, args.predictions_output)
            if args.conll_dir:
                from .evaluation import write_conll
                directory = Path(args.conll_dir)
                if directory.exists():
                    raise ValueError("--conll-dir must be a new directory")
                directory.mkdir(parents=True)
                write_conll(docs, None, directory / "gold.conll")
                write_conll(docs, predictions, directory / "prediction.conll")
        return
    docs = read_documents(args.gold if args.command == "score" else args.data)
    predictions, types = parse_predictions(docs, _read_json(args.predictions))
    if args.command == "score":
        _write_json(evaluate_predictions(docs, predictions, args.scorer), args.output)
    else:
        from .document_graph import merge_document
        graphs = [merge_document(d, predictions[d.doc_id], types[d.doc_id]) for d in docs]
        _write_json(graphs, args.output)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _run(args)
    except (ValueError, FileNotFoundError, ImportError) as exc:
        parser.exit(2, f"error: {exc}\n")
