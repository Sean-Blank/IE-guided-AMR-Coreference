from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest

from damr.config import ModelConfig
from damr.data import Document, read_documents
from damr.training import check_evaluation_split, check_manifest_overlap, load_model, manifest, parse_predictions, predict, prediction_records, pretrain, train


ROOT = Path(__file__).resolve().parents[1]


def example(name):
    return read_documents(ROOT / "examples" / (name + ".annotation.json"))


def tiny_config():
    return ModelConfig.load(ROOT / "configs/smoke.json")


def test_end_to_end_pretrain_transfer_reload_and_label_free_inference(tmp_path):
    config = tiny_config()
    training, dev, lp = example("train"), example("dev"), example("lp")
    encoder = pretrain(config, example("pretrain"), dev + lp, tmp_path / "pre", "cpu", 1)
    checkpoint = train(config, training, dev, tmp_path / "train", init_encoder=encoder, heldout=lp, device="cpu", threads=1)
    first, metadata = load_model(checkpoint, "cpu")
    second, _ = load_model(checkpoint, "cpu")
    result = predict(first, lp)
    assert result == predict(second, lp)
    assert metadata["pretraining_scope"] == "document"
    assert metadata["synthetic_run"] is True
    assert metadata["development_manifest"] == manifest(dev)
    check_evaluation_split(metadata, dev)
    check_evaluation_split(metadata, lp)
    raw = deepcopy(lp[0].raw)
    raw.pop("amr_clusters")
    raw.pop("teacher", None)
    raw.pop("text_gold", None)
    for sentence in raw["sentences"]:
        for node in sentence["nodes"]:
            node.pop("type", None)
            node.pop("implicit_role", None)
    assert predict(first, [Document.from_dict(raw)]) == result
    records = prediction_records(lp, *result)
    assert parse_predictions(lp, records) == result
    records[0]["node_ids"] = records[0]["node_ids"][::-1]
    with pytest.raises(ValueError, match="inventory"):
        parse_predictions(lp, records)


def test_reject_training_leakage_before_model_loading(tmp_path):
    dev = example("dev")
    raw = deepcopy(dev[0].raw)
    raw["split"] = "train"
    raw["doc_id"] += "renamed"
    with pytest.raises(ValueError, match="leakage"):
        train(tiny_config(), [Document.from_dict(raw)], dev, tmp_path / "bad", from_scratch=True)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("renamed_source", [False, True])
def test_dev_test_overlap_is_rejected_before_optimization(tmp_path, renamed_source):
    dev = example("dev")
    raw = deepcopy(dev[0].raw)
    raw.update(doc_id="renamed-test", split="test")
    if renamed_source:
        raw["source_doc_id"] = "renamed-source"
    with pytest.raises(ValueError, match="leakage"):
        train(tiny_config(), example("train"), dev, tmp_path / "contaminated", from_scratch=True,
              heldout=[Document.from_dict(raw)], device="cpu", threads=1)
    assert not (tmp_path / "contaminated").exists()


def test_development_provenance_guards_cli_test_evaluation(tmp_path, monkeypatch):
    from damr.cli import main
    import damr.training as training_module
    from damr.data import write_documents

    dev = example("dev")
    checkpoint = {"training_manifest": manifest(example("train")), "pretraining_manifest": [],
                  "development_manifest": manifest(dev)}
    raw = deepcopy(dev[0].raw)
    raw.update(doc_id="dev-renamed-as-test", source_doc_id="also-renamed", split="test")
    disguised = Document.from_dict(raw)
    with pytest.raises(ValueError, match="leakage"):
        check_evaluation_split(checkpoint, [disguised])
    check_evaluation_split(checkpoint, dev)
    check_evaluation_split(checkpoint, example("lp"))
    with pytest.raises(ValueError, match="provenance"):
        check_evaluation_split({"training_manifest": [], "pretraining_manifest": []}, example("lp"))
    path = tmp_path / "test.json"
    write_documents([disguised], path)
    monkeypatch.setattr(training_module, "load_model", lambda *args: (None, checkpoint))
    monkeypatch.setattr(training_module, "predict", lambda *args: pytest.fail("Leaked test data reached prediction"))
    output = tmp_path / "metrics.json"
    with pytest.raises(SystemExit) as exc:
        main(["evaluate", "--checkpoint", "unused.pt", "--data", str(path), "--output", str(output)])
    assert exc.value.code == 2 and not output.exists()


def test_lp_alias_cannot_select_checkpoints(tmp_path):
    raw = deepcopy(example("lp")[0].raw)
    raw.update(corpus="Little Prince", split="dev")
    with pytest.raises(ValueError, match="held-out"):
        train(tiny_config(), example("train"), [Document.from_dict(raw)], tmp_path / "bad", from_scratch=True)


def test_checkpoint_manifest_catches_relabelled_source_text():
    training = example("train")
    raw = deepcopy(training[0].raw)
    raw.update(doc_id="new-id", source_doc_id="new-source", split="test")
    with pytest.raises(ValueError, match="leakage"):
        check_manifest_overlap(manifest(training), [Document.from_dict(raw)])


def test_real_pretraining_requires_all_exclusion_splits(tmp_path):
    raw = deepcopy(example("pretrain")[0].raw)
    raw["synthetic"] = False
    raw["corpus"] = "AMR-gold"
    with pytest.raises(ValueError, match="ALL MS-AMR"):
        pretrain(tiny_config(), [Document.from_dict(raw)], example("dev"), tmp_path / "bad", "cpu", 1)


def test_missing_gold_types_are_not_inferred_as_ground_truth(tmp_path):
    raw = deepcopy(example("train")[0].raw)
    raw["sentences"][0]["nodes"][0].pop("type")
    with pytest.raises(ValueError, match="ALL six-way"):
        train(tiny_config(), [Document.from_dict(raw)], example("dev"), tmp_path / "bad", from_scratch=True)


def test_prediction_ids_cannot_silently_drop_documents():
    with pytest.raises(ValueError, match="sets must match"):
        parse_predictions(example("lp"), [])


def test_cli_schema_and_native_conversion(tmp_path):
    commands = [
        ["validate", "--data", str(ROOT / "examples/lp.annotation.json")],
        ["convert", "--format", "msamr", "--input", str(ROOT / "examples/lp.amr"), "--xml", str(ROOT / "examples/lp.coref.xml"), "--corpus", "LP", "--split", "test", "--output", str(tmp_path / "converted.json")],
    ]
    for args in commands:
        completed = subprocess.run([sys.executable, "-m", "damr", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        assert completed.returncode == 0, completed.stderr
    converted = read_documents(tmp_path / "converted.json")[0]
    original = example("lp")[0]
    assert converted.node_ids == original.node_ids
    assert converted.node_types == original.node_types
    assert converted.node_alignments == original.node_alignments
    assert {tuple(sorted(c)) for c in converted.gold_clusters} == {tuple(sorted(c)) for c in original.gold_clusters}


def test_empty_prediction_clusters_and_type_validation():
    docs = example("lp")
    records = prediction_records(docs, {d.doc_id: [] for d in docs}, {d.doc_id: [0] * len(d.node_ids) for d in docs})
    assert parse_predictions(docs, records)[0] == {d.doc_id: [] for d in docs}
    records[0]["node_types"][0] = True
    with pytest.raises(ValueError, match="six-way"):
        parse_predictions(docs, records)
