import json
from pathlib import Path

import pytest

from model import ModelConfig, Transformer
from results_table import build, collect, main

ROOT = Path(__file__).resolve().parents[1]


def test_tied_deep_config():
    base = ModelConfig.from_json(ROOT / "configs" / "baseline.json").to_dict()
    deep = ModelConfig.from_json(ROOT / "configs" / "tied_deep.json")
    assert {k for k in base if base[k] != deep.to_dict()[k]} == {"tie_embeddings", "n_layer"}
    assert deep.n_layer == 15 and deep.tie_embeddings
    with __import__("torch").device("meta"):
        model = Transformer(deep)
    assert model.num_params() == 91_567_360
    assert abs(model.num_params() / 91_686_016 - 1) < 0.002  # within 0.2% of the baseline budget


def write_run(path, params, gpu_hours, bpb, clue, zhoblimp, acc):
    (path / "run").mkdir(parents=True)
    (path / "eval").mkdir(parents=True)
    (path / "run" / "summary.json").write_text(json.dumps({
        "num_params": params, "tokens_seen": 5_000_000_000, "gpu_hours": gpu_hours,
        "train_tok_per_s": 260000.0, "peak_mem_gb": 16.8, "env": {"gpu": "RTX 5090"}}))
    (path / "eval" / "results.json").write_text(json.dumps({
        "num_params": params, "model_config": {"n_layer": 12},
        "test_bpb": {"fineweb2": bpb, "wikipedia": bpb + 0.1},
        "tasks": {
            "clue/afqmc": {"accuracy": acc, "n": 4316},
            "clue/cmrc2018": {"em": 0.01, "f1": 0.1, "n": 3219},
            "clue/clue_diagnostics": {"accuracy": None, "n": 514},
            "fewclue/csl": {"accuracy": acc, "n": 2838},
            "zhoblimp": {"accuracy": zhoblimp, "n": 35400, "phenomena": {"BA": 0.6, "passive": 0.5}},
        },
        "summary": {"clue_avg_accuracy": clue, "fewclue_avg_accuracy": acc, "zhoblimp_accuracy": zhoblimp}}))
    return path


def test_table_has_values_and_deltas(tmp_path):
    a = write_run(tmp_path / "a", 91_686_016, 5.2, 1.20, 0.40, 0.70, 0.42)
    b = write_run(tmp_path / "b", 76_326_016, 5.1, 1.22, 0.39, 0.69, 0.41)
    main(["--model", f"baseline={a / 'run'}:{a / 'eval'}", "--model", f"tied={b / 'run'}:{b / 'eval'}",
          "--out-dir", str(tmp_path / "out")])
    md = (tmp_path / "out" / "results_table.md").read_text()
    assert "91,686,016" in md and "76,326,016" in md and "-15,360,016" not in md
    assert "-15,360,000" in md  # params delta
    assert "+0.0200" in md  # FineWeb2 BPB delta
    assert "-0.0100" in md  # CLUE avg delta
    assert "| clue/afqmc | 4,316 |" in md and "| fewclue/csl |" in md
    assert "clue_diagnostics" not in md  # no accuracy, dropped from the subtask table
    assert "| BA |" in md and "## ZhoBLiMP" in md and "0.1000" in md  # F1 table present
    data = json.loads((tmp_path / "out" / "results_table.json").read_text())
    assert data["tied"]["bpb/wikipedia"] == pytest.approx(1.32)


def test_missing_pieces_render_as_dash(tmp_path):
    a = write_run(tmp_path / "a", 91_686_016, 5.2, 1.20, 0.40, 0.70, 0.42)
    data = {"baseline": collect(a / "run", a / "eval"), "tied": collect(tmp_path / "nope", tmp_path / "nope")}
    md = build(data)
    assert md.count("—") >= len(data["baseline"]) - 1
    assert "## 主表" in md
