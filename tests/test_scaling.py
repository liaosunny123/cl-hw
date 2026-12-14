import json
from pathlib import Path

import pytest
import torch

from model import ModelConfig, Transformer
from scaling_summary import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,params,tied_params", [("scale_s", 22_126_336, 15_982_336),
                                                      ("scale_m", 40_266_624, 31_050_624)])
def test_scaling_configs(name, params, tied_params):
    base = ModelConfig.from_json(ROOT / "configs" / "baseline.json").to_dict()
    untied = ModelConfig.from_json(ROOT / "configs" / f"{name}.json")
    tied = ModelConfig.from_json(ROOT / "configs" / f"{name}_tied.json")
    assert {k for k in base if base[k] != untied.to_dict()[k]} == {"d_model", "n_head", "d_ff"}
    assert {k for k, v in untied.to_dict().items() if tied.to_dict()[k] != v} == {"tie_embeddings"}
    assert untied.n_head * untied.head_dim == untied.d_model and untied.n_layer == 12
    with torch.device("meta"):
        assert Transformer(untied).num_params() == params
        assert Transformer(tied).num_params() == tied_params


def write_eval(path: Path, d: int, tie: bool, params: int, bpb: float, zh: float) -> Path:
    path.mkdir(parents=True)
    (path / "results.json").write_text(json.dumps({
        "num_params": params,
        "model_config": {"vocab_size": 24000, "d_model": d, "tie_embeddings": tie},
        "test_bpb": {"fineweb2": bpb, "wikipedia": bpb - 0.05},
        "summary": {"zhoblimp_accuracy": zh}}))
    return path


def test_summary(tmp_path):
    pairs = []
    for label, d, p, pt, bu, bt in [("92M", 640, 91_686_016, 76_326_016, 1.20, 1.21),
                                    ("S", 256, 22_126_336, 15_982_336, 1.60, 1.58)]:
        u = write_eval(tmp_path / f"{label}_u", d, False, p, bu, 0.70)
        t = write_eval(tmp_path / f"{label}_t", d, True, pt, bt, 0.71)
        pairs += ["--pair", f"{label}={u},{t}"]
    main([*pairs, "--out-dir", str(tmp_path / "out")])
    rows = json.loads((tmp_path / "out" / "scaling.json").read_text())
    assert [r["scale"] for r in rows] == ["S", "92M"]  # sorted by size
    assert rows[0]["delta/bpb/fineweb2"] == pytest.approx(-0.02)
    assert rows[1]["delta/bpb/wikipedia"] == pytest.approx(0.01)
    assert rows[0]["untied"]["embedding_share"] == pytest.approx(2 * 24000 * 256 / 22_126_336)
    assert rows[1]["param_saving"] == pytest.approx(15_360_000 / 91_686_016)
    md = (tmp_path / "out" / "scaling.md").read_text()
    assert "22,126,336 → 15,982,336" in md and "-0.0200" in md and "+0.0100" in md
    assert (tmp_path / "out" / "scaling_tying.png").exists()
