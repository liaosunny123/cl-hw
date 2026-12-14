import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from bpb import BPBEval
from data import IGNORE_INDEX
from model import ModelConfig, Transformer
from train import lr_at, main

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "zh-baseline-5b-data"
SEQ_LEN = 16


@pytest.fixture
def setup(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    n_tokens = SEQ_LEN * 40 - 5
    rng = np.random.default_rng(0)
    rng.integers(4, 128, n_tokens).astype("<u2").tofile(data_dir / "train.bin")
    n_seqs = -(-n_tokens // SEQ_LEN)
    np.save(data_dir / "order.npy", rng.permutation(n_seqs).astype(np.uint32))
    (data_dir / "manifest.json").write_text(json.dumps({
        "training_tokens": n_tokens, "token_file": "train.bin", "token_dtype": "<u2",
        "context_length": SEQ_LEN, "sequence_count": n_seqs, "order_file": "order.npy",
    }))
    cfg = ModelConfig(vocab_size=128, n_layer=2, d_model=32, n_head=4, head_dim=8, d_ff=64, max_seq_len=SEQ_LEN)
    cfg_path = tmp_path / "model.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()))
    return tmp_path, data_dir, cfg_path


def run(tmp_path, data_dir, cfg_path, out, *extra):
    main([
        "--model-config", str(cfg_path), "--data-dir", str(data_dir), "--out-dir", str(tmp_path / out),
        "--global-batch", "8", "--no-compile", "--dtype", "fp32",
        "--log-every", "1", "--eval-every", "0", "--ckpt-every", "100", "--keep-every", "0", *extra,
    ])
    return tmp_path / out


def final_weights(out_dir):
    return torch.load(out_dir / "model_final.pt", weights_only=True)["model"]


def test_lr_schedule():
    total, warm, peak, floor = 1000, 10, 1e-3, 1e-4
    assert lr_at(0, total, warm, peak, floor) == pytest.approx(peak / warm)
    assert lr_at(warm - 1, total, warm, peak, floor) == pytest.approx(peak)
    assert lr_at(warm, total, warm, peak, floor) == pytest.approx(peak)
    assert lr_at((total + warm) // 2, total, warm, peak, floor) == pytest.approx((peak + floor) / 2, rel=1e-2)
    assert lr_at(total, total, warm, peak, floor) == pytest.approx(floor)
    lrs = [lr_at(s, total, warm, peak, floor) for s in range(warm, total)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))


def test_full_run_outputs(setup):
    out = run(*setup, "full", "--micro-batch", "8")
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in records if r["type"] == "train"]
    assert [r["step"] for r in train] == [1, 2, 3, 4, 5]
    assert train[-1]["tokens"] == SEQ_LEN * 40 - 5
    assert all(math.isfinite(r["loss"]) and r["tok_per_s"] > 0 for r in train)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["steps"] == 5 and summary["tokens_seen"] == SEQ_LEN * 40 - 5
    run_info = json.loads((out / "run.json").read_text())
    assert run_info["total_steps"] == 5 and run_info["warmup_steps"] == 1


def test_resume_is_exact(setup):
    full = final_weights(run(*setup, "full", "--micro-batch", "8"))
    out = run(*setup, "split", "--micro-batch", "8", "--max-steps", "2")
    assert not (out / "model_final.pt").exists()
    assert torch.load(out / "ckpt_latest.pt", weights_only=True)["step"] == 2
    resumed = final_weights(run(*setup, "split", "--micro-batch", "8"))
    for k in full:
        torch.testing.assert_close(resumed[k], full[k], rtol=0, atol=0)


def test_resume_rejects_changed_schedule(setup):
    run(*setup, "out", "--micro-batch", "8", "--max-steps", "1")
    with pytest.raises(ValueError, match="lr"):
        run(*setup, "out", "--micro-batch", "8", "--lr", "5e-4")


def test_grad_accumulation_matches_full_batch(setup):
    full = final_weights(run(*setup, "mb8", "--micro-batch", "8"))
    accum = final_weights(run(*setup, "mb2", "--micro-batch", "2"))
    for k in full:
        torch.testing.assert_close(accum[k], full[k], rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not DATA.exists(), reason="course dataset not present")
def test_bpb_untrained_model_near_uniform():
    ev = BPBEval(DATA / "eval" / "bpb", DATA / "tokenizer" / "tokenizer.model", split="dev")
    torch.manual_seed(0)
    model = Transformer(ModelConfig(n_layer=1, d_model=64, n_head=2, head_dim=32, d_ff=64))
    result = ev.evaluate(model, batch_size=32)
    for source, (_, targets, n_bytes) in ev.sets.items():
        n_targets = (targets != IGNORE_INDEX).sum().item()
        uniform = n_targets * math.log(24000) / (math.log(2) * n_bytes)
        assert result[source] == pytest.approx(uniform, rel=0.05)
