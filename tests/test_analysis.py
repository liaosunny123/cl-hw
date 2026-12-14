import json
import math

import numpy as np
import pytest
import torch

from analyze_tying import (
    BUCKET_LABELS, bucket_of, count_tokens, embedding_geometry, frequency_loss, knn, knn_overlap,
    plot_frequency_loss, plot_norms,
)
from model import ModelConfig, Transformer
from plot_curves import load_metrics, plot_runs, smooth


def write_metrics(path, rows):
    path.mkdir(parents=True, exist_ok=True)
    (path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def fake_run(path, offset, resumed=False):
    rows = [{"type": "launch"}]
    for step in range(10, 101, 10):
        rows.append({"type": "train", "step": step, "tokens": step * 65536, "loss": 5 + offset - step / 100,
                     "lr": 1e-3, "tok_per_s": 2e5, "gpu_hours": step / 1000, "peak_mem_gb": 16.0})
        if step % 50 == 0:
            rows.append({"type": "eval", "step": step, "tokens": step * 65536,
                         "dev_bpb/fineweb2": 2 + offset - step / 1000, "dev_bpb/wikipedia": 2.2 + offset})
    if resumed:
        rows.append({"type": "launch"})
        rows.append({"type": "train", "step": 100, "tokens": 100 * 65536, "loss": 123.0, "lr": 1e-3,
                     "tok_per_s": 2e5, "gpu_hours": 0.2, "peak_mem_gb": 16.0})
    write_metrics(path, rows)


def test_load_metrics_keeps_last_record_per_step(tmp_path):
    fake_run(tmp_path / "a", 0.0, resumed=True)
    train, evals = load_metrics(tmp_path / "a")
    assert [r["step"] for r in train] == list(range(10, 101, 10))
    assert train[-1]["loss"] == 123.0
    assert [r["step"] for r in evals] == [50, 100]


def test_smooth():
    assert smooth([1, 2, 3, 4, 5], 2).tolist() == [1, 2, 3, 4, 5]  # linear data is a fixed point
    assert smooth([0, 3] * 20, 2)[:10].tolist() == [0, 3] * 5  # early points untouched
    assert smooth([0, 3] * 20, 2)[25] == pytest.approx(1.0)  # i=25: window y[24:27] = 0, 3, 0
    assert smooth([1, 2], 5).tolist() == [1, 2]


def test_plot_runs(tmp_path):
    fake_run(tmp_path / "base", 0.0)
    fake_run(tmp_path / "tied", 0.1)
    summary = plot_runs({"baseline": tmp_path / "base", "tied": tmp_path / "tied"}, tmp_path / "fig", window=3)
    for f in ("train_loss.png", "dev_bpb.png", "dev_bpb_delta.png", "lr_schedule.png", "curves_summary.json"):
        assert (tmp_path / "fig" / f).exists()
    assert summary["tied"]["dev_bpb/fineweb2"] == pytest.approx(summary["baseline"]["dev_bpb/fineweb2"] + 0.1)


def test_buckets_and_counts(tmp_path):
    assert bucket_of(np.array([0, 1, 999, 1000, 10**7, 10**9])).tolist() == [0, 1, 1, 2, 6, 6]
    tokens = np.random.default_rng(0).integers(0, 50, 1000).astype("<u2")
    tokens.tofile(tmp_path / "t.bin")
    (tmp_path / "manifest.json").write_text(json.dumps({"token_file": "t.bin", "token_dtype": "<u2"}))
    counts = count_tokens(tmp_path, chunk=128, vocab_size=64)
    assert counts.tolist() == np.bincount(tokens, minlength=64).tolist()


def tiny_models():
    torch.manual_seed(0)
    kw = dict(vocab_size=64, n_layer=1, d_model=16, n_head=2, head_dim=8, d_ff=32, max_seq_len=16)
    return {"baseline": Transformer(ModelConfig(**kw)).eval(),
            "tied": Transformer(ModelConfig(**kw, tie_embeddings=True)).eval()}


def test_frequency_loss_partitions_total_nll(tmp_path):
    models = tiny_models()
    x = torch.randint(0, 64, (5, 16))
    y = torch.randint(0, 64, (5, 16))
    y[-1, 10:] = -100

    class FakeEval:
        sets = {"fineweb2": (x, y, 1000)}

    counts = np.array([0] * 4 + [10] * 20 + [5000] * 20 + [10**6] * 20)
    report = frequency_loss(models, FakeEval(), counts)
    src = report["sources"]["fineweb2"]
    assert sum(src["n_targets"]) == int((y != -100).sum())
    for name, model in models.items():
        _, total = model(x, y, reduction="sum")
        m = src["models"][name]
        recon = sum(v * n for v, n in zip(m["mean_nll"], src["n_targets"]) if v is not None)
        assert recon == pytest.approx(total.item(), rel=1e-4)
        assert m["bpb"] == pytest.approx(total.item() / (math.log(2) * 1000), rel=1e-4)
        assert sum(m["nll_share"]) == pytest.approx(1.0)
    plot_frequency_loss(report, tmp_path)
    assert (tmp_path / "freq_loss.png").exists() and (tmp_path / "freq_loss_delta.png").exists()


def test_knn_and_overlap():
    m = torch.randn(30, 8)
    ids = torch.arange(5)
    a = knn(m, ids, 4)
    assert not (a == ids[:, None]).any()
    assert knn_overlap(a, a) == 1.0
    rot, _ = torch.linalg.qr(torch.randn(8, 8))
    assert knn_overlap(a, knn(m @ rot, ids, 4)) == 1.0


def test_embedding_geometry(tmp_path):
    class FakeSP:
        pieces = {"北京": 7, "苹果": 9}

        def piece_to_id(self, w):
            return self.pieces.get(w, 0)

        def unk_id(self):
            return 0

        def id_to_piece(self, i):
            return {v: k for k, v in self.pieces.items()}.get(i, f"<{i}>")

    counts = np.array([0] * 4 + [10**4 + i for i in range(60)])
    report = embedding_geometry(tiny_models(), counts, FakeSP(), n_sample=20, k=5)
    assert set(report["matrices"]) == {"baseline/input", "baseline/output", "tied/tied"}
    assert set(report["matrices"]["tied/tied"]["neighbors"]) == {"北京", "苹果"}
    assert len(report["knn_overlap"]["pairs"]) == 3
    assert len(report["input_vs_output_row_cosine"]["baseline"]["mean_by_bucket"]) == len(BUCKET_LABELS)
    plot_norms(report, tmp_path)
    assert (tmp_path / "embedding_norms.png").exists()
