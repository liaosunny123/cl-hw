import json
from pathlib import Path

import numpy as np
import pytest
import torch

from data import IGNORE_INDEX, PretrainData

REAL_DATA = Path(__file__).resolve().parents[1] / "datasets" / "zh-baseline-5b-data" / "pretrain"


def make_dataset(tmp_path: Path, n_tokens: int, seq_len: int, seed: int = 42) -> np.ndarray:
    tokens = (np.arange(n_tokens) % 20000 + 10).astype("<u2")
    tokens.tofile(tmp_path / "train.bin")
    n_seqs = -(-n_tokens // seq_len)
    np.save(tmp_path / "order.npy", np.random.default_rng(seed).permutation(n_seqs).astype(np.uint32))
    manifest = {
        "training_tokens": n_tokens,
        "token_file": "train.bin",
        "token_dtype": "<u2",
        "context_length": seq_len,
        "sequence_count": n_seqs,
        "order_file": "order.npy",
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tokens.astype(np.int64)


def reference(tokens: np.ndarray, s: int, L: int, bos: int = 1) -> tuple[list, list]:
    inputs, targets = [], []
    for j in range(L):
        t = s * L + j
        targets.append(int(tokens[t]) if t < len(tokens) else IGNORE_INDEX)
        inputs.append(bos if t == 0 else int(tokens[min(t - 1, len(tokens) - 1)]))
    return inputs, targets


@pytest.fixture
def small(tmp_path):
    tokens = make_dataset(tmp_path, n_tokens=8 * 10 + 4, seq_len=8)  # last sequence has 4 valid tokens
    return PretrainData(tmp_path), tokens


def test_sequences_match_spec(small):
    data, tokens = small
    assert data.num_sequences == 11
    inputs, targets = data.sequences(range(data.num_sequences))
    for s in range(data.num_sequences):
        want_in, want_tgt = reference(tokens, s, data.seq_len)
        assert inputs[s].tolist() == want_in
        assert targets[s].tolist() == want_tgt


def test_bos_and_tail(small):
    data, tokens = small
    inputs, targets = data.sequences([0, 10])
    assert inputs[0, 0] == 1 and targets[0, 0] == tokens[0]
    assert (targets[1, :4] != IGNORE_INDEX).all() and (targets[1, 4:] == IGNORE_INDEX).all()
    assert (inputs[1, 4:] == tokens[-1]).all()


def test_steps_cover_order_exactly_once(small):
    data, _ = small
    B = 4
    assert data.num_steps(B) == 3
    seen = []
    for step in range(data.num_steps(B)):
        _, targets = data.batch(step, B)
        for row in targets:
            seen.append(int(row[0]))
    first_targets = [int(data.sequences([s])[1][0, 0]) for s in data.order]
    assert seen == first_targets
    with pytest.raises(IndexError):
        data.batch(data.num_steps(B), B)


@pytest.mark.parametrize("world_size", [1, 2, 3])
def test_ranks_partition_global_batch(small, world_size):
    data, _ = small
    B = 4
    for step in range(data.num_steps(B)):
        full_in, full_tgt = data.batch(step, B)
        parts = [data.batch(step, B, rank=r, world_size=world_size) for r in range(world_size)]
        torch.testing.assert_close(torch.cat([p[0] for p in parts]), full_in)
        torch.testing.assert_close(torch.cat([p[1] for p in parts]), full_tgt)


def test_manifest_mismatch_raises(tmp_path):
    make_dataset(tmp_path, n_tokens=64, seq_len=8)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["training_tokens"] = 65
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        PretrainData(tmp_path)


@pytest.mark.skipif(not REAL_DATA.exists(), reason="course dataset not present")
def test_real_dataset():
    data = PretrainData(REAL_DATA)
    assert data.seq_len == 1024
    assert data.num_tokens == 5_000_000_000
    assert data.num_sequences == 4_882_813
    assert np.bincount(data.order, minlength=data.num_sequences).max() == 1
    assert data.num_steps(64) == 76_294

    inputs, targets = data.sequences([0, data.num_sequences - 1])
    assert inputs[0, 0] == 1
    assert (targets[1] != IGNORE_INDEX).sum() == 512
    assert targets.max() < 24000 and inputs.max() < 24000

    x, y = data.batch(0, 64)
    assert x.shape == y.shape == (64, 1024) and x.dtype == torch.int64
    torch.testing.assert_close(x[:, 1:], y[:, :-1])
    x_last, _ = data.batch(data.num_steps(64) - 1, 64)
    assert x_last.shape[0] == data.num_sequences - 64 * (data.num_steps(64) - 1)
