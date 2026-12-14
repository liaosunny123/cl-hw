import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from model import ModelConfig, Transformer, apply_rope, rope_cos_sin

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PARAMS = 91_686_016
TIED_PARAMS = 76_326_016


def tiny_config(**overrides) -> ModelConfig:
    kw = dict(vocab_size=128, n_layer=2, d_model=64, n_head=4, head_dim=16, d_ff=96, max_seq_len=32)
    kw.update(overrides)
    return ModelConfig(**kw)


@pytest.fixture(scope="module")
def baseline() -> Transformer:
    torch.manual_seed(0)
    return Transformer(ModelConfig.from_json(ROOT / "configs" / "baseline.json"))


def test_baseline_config_file_matches_defaults():
    assert ModelConfig.from_json(ROOT / "configs" / "baseline.json") == ModelConfig()


def test_baseline_param_count(baseline):
    assert baseline.num_params() == BASELINE_PARAMS


def test_param_breakdown(baseline):
    cfg = baseline.cfg
    per_layer = (
        4 * cfg.d_model * cfg.d_model  # q, k, v, o
        + 2 * cfg.d_model * cfg.d_ff  # up, down
        + 2 * cfg.d_model  # attn_norm, mlp_norm
        + 2 * cfg.head_dim  # q_norm, k_norm
    )
    expected = 2 * cfg.vocab_size * cfg.d_model + cfg.n_layer * per_layer + cfg.d_model
    assert expected == BASELINE_PARAMS
    assert baseline.embed.weight.data_ptr() != baseline.lm_head.weight.data_ptr()  # untied
    assert all(not hasattr(m, "bias") or m.bias is None for m in baseline.modules() if isinstance(m, torch.nn.Linear))


def test_tied_config_differs_only_in_tying():
    base = ModelConfig.from_json(ROOT / "configs" / "baseline.json").to_dict()
    tied = ModelConfig.from_json(ROOT / "configs" / "tied.json").to_dict()
    assert {k for k in base if base[k] != tied[k]} == {"tie_embeddings"}


def test_tied_param_count_and_sharing():
    torch.manual_seed(0)
    model = Transformer(ModelConfig.from_json(ROOT / "configs" / "tied.json"))
    assert model.num_params() == TIED_PARAMS == BASELINE_PARAMS - 24000 * 640
    assert model.lm_head.weight is model.embed.weight
    assert model.embed.weight.std().item() == pytest.approx(0.02, rel=0.02)
    decay, no_decay = model.param_groups(0.1)
    assert sum(p.numel() for g in (decay, no_decay) for p in g["params"]) == TIED_PARAMS


def test_tied_state_dict_roundtrip_stays_tied():
    torch.manual_seed(0)
    a = Transformer(tiny_config(tie_embeddings=True))
    torch.manual_seed(1)
    b = Transformer(tiny_config(tie_embeddings=True))
    b.load_state_dict(a.state_dict())
    assert b.lm_head.weight is b.embed.weight
    torch.testing.assert_close(b.embed.weight, a.embed.weight)


def test_tied_gradient_accumulates_from_both_uses():
    torch.manual_seed(0)
    cfg = tiny_config(tie_embeddings=True)
    model = Transformer(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    _, loss = model(idx, idx)
    loss.backward()
    grad = model.embed.weight.grad.clone()
    unused = sorted(set(range(cfg.vocab_size)) - set(idx.flatten().tolist()))
    # Rows of tokens never seen as input still get gradient through the output projection.
    assert grad[unused].abs().sum() > 0


def test_init_stds(baseline):
    block = baseline.blocks[0]
    assert block.attn.q_proj.weight.std().item() == pytest.approx(0.02, rel=0.02)
    assert baseline.embed.weight.std().item() == pytest.approx(0.02, rel=0.02)
    assert baseline.lm_head.weight.std().item() == pytest.approx(0.02, rel=0.02)
    resid = 0.02 / math.sqrt(24)
    assert block.attn.o_proj.weight.std().item() == pytest.approx(resid, rel=0.02)
    assert block.mlp.down_proj.weight.std().item() == pytest.approx(resid, rel=0.02)
    assert torch.all(block.attn.q_norm.weight == 1)


def test_weight_decay_groups(baseline):
    decay, no_decay = baseline.param_groups(0.1)
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() == 1 for p in no_decay["params"])
    n_norms = baseline.cfg.n_layer * 4 + 1
    assert len(no_decay["params"]) == n_norms
    assert sum(p.numel() for g in (decay, no_decay) for p in g["params"]) == BASELINE_PARAMS


def test_initial_loss_near_uniform():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = Transformer(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss.item() == pytest.approx(math.log(cfg.vocab_size), rel=0.05)


def test_ignore_index_and_per_token_loss():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = Transformer(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = idx.clone()
    targets[:, -3:] = -100
    _, per_tok = model(idx, targets, reduction="none")
    assert per_tok.shape == (2, 8)
    assert torch.all(per_tok[:, -3:] == 0)
    _, mean = model(idx, targets)
    assert mean.item() == pytest.approx(per_tok[:, :-3].mean().item(), rel=1e-5)


@pytest.mark.parametrize("tie", [False, True])
def test_causal(tie):
    torch.manual_seed(0)
    cfg = tiny_config(tie_embeddings=tie)
    model = Transformer(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 16))
    idx2 = idx.clone()
    idx2[0, 10:] = (idx2[0, 10:] + 1) % cfg.vocab_size
    a, _ = model(idx)
    b, _ = model(idx2)
    torch.testing.assert_close(a[:, :10], b[:, :10])
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_rope_is_relative():
    # <R(m) q, R(n) k> depends only on m - n.
    D = 16
    cos, sin = rope_cos_sin(32, D, 1e6)
    q, k = torch.randn(1, 1, 1, D), torch.randn(1, 1, 1, D)

    def score(m, n):
        qm = apply_rope(q, cos[m : m + 1], sin[m : m + 1])
        kn = apply_rope(k, cos[n : n + 1], sin[n : n + 1])
        return (qm * kn).sum().item()

    assert score(5, 2) == pytest.approx(score(20, 17), rel=1e-4)
    assert score(0, 0) == pytest.approx((q * k).sum().item(), rel=1e-5)


def test_bf16_autocast_backward():
    torch.manual_seed(0)
    cfg = tiny_config(tie_embeddings=True)
    model = Transformer(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, loss = model(idx, idx)
    assert loss.dtype == torch.float32
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
