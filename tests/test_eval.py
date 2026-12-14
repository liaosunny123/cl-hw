import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from evaluate import fill_slot, main as evaluate_main
from lm_eval import LM, common_prefix_len, reading_em, reading_f1, slln_lp
from model import ModelConfig, Transformer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "zh-baseline-5b-data"


@pytest.fixture(scope="module")
def lm():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, n_layer=2, d_model=32, n_head=4, head_dim=8, d_ff=64, max_seq_len=32)
    return LM(Transformer(cfg).eval(), candidate_batch=3)


def naive_logprob(model, seq, start):
    logits, _ = model(torch.tensor([seq[:-1]]))
    lp = F.log_softmax(logits[0].float(), -1)
    return sum(lp[j - 1, seq[j]].item() for j in range(start, len(seq)))


def naive_greedy(model, prompt, n):
    seq = list(prompt)
    for _ in range(n):
        logits, _ = model(torch.tensor([seq]))
        seq.append(int(logits[0, -1].argmax()))
    return seq[len(prompt):]


def test_cached_forward_matches_full(lm):
    model = lm.model
    idx = torch.randint(0, 64, (2, 12))
    full, _ = model(idx)
    pos = torch.arange(12)[None].expand(2, -1)
    a, past = model.forward_cached(idx[:, :7], pos[:, :7])
    mask = torch.cat((torch.ones(5, 7, dtype=torch.bool), torch.ones(5, 5, dtype=torch.bool).tril()), 1)
    b, _ = model.forward_cached(idx[:, 7:], pos[:, 7:], mask[None, None], past)
    torch.testing.assert_close(torch.cat((a, b), 1), full, rtol=1e-4, atol=1e-5)


def test_score_candidates_matches_naive(lm):
    prefix = [2, 5, 9, 11, 7]
    seqs = [prefix + [3], prefix + [8, 12, 4], prefix + [8, 1], prefix + [20, 21, 22, 23], prefix + [6, 6]]
    got = lm.score_candidates(seqs)
    want = [naive_logprob(lm.model, s, len(prefix)) for s in seqs]
    assert got == pytest.approx(want, rel=1e-4, abs=1e-4)


def test_score_candidates_truncates_prefix_from_left(lm):
    long_prefix = [2] + [(i * 7) % 60 + 4 for i in range(40)]
    seqs = [long_prefix + [5, 6], long_prefix + [9]]
    got = lm.score_candidates(seqs)
    kept = long_prefix[-(32 + 1 - 2):]
    want = [naive_logprob(lm.model, kept + s[len(long_prefix):], len(kept)) for s in seqs]
    assert got == pytest.approx(want, rel=1e-4, abs=1e-4)


def test_sequence_logprobs_matches_naive(lm):
    seqs = [[2, 4, 5], [2, 9, 9, 9, 9, 1], [2, 30]]
    got = lm.sequence_logprobs(seqs, batch_size=2)
    for s, (lp, n) in zip(seqs, got):
        assert n == len(s) - 1
        assert lp == pytest.approx(naive_logprob(lm.model, s, 1), rel=1e-4, abs=1e-4)


def test_batched_greedy_with_left_padding_matches_naive(lm):
    prompts = [[2, 4, 5, 6, 7, 8], [2, 10], [2, 11, 12, 13]]
    got = lm.generate(prompts, max_new_tokens=6, stop_id=-1)
    for p, g in zip(prompts, got):
        assert g == naive_greedy(lm.model, p, 6)


def test_sampling_is_reproducible_and_stops(lm):
    prompts = [[2, 4, 5]]
    a = lm.generate(prompts, 10, 0.8, 0.9, 1.1, torch.Generator().manual_seed(3))
    b = lm.generate(prompts, 10, 0.8, 0.9, 1.1, torch.Generator().manual_seed(3))
    assert a == b and len(a[0]) <= 10
    stop = lm.generate(prompts, 5, stop_id=lm.generate(prompts, 1)[0][0])
    assert stop == [[]]


def test_helpers():
    assert common_prefix_len([[1, 2, 3], [1, 2, 4], [1, 2]]) == 2
    assert fill_slot("A#idiom1#B#idiom2#C", "#idiom2#", "画蛇添足") == "A成语B画蛇添足C"
    assert slln_lp(-6.0, 9, 0.5) == pytest.approx(-2.0)
    assert reading_em("光荣和ω-force。", ["光荣和ω-force"]) == 1.0
    assert reading_f1("欧洲", ["歐洲", "欧洲"]) == 1.0
    assert reading_f1("中国的欧洲", ["欧洲"]) == pytest.approx(2 * 0.4 * 1 / 1.4)
    assert reading_f1("", ["欧洲"]) == 0.0


@pytest.mark.skipif(not DATA.exists(), reason="course dataset not present")
def test_evaluate_smoke(tmp_path):
    torch.manual_seed(0)
    cfg = ModelConfig(n_layer=1, d_model=64, n_head=2, head_dim=32, d_ff=64)
    ckpt = tmp_path / "model.pt"
    torch.save({"model": Transformer(cfg).state_dict(), "model_config": cfg.to_dict()}, ckpt)
    evaluate_main(["--ckpt", str(ckpt), "--data-root", str(DATA), "--out-dir", str(tmp_path / "out"),
                   "--limit", "3", "--device", "cpu"])
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    assert set(res["test_bpb"]) == {"fineweb2", "wikipedia"}
    assert len(res["tasks"]) == 22
    assert res["tasks"]["clue/clue_diagnostics"]["accuracy"] is None
    assert len(res["summary"]["fewclue_avg_tasks"]) == 9
    assert "clue/clue_diagnostics" not in res["summary"]["clue_avg_tasks"]
    assert all(math.isfinite(v) for v in res["test_bpb"].values())
