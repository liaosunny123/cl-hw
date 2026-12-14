from __future__ import annotations

import math
import re

import sentencepiece as spm
import torch
import torch.nn.functional as F

from model import ModelConfig, Transformer

DOC_START_ID = 2  # EOS: what precedes every document in the training stream
EOS_ID = 2
PAD_ID = 3


def load_model(path, device) -> Transformer:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = Transformer(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).float().eval()


def common_prefix_len(seqs: list[list[int]]) -> int:
    n = min(len(s) for s in seqs)
    for i in range(n):
        if any(s[i] != seqs[0][i] for s in seqs[1:]):
            return i
    return n


class LM:
    def __init__(self, model: Transformer, tokenizer=None, candidate_batch: int = 128) -> None:
        self.model = model
        self.sp = spm.SentencePieceProcessor(model_file=str(tokenizer)) if tokenizer else None
        self.max_len = model.cfg.max_seq_len
        self.device = next(model.parameters()).device
        self.candidate_batch = candidate_batch

    def encode(self, text: str) -> list[int]:
        return [DOC_START_ID] + self.sp.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode(ids)

    @torch.no_grad()
    def score_candidates(self, seqs: list[list[int]]) -> list[float]:
        # Sum of log-probs of each sequence's tokens after the exact shared token prefix (no EOS appended).
        # The shared prefix is run once; candidates reuse its KV cache.
        p = min(common_prefix_len(seqs), min(len(s) for s in seqs) - 1)
        if p < 1:
            raise ValueError("sequences must share at least the start token")
        suffixes = [s[p:] for s in seqs]
        longest = max(len(s) for s in suffixes)
        prefix = seqs[0][:p][-(self.max_len + 1 - longest):]  # keep the last prefix tokens that fit
        P = len(prefix)
        if P < 1:
            raise ValueError(f"candidate suffix of {longest} tokens does not fit in {self.max_len}")

        dev = self.device
        logits, past = self.model.forward_cached(
            torch.tensor([prefix], device=dev), torch.arange(P, device=dev)[None]
        )
        first = F.log_softmax(logits[0, -1].float(), dim=-1)
        scores = [first[s[0]].item() for s in suffixes]
        if longest == 1:
            return scores

        T = longest - 1
        mask = torch.cat(
            (torch.ones(T, P, dtype=torch.bool), torch.ones(T, T, dtype=torch.bool).tril()), dim=1
        ).to(dev)[None, None]
        positions = (P + torch.arange(T, device=dev))[None]
        for lo in range(0, len(suffixes), self.candidate_batch):
            chunk = suffixes[lo : lo + self.candidate_batch]
            n = len(chunk)
            inp = torch.full((n, T), PAD_ID, dtype=torch.long)
            tgt = torch.full((n, T), -100, dtype=torch.long)
            for i, s in enumerate(chunk):
                inp[i, : len(s) - 1] = torch.tensor(s[:-1])
                tgt[i, : len(s) - 1] = torch.tensor(s[1:])
            chunk_past = [(k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in past]
            out, _ = self.model.forward_cached(inp.to(dev), positions.expand(n, -1), mask, chunk_past)
            nll = F.cross_entropy(out.float().transpose(1, 2), tgt.to(dev), ignore_index=-100, reduction="none")
            for i, v in enumerate((-nll.sum(1)).tolist()):
                scores[lo + i] += v
        return scores

    @torch.no_grad()
    def sequence_logprobs(self, seqs: list[list[int]], batch_size: int = 64) -> list[tuple[float, int]]:
        # (sum log-prob, scored tokens) of every token after the first, for whole sequences.
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        out: list[tuple[float, int]] = [(0.0, 0)] * len(seqs)
        for lo in range(0, len(order), batch_size):
            idx = order[lo : lo + batch_size]
            T = max(len(seqs[i]) for i in idx) - 1
            if T + 1 > self.max_len + 1:
                raise ValueError("sequence longer than context")
            inp = torch.full((len(idx), T), PAD_ID, dtype=torch.long)
            tgt = torch.full((len(idx), T), -100, dtype=torch.long)
            for r, i in enumerate(idx):
                s = seqs[i]
                inp[r, : len(s) - 1] = torch.tensor(s[:-1])
                tgt[r, : len(s) - 1] = torch.tensor(s[1:])
            _, nll = self.model(inp.to(self.device), tgt.to(self.device), reduction="none")
            for r, i in enumerate(idx):
                out[i] = (-nll[r].sum().item(), len(seqs[i]) - 1)
        return out

    @torch.no_grad()
    def generate(
        self,
        prompts: list[list[int]],
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        generator: torch.Generator | None = None,
        stop_id: int = EOS_ID,
    ) -> list[list[int]]:
        # Batched decoding with left padding; temperature 0 = greedy. Stop token is not returned.
        dev = self.device
        B, P = len(prompts), max(len(p) for p in prompts)
        if P + max_new_tokens - 1 > self.max_len:
            raise ValueError(f"prompt of {P} tokens + {max_new_tokens} new tokens exceeds {self.max_len}")
        ids = torch.full((B, P), PAD_ID, dtype=torch.long, device=dev)
        valid = torch.zeros((B, P), dtype=torch.bool, device=dev)
        for i, p in enumerate(prompts):
            ids[i, P - len(p) :] = torch.tensor(p, device=dev)
            valid[i, P - len(p) :] = True
        positions = (valid.long().cumsum(1) - 1).clamp(min=0)
        causal = torch.ones(P, P, dtype=torch.bool, device=dev).tril()
        # Padding queries attend to themselves only, so no attention row is fully masked.
        mask = (causal[None] & valid[:, None, :]) | torch.eye(P, dtype=torch.bool, device=dev)[None]
        logits, past = self.model.forward_cached(ids, positions, mask[:, None])
        next_logits, pos, key_valid = logits[:, -1], positions[:, -1], valid

        seen = torch.zeros((B, self.model.cfg.vocab_size), dtype=torch.bool, device=dev)
        for i, p in enumerate(prompts):
            seen[i, torch.tensor(p, device=dev)] = True
        out: list[list[int]] = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        for step in range(max_new_tokens):
            tok = self._choose(next_logits.float(), seen, temperature, top_p, repetition_penalty, generator)
            for i, t in enumerate(tok.tolist()):
                if not done[i] and t != stop_id:
                    out[i].append(t)
            done |= tok == stop_id
            if done.all() or step == max_new_tokens - 1:
                break
            seen[torch.arange(B, device=dev), tok] = True
            pos = pos + 1
            key_valid = torch.cat((key_valid, torch.ones((B, 1), dtype=torch.bool, device=dev)), dim=1)
            logits, past = self.model.forward_cached(tok[:, None], pos[:, None], key_valid[:, None, None, :], past)
            next_logits = logits[:, -1]
        return out

    @staticmethod
    def _choose(logits, seen, temperature, top_p, repetition_penalty, generator):
        if repetition_penalty != 1.0:
            penalized = torch.where(logits > 0, logits / repetition_penalty, logits * repetition_penalty)
            logits = torch.where(seen, penalized, logits)
        if temperature == 0:
            return logits.argmax(-1)
        probs = F.softmax(logits / temperature, dim=-1)
        if top_p < 1.0:
            sorted_p, sorted_i = probs.sort(dim=-1, descending=True)
            drop = sorted_p.cumsum(-1) - sorted_p > top_p
            sorted_p = sorted_p.masked_fill(drop, 0.0)
            probs = torch.zeros_like(probs).scatter_(-1, sorted_i, sorted_p)
        return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


# CMRC2018 official EM/F1; nltk.word_tokenize for non-Chinese runs is replaced by a regex split.
_SP_CHARS = set("-:_*^/\\~`+=，。：？！“”；’《》……·、「」（）－～『』")


def _mixed_segmentation(text: str) -> list[str]:
    segs, buf = [], ""
    for ch in str(text).lower().strip():
        if ch in _SP_CHARS:
            continue
        if re.match(r"[一-龥]", ch):
            if buf:
                segs.extend(re.findall(r"\w+|[^\w\s]", buf))
                buf = ""
            segs.append(ch)
        else:
            buf += ch
    if buf:
        segs.extend(re.findall(r"\w+|[^\w\s]", buf))
    return segs


def _remove_punctuation(text: str) -> str:
    return "".join(ch for ch in str(text).lower().strip() if ch not in _SP_CHARS)


def _longest_common_substring(a: list[str], b: list[str]) -> int:
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b):
            if x == y:
                cur[j + 1] = prev[j] + 1
                best = max(best, cur[j + 1])
        prev = cur
    return best


def reading_f1(prediction: str, answers: list[str]) -> float:
    pred = _mixed_segmentation(prediction)
    best = 0.0
    for ans in answers:
        gold = _mixed_segmentation(ans)
        lcs = _longest_common_substring(gold, pred)
        if lcs:
            precision, recall = lcs / len(pred), lcs / len(gold)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def reading_em(prediction: str, answers: list[str]) -> float:
    pred = _remove_punctuation(prediction)
    return float(any(_remove_punctuation(a) == pred for a in answers))


def slln_lp(logprob: float, n_tokens: int, alpha: float = 0.5) -> float:
    return logprob / math.pow(n_tokens, alpha)

