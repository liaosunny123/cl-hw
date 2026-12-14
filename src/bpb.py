from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path

import sentencepiece as spm
import torch

from data import IGNORE_INDEX

SOURCES = ("fineweb2", "wikipedia")


class BPBEval:
    def __init__(
        self,
        bpb_dir: str | Path,
        tokenizer: str | Path,
        split: str,
        seq_len: int = 1024,
        doc_start_id: int = 2,
        pad_id: int = 3,
    ) -> None:
        # Training documents are separated by EOS (only global position 0 sees BOS), so EOS is
        # the in-distribution token preceding a document's first token.
        sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
        self.split = split
        self.sets: dict[str, tuple[torch.Tensor, torch.Tensor, int]] = {}
        for source in SOURCES:
            docs = json.loads((Path(bpb_dir) / f"{source}_{split}.json").read_text())
            inputs, targets, n_bytes = [], [], 0
            for doc in docs:
                ids = [doc_start_id] + sp.encode(doc["text"])
                n_bytes += doc["utf8_bytes"]
                # Non-overlapping windows; each window restarts its context.
                for start in range(0, len(ids) - 1, seq_len):
                    y = ids[start + 1 : start + 1 + seq_len]
                    x = ids[start : start + len(y)]
                    pad = seq_len - len(y)
                    inputs.append(x + [pad_id] * pad)
                    targets.append(y + [IGNORE_INDEX] * pad)
            self.sets[source] = (torch.tensor(inputs), torch.tensor(targets), n_bytes)

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module, batch_size: int = 16, autocast=nullcontext) -> dict[str, float]:
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        results = {}
        for source, (inputs, targets, n_bytes) in self.sets.items():
            nll = 0.0
            for i in range(0, len(inputs), batch_size):
                x = inputs[i : i + batch_size].to(device)
                y = targets[i : i + batch_size].to(device)
                with autocast():
                    _, loss = model(x, y, reduction="sum")
                nll += loss.item()
            results[source] = nll / (math.log(2) * n_bytes)
        model.train(was_training)
        return results
