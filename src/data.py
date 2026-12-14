from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

IGNORE_INDEX = -100


class PretrainData:
    def __init__(self, data_dir: str | Path, bos_id: int = 1) -> None:
        data_dir = Path(data_dir)
        manifest = json.loads((data_dir / "manifest.json").read_text())
        self.seq_len = int(manifest["context_length"])
        self.bos_id = bos_id
        self.tokens = np.memmap(
            data_dir / manifest["token_file"], dtype=np.dtype(manifest["token_dtype"]), mode="r"
        )
        self.order = np.load(data_dir / manifest["order_file"])

        n_tokens = int(manifest["training_tokens"])
        n_seqs = int(manifest["sequence_count"])
        if len(self.tokens) != n_tokens:
            raise ValueError(f"token file has {len(self.tokens)} tokens, manifest says {n_tokens}")
        if len(self.order) != n_seqs or n_seqs != math.ceil(n_tokens / self.seq_len):
            raise ValueError(f"order has {len(self.order)} entries, manifest says {n_seqs}")

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def num_sequences(self) -> int:
        return len(self.order)

    def num_steps(self, global_batch: int) -> int:
        return math.ceil(self.num_sequences / global_batch)

    def step_ids(self, step: int, global_batch: int) -> np.ndarray:
        if not 0 <= step < self.num_steps(global_batch):
            raise IndexError(f"step {step} out of range [0, {self.num_steps(global_batch)})")
        return self.order[step * global_batch : (step + 1) * global_batch]

    def num_targets(self, step: int, global_batch: int) -> int:
        ids = self.step_ids(step, global_batch).astype(np.int64)
        return int(np.minimum(self.seq_len, len(self.tokens) - ids * self.seq_len).sum())

    def sequences(self, seq_ids) -> tuple[np.ndarray, np.ndarray]:
        # target[j] = tokens[s*L + j], input[j] = tokens[s*L + j - 1];
        # input at global position 0 is BOS, targets past EOF are ignored, inputs past EOF clamp to the last token.
        L, n_tok = self.seq_len, len(self.tokens)
        inputs = np.empty((len(seq_ids), L), dtype=np.int64)
        targets = np.full((len(seq_ids), L), IGNORE_INDEX, dtype=np.int64)
        for row, s in enumerate(seq_ids):
            start = int(s) * L
            end = min(start + L, n_tok)
            window = np.asarray(self.tokens[max(start - 1, 0) : end], dtype=np.int64)
            if start == 0:
                window = np.concatenate(([self.bos_id], window))
            n_valid = end - start
            targets[row, :n_valid] = window[1:]
            inputs[row, :n_valid] = window[:-1]
            inputs[row, n_valid:] = window[-1]
        return inputs, targets

    def batch(
        self, step: int, global_batch: int, rank: int = 0, world_size: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Step k consumes order[k*B:(k+1)*B]; each rank gets a contiguous slice, so the global
        # batch composition is independent of the number of GPUs.
        ids = np.array_split(self.step_ids(step, global_batch), world_size)[rank]
        inputs, targets = self.sequences(ids)
        return torch.from_numpy(inputs), torch.from_numpy(targets)
