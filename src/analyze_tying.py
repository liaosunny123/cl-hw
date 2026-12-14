from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sentencepiece as spm
import torch
from scipy.stats import spearmanr

from bpb import BPBEval
from data import IGNORE_INDEX
from lm_eval import load_model
from plot_curves import AXIS, SERIES, legend, save, style

BUCKET_EDGES = [0, 1, 1e3, 1e4, 1e5, 1e6, 1e7, math.inf]
BUCKET_LABELS = ["0", "1–1e3", "1e3–1e4", "1e4–1e5", "1e5–1e6", "1e6–1e7", "≥1e7"]
DEFAULT_PROBES = ["北京", "上海", "苹果", "医生", "快乐", "经济", "跑", "红色", "的", "因为"]


def count_tokens(data_dir, chunk: int = 200_000_000, vocab_size: int = 24000) -> np.ndarray:
    manifest = json.loads((Path(data_dir) / "manifest.json").read_text())
    tokens = np.memmap(Path(data_dir) / manifest["token_file"], dtype=np.dtype(manifest["token_dtype"]), mode="r")
    counts = np.zeros(vocab_size, dtype=np.int64)
    for lo in range(0, len(tokens), chunk):
        counts += np.bincount(tokens[lo : lo + chunk], minlength=vocab_size)
    return counts


def bucket_of(counts: np.ndarray) -> np.ndarray:
    return np.searchsorted(BUCKET_EDGES, counts, side="right") - 1


@torch.no_grad()
def per_token_nll(model, inputs, targets, batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    ids, nlls = [], []
    for i in range(0, len(inputs), batch_size):
        x, y = inputs[i : i + batch_size].to(device), targets[i : i + batch_size].to(device)
        _, nll = model(x, y, reduction="none")
        mask = y != IGNORE_INDEX
        ids.append(y[mask].cpu().numpy())
        nlls.append(nll[mask].float().cpu().numpy())
    return np.concatenate(ids), np.concatenate(nlls)


def frequency_loss(models: dict, ev: BPBEval, counts: np.ndarray) -> dict:
    buckets = bucket_of(counts)
    report = {"bucket_labels": BUCKET_LABELS, "vocab_types": np.bincount(buckets, minlength=len(BUCKET_LABELS)).tolist(),
              "sources": {}}
    for source, (inputs, targets, n_bytes) in ev.sets.items():
        per_model, n_targets = {}, None
        for name, model in models.items():
            ids, nll = per_token_nll(model, inputs, targets)
            b = buckets[ids]
            n_targets = np.bincount(b, minlength=len(BUCKET_LABELS))
            total = np.bincount(b, weights=nll, minlength=len(BUCKET_LABELS))
            per_model[name] = {
                "mean_nll": [float(t / n) if n else None for t, n in zip(total, n_targets)],
                "nll_share": (total / total.sum()).tolist(),
                "bpb": float(nll.sum() / (math.log(2) * n_bytes)),
            }
        report["sources"][source] = {"n_targets": n_targets.tolist(), "models": per_model}
    return report


def unit_rows(m: torch.Tensor) -> torch.Tensor:
    return m / m.norm(dim=1, keepdim=True).clamp_min(1e-12)


def knn(m: torch.Tensor, ids: torch.Tensor, k: int) -> torch.Tensor:
    u = unit_rows(m)
    sims = u[ids] @ u.T
    sims[torch.arange(len(ids)), ids] = -2.0
    return sims.topk(k, dim=1).indices


def knn_overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    k = a.shape[1]
    return float(np.mean([len(set(x.tolist()) & set(y.tolist())) / k for x, y in zip(a, b)]))


def matrices(name: str, model) -> dict[str, torch.Tensor]:
    e, w = model.embed.weight.detach().float().cpu(), model.lm_head.weight.detach().float().cpu()
    if model.cfg.tie_embeddings:
        return {f"{name}/tied": e}
    return {f"{name}/input": e, f"{name}/output": w}


def embedding_geometry(models: dict, counts: np.ndarray, sp, probes=DEFAULT_PROBES, k: int = 10,
                       n_sample: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    buckets = bucket_of(counts)
    seen = counts > 0
    mats = {}
    for name, model in models.items():
        mats.update(matrices(name, model))

    report = {"bucket_labels": BUCKET_LABELS, "matrices": {}}
    pairs = rng.integers(0, len(counts), size=(20000, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    probe_ids = {w: sp.piece_to_id(w) for w in probes}
    probe_ids = {w: i for w, i in probe_ids.items() if i != sp.unk_id() and sp.id_to_piece(i) == w}
    for key, m in mats.items():
        norms = m.norm(dim=1).numpy()
        u = unit_rows(m)
        neighbors = {}
        for w, i in probe_ids.items():
            top = knn(m, torch.tensor([i]), 8)[0].tolist()
            neighbors[w] = [sp.id_to_piece(j) for j in top]
        report["matrices"][key] = {
            "mean_norm_by_bucket": [float(norms[buckets == b].mean()) if (buckets == b).any() else None
                                    for b in range(len(BUCKET_LABELS))],
            "spearman_norm_vs_logcount": float(spearmanr(norms[seen], np.log(counts[seen]))[0]),
            "mean_random_pair_cosine": float((u[pairs[:, 0]] * u[pairs[:, 1]]).sum(1).mean()),
            "neighbors": neighbors,
        }

    # Neighbour sets are invariant to rotations of the embedding space, so they can be compared
    # across matrices and across separately trained models.
    frequent = np.flatnonzero(counts >= 1e4)
    sample = torch.tensor(rng.choice(frequent, size=min(n_sample, len(frequent)), replace=False))
    nn = {key: knn(m, sample, k) for key, m in mats.items()}
    keys = list(mats)
    report["knn_overlap"] = {"k": k, "n_tokens": len(sample), "pairs": {
        f"{a} vs {b}": knn_overlap(nn[a], nn[b]) for i, a in enumerate(keys) for b in keys[i + 1 :]}}

    for name, model in models.items():
        if not model.cfg.tie_embeddings:
            e, w = mats[f"{name}/input"], mats[f"{name}/output"]
            cos = (unit_rows(e) * unit_rows(w)).sum(1).numpy()
            shuffled = (unit_rows(e)[pairs[:, 0]] * unit_rows(w)[pairs[:, 1]]).sum(1)
            report.setdefault("input_vs_output_row_cosine", {})[name] = {
                "mean_by_bucket": [float(cos[buckets == b].mean()) if (buckets == b).any() else None
                                   for b in range(len(BUCKET_LABELS))],
                "random_rows_mean": float(shuffled.mean()),
            }
    return report


def plot_frequency_loss(report: dict, out_dir: Path) -> None:
    labels = report["bucket_labels"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (source, data) in zip(axes, report["sources"].items()):
        keep = [i for i, n in enumerate(data["n_targets"]) if n > 0]
        for color, (name, m) in zip(SERIES, data["models"].items()):
            ax.plot(range(len(keep)), [m["mean_nll"][i] for i in keep], color=color, linewidth=1.6,
                    marker="o", markersize=6, label=name)
        ax.set_xticks(range(len(keep)), [labels[i] for i in keep])
        style(ax, "Training-set frequency of target token", "Mean test NLL (nats)", source)
        legend(ax, len(data["models"]))
    save(fig, out_dir / "freq_loss.png")

    names = list(next(iter(report["sources"].values()))["models"])
    if len(names) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, (source, data) in zip(axes, report["sources"].items()):
            keep = [i for i, n in enumerate(data["n_targets"]) if n > 0]
            ref = data["models"][names[0]]["mean_nll"]
            ax.axhline(0, color=AXIS, linewidth=1)
            for color, name in zip(SERIES[1:], names[1:]):
                m = data["models"][name]["mean_nll"]
                ax.plot(range(len(keep)), [m[i] - ref[i] for i in keep], color=color, linewidth=1.6,
                        marker="o", markersize=6, label=f"{name} − {names[0]}")
            ax.set_xticks(range(len(keep)), [labels[i] for i in keep])
            ylabel = f"NLL: {names[1]} − {names[0]}" if len(names) == 2 else f"NLL − {names[0]}"
            style(ax, "Training-set frequency of target token", ylabel, source)
            legend(ax, len(names) - 1)
        save(fig, out_dir / "freq_loss_delta.png")


def plot_norms(report: dict, out_dir: Path) -> None:
    labels = report["bucket_labels"]
    items = list(report["matrices"].items())
    # At most one categorical slot per matrix; further matrices go into their own figure.
    for page in range(0, len(items), len(SERIES)):
        chunk = items[page : page + len(SERIES)]
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for color, (key, m) in zip(SERIES, chunk):
            keep = [i for i, v in enumerate(m["mean_norm_by_bucket"]) if v is not None]
            ax.plot(range(len(keep)), [m["mean_norm_by_bucket"][i] for i in keep], color=color, linewidth=1.6,
                    marker="o", markersize=6, label=key)
            ax.set_xticks(range(len(keep)), [labels[i] for i in keep])
        style(ax, "Training-set frequency of token", "Mean embedding row norm")
        legend(ax, len(chunk))
        suffix = "" if page == 0 else f"_{page // len(SERIES) + 1}"
        save(fig, out_dir / f"embedding_norms{suffix}.png")


def parse_models(items: list[str], device) -> dict:
    return {label: load_model(path, device) for label, path in (it.split("=", 1) for it in items)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("counts", help="token frequencies over the training stream")
    c.add_argument("--data-dir", required=True)
    c.add_argument("--out", required=True)
    for name in ("freq-loss", "embeddings"):
        s = sub.add_parser(name)
        s.add_argument("--model", action="append", required=True, help="label=checkpoint (first is reference)")
        s.add_argument("--counts", required=True)
        s.add_argument("--data-root", required=True, help="zh-baseline-5b-data directory")
        s.add_argument("--out-dir", required=True)
        s.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    sub.choices["freq-loss"].add_argument("--split", default="test")
    args = p.parse_args(argv)

    if args.cmd == "counts":
        counts = count_tokens(args.data_dir)
        np.save(args.out, counts)
        print(f"{counts.sum():,} tokens, {(counts == 0).sum()} unseen types")
        return

    torch.backends.cuda.matmul.allow_tf32 = False
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = np.load(args.counts)
    root = Path(args.data_root)
    tokenizer = root / "tokenizer" / "tokenizer.model"
    models = parse_models(args.model, torch.device(args.device))
    if args.cmd == "freq-loss":
        ev = BPBEval(root / "eval" / "bpb", tokenizer, split=args.split)
        report = frequency_loss(models, ev, counts)
        report["split"] = args.split
        (out_dir / "freq_loss.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        plot_frequency_loss(report, out_dir)
    else:
        sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
        report = embedding_geometry(models, counts, sp)
        (out_dir / "embeddings.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        plot_norms(report, out_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
