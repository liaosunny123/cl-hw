from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3, fixed order
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SOURCES = ("fineweb2", "wikipedia")
SOURCE_TITLES = {"fineweb2": "FineWeb2", "wikipedia": "Wikipedia"}


def load_metrics(run_dir) -> tuple[list[dict], list[dict]]:
    train, evals = {}, {}
    for line in (Path(run_dir) / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        # After a resume, replayed steps are logged again; the later record wins.
        if r["type"] == "train":
            train[r["step"]] = r
        elif r["type"] == "eval":
            evals[r["step"]] = r
    return [train[s] for s in sorted(train)], [evals[s] for s in sorted(evals)]


def smooth(y, window: int) -> np.ndarray:
    # Centered mean (no lag). The half-width grows with the index so the steep, convex early part is
    # barely averaged (a wide window there biases upward and leaves a visible kink).
    y = np.asarray(y, dtype=float)
    if window <= 1:
        return y
    c = np.concatenate([[0.0], np.cumsum(y)])
    i = np.arange(len(y))
    h = np.minimum.reduce([np.full(len(y), window // 2), i // 10, len(y) - 1 - i])
    return (c[i + h + 1] - c[i - h]) / (2 * h + 1)


def style(ax, xlabel: str, ylabel: str, title: str | None = None) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")


def legend(ax, n: int) -> None:
    if n >= 2:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_runs(runs: dict[str, Path], out_dir: Path, window: int = 50) -> dict:
    if len(runs) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} runs per figure")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {name: load_metrics(d) for name, d in runs.items()}
    colors = dict(zip(runs, SERIES))

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    upper = []
    for name, (train, _) in data.items():
        x = np.array([r["tokens"] for r in train]) / 1e9
        y = smooth([r["loss"] for r in train], window)
        ax.plot(x, y, color=colors[name], linewidth=1.6, label=name)
        upper.append(y[min(len(y) - 1, len(y) // 50)])
    ax.set_ylim(top=max(upper))
    style(ax, "Training tokens (B)", f"Train loss (nats, {window}-point centered mean)")
    legend(ax, len(data))
    save(fig, out_dir / "train_loss.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, source in zip(axes, SOURCES):
        for name, (_, evals) in data.items():
            pts = [(r["tokens"] / 1e9, r[f"dev_bpb/{source}"]) for r in evals if r["step"] > 0]
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=colors[name], linewidth=1.6, label=name)
        style(ax, "Training tokens (B)", "Dev BPB", SOURCE_TITLES[source])
        legend(ax, len(data))
    save(fig, out_dir / "dev_bpb.png")

    names = list(data)
    if len(names) >= 2:
        ref_evals = {r["step"]: r for r in data[names[0]][1]}
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, source in zip(axes, SOURCES):
            ax.axhline(0, color=AXIS, linewidth=1)
            for name in names[1:]:
                pts = [(r["tokens"] / 1e9, r[f"dev_bpb/{source}"] - ref_evals[r["step"]][f"dev_bpb/{source}"])
                       for r in data[name][1] if r["step"] > 0 and r["step"] in ref_evals]
                if pts:
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, color=colors[name], linewidth=1.6, label=f"{name} − {names[0]}")
            ylabel = f"Dev BPB: {names[1]} − {names[0]}" if len(names) == 2 else f"Dev BPB − {names[0]}"
            style(ax, "Training tokens (B)", ylabel, SOURCE_TITLES[source])
            legend(ax, len(names) - 1)
        save(fig, out_dir / "dev_bpb_delta.png")

    first_train = next(iter(data.values()))[0]
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.plot([r["tokens"] / 1e9 for r in first_train], [r["lr"] for r in first_train], color=SERIES[0], linewidth=1.6)
    style(ax, "Training tokens (B)", "Learning rate")
    save(fig, out_dir / "lr_schedule.png")

    summary = {}
    for name, (train, evals) in data.items():
        last_eval = evals[-1] if evals else {}
        steady = [r["tok_per_s"] for r in train[len(train) // 10 :]] or [r["tok_per_s"] for r in train]
        summary[name] = {
            "steps": train[-1]["step"],
            "tokens": train[-1]["tokens"],
            "gpu_hours": train[-1]["gpu_hours"],
            "median_tok_per_s": float(np.median(steady)),
            "peak_mem_gb": max((r.get("peak_mem_gb") or 0) for r in train) or None,
            "final_train_loss_mean_last50": float(np.mean([r["loss"] for r in train[-50:]])),
            **{k: v for k, v in last_eval.items() if k.startswith("dev_bpb/")},
        }
    (out_dir / "curves_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True, help="label=run_dir (first one is the reference)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--smooth", type=int, default=50)
    args = p.parse_args(argv)
    runs = dict(item.split("=", 1) for item in args.run)
    print(json.dumps(plot_runs({k: Path(v) for k, v in runs.items()}, Path(args.out_dir), args.smooth), indent=2))


if __name__ == "__main__":
    main()
