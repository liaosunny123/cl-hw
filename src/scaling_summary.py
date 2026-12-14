from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_curves import AXIS, SERIES, SOURCE_TITLES, SOURCES, legend, save, style


def load(eval_dir: Path) -> dict:
    r = json.loads((Path(eval_dir) / "results.json").read_text())
    cfg = r["model_config"]
    emb = cfg["vocab_size"] * cfg["d_model"] * (1 if cfg["tie_embeddings"] else 2)
    return {
        "params": r["num_params"],
        "embedding_share": emb / r["num_params"],
        "d_model": cfg["d_model"],
        **{f"bpb/{s}": r.get("test_bpb", {}).get(s) for s in SOURCES},
        "zhoblimp": r.get("summary", {}).get("zhoblimp_accuracy"),
    }


def summarize(pairs: dict[str, tuple[Path, Path]]) -> list[dict]:
    rows = []
    for label, (untied_dir, tied_dir) in pairs.items():
        u, t = load(untied_dir), load(tied_dir)
        row = {"scale": label, "untied": u, "tied": t, "param_saving": 1 - t["params"] / u["params"]}
        for key in [f"bpb/{s}" for s in SOURCES] + ["zhoblimp"]:
            row[f"delta/{key}"] = None if u[key] is None or t[key] is None else t[key] - u[key]
        rows.append(row)
    return sorted(rows, key=lambda r: r["untied"]["params"])


def markdown(rows: list[dict]) -> str:
    def f(v, spec):
        return "—" if v is None else spec.format(v)

    header = ["规模", "参数（不共享 → 共享）", "省下", "embedding 占比（不共享）",
              "FineWeb2 BPB 不共享 / 共享 / 差", "Wikipedia BPB 不共享 / 共享 / 差", "ZhoBLiMP 差"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        u, t = r["untied"], r["tied"]
        bpb = [f"{f(u[k], '{:.4f}')} / {f(t[k], '{:.4f}')} / {f(r['delta/' + k], '{:+.4f}')}"
               for k in (f"bpb/{s}" for s in SOURCES)]
        lines.append("| " + " | ".join([
            r["scale"], f"{u['params']:,} → {t['params']:,}", f"{r['param_saving']:.1%}",
            f"{u['embedding_share']:.1%}", *bpb, f(r["delta/zhoblimp"], "{:+.4f}")]) + " |")
    return "# Scaling：共享 embedding 的效果随规模的变化\n\n差 = 共享 − 不共享；BPB 越低越好。\n\n" + "\n".join(lines) + "\n"


def plot(rows: list[dict], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, x_key, xlabel in [(axes[0], "params", "Untied model parameters (M)"),
                              (axes[1], "embedding_share", "Embedding share of untied model")]:
        ax.axhline(0, color=AXIS, linewidth=1)
        for color, source in zip(SERIES, SOURCES):
            pts = [((r["untied"][x_key] / 1e6) if x_key == "params" else r["untied"][x_key], r[f"delta/bpb/{source}"])
                   for r in rows if r[f"delta/bpb/{source}"] is not None]
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=color, linewidth=1.6, marker="o", markersize=7, label=SOURCE_TITLES[source])
        for r in rows:
            xv = r["untied"][x_key] / 1e6 if x_key == "params" else r["untied"][x_key]
            ax.annotate(r["scale"], (xv, 0), textcoords="offset points", xytext=(0, 6), ha="center",
                        fontsize=8, color="#666666")
        style(ax, xlabel, "Test BPB: tied − untied")
        legend(ax, len(SOURCES))
    save(fig, out_dir / "scaling_tying.png")


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pair", action="append", required=True, help="label=untied_eval_dir,tied_eval_dir")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    pairs = {}
    for item in args.pair:
        label, dirs = item.split("=", 1)
        u, t = dirs.split(",", 1)
        pairs[label] = (Path(u), Path(t))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = summarize(pairs)
    (out_dir / "scaling.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    (out_dir / "scaling.md").write_text(markdown(rows))
    plot(rows, out_dir)
    print(markdown(rows))


if __name__ == "__main__":
    main()
