from __future__ import annotations

import argparse
import json
from pathlib import Path

MAIN_ROWS = [
    ("实际模型参数量", "params", "{:,.0f}"),
    ("训练 token 数", "tokens", "{:,.0f}"),
    ("训练卡时", "gpu_hours", "{:.2f}"),
    ("训练吞吐 tokens/s", "tok_per_s", "{:,.0f}"),
    ("峰值显存 (GB)", "peak_mem_gb", "{:.1f}"),
    ("FineWeb2 test BPB ↓", "bpb/fineweb2", "{:.4f}"),
    ("Wikipedia test BPB ↓", "bpb/wikipedia", "{:.4f}"),
    ("CLUE 平均准确率 ↑", "clue_avg", "{:.4f}"),
    ("FewCLUE 九项平均准确率 ↑", "fewclue_avg", "{:.4f}"),
    ("ZhoBLiMP 总体准确率 ↑", "zhoblimp", "{:.4f}"),
]


def collect(run_dir: Path | None, eval_dir: Path | None) -> dict:
    out: dict = {}
    if run_dir and (run_dir / "summary.json").exists():
        s = json.loads((run_dir / "summary.json").read_text())
        out.update(params=s.get("num_params"), tokens=s.get("tokens_seen"), gpu_hours=s.get("gpu_hours"),
                   tok_per_s=s.get("train_tok_per_s"), peak_mem_gb=s.get("peak_mem_gb"), env=s.get("env"))
    if eval_dir and (eval_dir / "results.json").exists():
        r = json.loads((eval_dir / "results.json").read_text())
        out.setdefault("params", r.get("num_params"))
        out["model_config"] = r.get("model_config")
        for source, v in (r.get("test_bpb") or {}).items():
            out[f"bpb/{source}"] = v
        summary = r.get("summary", {})
        out.update(clue_avg=summary.get("clue_avg_accuracy"), fewclue_avg=summary.get("fewclue_avg_accuracy"),
                   zhoblimp=summary.get("zhoblimp_accuracy"), tasks=r.get("tasks", {}))
    return out


def fmt(value, spec: str) -> str:
    return "—" if value is None else spec.format(value)


def delta(value, ref, spec: str) -> str:
    if value is None or ref is None:
        return "—"
    d = value - ref
    return ("+" if d > 0 else "") + spec.format(d)


def table(header: list[str], rows: list[list[str]]) -> str:
    sep = ["---"] + ["---:"] * (len(header) - 1)
    body = [header, sep, *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in body) + "\n"


def main_table(data: dict[str, dict]) -> str:
    names = list(data)
    ref = names[0]
    header = ["指标", *names] + [f"{n} − {ref}" for n in names[1:]]
    rows = []
    for label, key, spec in MAIN_ROWS:
        values = [data[n].get(key) for n in names]
        rows.append([label, *[fmt(v, spec) for v in values],
                     *[delta(v, values[0], spec) for v in values[1:]]])
    return table(header, rows)


def task_table(data: dict[str, dict], prefix: str, metric: str, spec: str = "{:.4f}") -> str:
    names = list(data)
    tasks = sorted({t for n in names for t in data[n].get("tasks", {})
                    if t.startswith(prefix) and data[n]["tasks"][t].get(metric) is not None})
    if not tasks:
        return ""
    header = ["子任务", "n", *names] + [f"{n} − {names[0]}" for n in names[1:]]
    rows = []
    for t in tasks:
        values = [data[n].get("tasks", {}).get(t, {}).get(metric) for n in names]
        n_ex = next((data[n]["tasks"][t]["n"] for n in names if t in data[n].get("tasks", {})), None)
        rows.append([t, fmt(n_ex, "{:,.0f}"), *[fmt(v, spec) for v in values],
                     *[delta(v, values[0], spec) for v in values[1:]]])
    return table(header, rows)


def phenomena_table(data: dict[str, dict]) -> str:
    names = list(data)
    phen = sorted({p for n in names for p in data[n].get("tasks", {}).get("zhoblimp", {}).get("phenomena", {})})
    if not phen:
        return ""
    header = ["语言现象", *names] + [f"{n} − {names[0]}" for n in names[1:]]
    rows = []
    for p in phen:
        values = [data[n].get("tasks", {}).get("zhoblimp", {}).get("phenomena", {}).get(p) for n in names]
        rows.append([p, *[fmt(v, "{:.4f}") for v in values], *[delta(v, values[0], "{:.4f}") for v in values[1:]]])
    return table(header, rows)


def build(data: dict[str, dict]) -> str:
    parts = ["# 结果表\n", "## 主表\n", main_table(data)]
    for title, prefix, metric in [("## CLUE 子任务（准确率）\n", "clue/", "accuracy"),
                                  ("## FewCLUE 子任务（准确率）\n", "fewclue/", "accuracy")]:
        t = task_table(data, prefix, metric)
        if t:
            parts += [title, t]
    for metric, title in [("em", "## CLUE 阅读理解（EM）\n"), ("f1", "## CLUE 阅读理解（F1）\n")]:
        t = task_table(data, "clue/", metric)
        if t:
            parts += [title, t]
    t = phenomena_table(data)
    if t:
        parts += ["## ZhoBLiMP 各语言现象（准确率）\n", t]
    return "\n".join(parts)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True,
                   help="label=run_dir[:eval_dir]; the first label is the reference column")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)

    data = {}
    for item in args.model:
        label, paths = item.split("=", 1)
        run, _, ev = paths.partition(":")
        data[label] = collect(Path(run) if run else None, Path(ev) if ev else None)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results_table.md").write_text(build(data))
    (out_dir / "results_table.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(build(data))


if __name__ == "__main__":
    main()
