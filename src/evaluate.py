from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from bpb import BPBEval
from lm_eval import LM, load_model, reading_em, reading_f1, slln_lp

READING_PROMPT = "文章：{context}\n问题：{question}\n答案："
READING_MAX_NEW = 48
SLOT_RE = re.compile(r"#idiom\d*#")


def fill_slot(text: str, slot: str, candidate: str) -> str:
    other_slots_filled = SLOT_RE.sub(lambda m: m.group(0) if m.group(0) == slot else "成语", text)
    return other_slots_filled.replace(slot, candidate)


def argmax(scores: list[float]) -> int:
    return int(np.argmax(scores))


def run_classification(lm: LM, task: dict, rows: list[dict]):
    preds, records = [], []
    for r in rows:
        scores = lm.score_candidates([lm.encode(r["prompt"] + c) for c in task["choices"]])
        pred = argmax(scores)
        preds.append(pred)
        records.append({"id": r["id"], "pred": pred, "answer": r["answer"], "scores": scores})
    labeled = [(p, r["answer"]) for p, r in zip(preds, rows) if r["answer"] is not None]
    metrics = {"n": len(rows)}
    metrics["accuracy"] = float(np.mean([p == a for p, a in labeled])) if labeled else None
    return metrics, records


def run_filled_sentence(lm: LM, task: dict, rows: list[dict]):
    records = []
    for r in rows:
        scores = lm.score_candidates([lm.encode(fill_slot(r["text"], r["slot"], c)) for c in r["choices"]])
        records.append({"id": r["id"], "pred": argmax(scores), "answer": r["answer"], "scores": scores})
    return {"n": len(rows), "accuracy": float(np.mean([x["pred"] == x["answer"] for x in records]))}, records


def run_filled_sentence_assignment(lm: LM, task: dict, rows: list[dict]):
    # Slots of one original passage share a candidate list; assign candidates without reuse
    # to maximise the summed log-likelihood.
    metrics, records = run_filled_sentence(lm, task, rows)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["group_id"]].append(i)
    for idx in groups.values():
        if any(rows[i]["choices"] != rows[idx[0]]["choices"] for i in idx):
            raise ValueError(f"inconsistent choices in group {rows[idx[0]]['group_id']}")
        score = np.array([records[i]["scores"] for i in idx])
        slot_ids, cand_ids = linear_sum_assignment(score, maximize=True)
        for s, c in zip(slot_ids, cand_ids):
            records[idx[s]]["pred_independent"] = records[idx[s]]["pred"]
            records[idx[s]]["pred"] = int(c)
    metrics["accuracy"] = float(np.mean([x["pred"] == x["answer"] for x in records]))
    metrics["accuracy_independent_argmax"] = float(
        np.mean([x["pred_independent"] == x["answer"] for x in records])
    )
    metrics["groups"] = len(groups)
    return metrics, records


def run_reading_choices(lm: LM, task: dict, rows: list[dict]):
    records = []
    for r in rows:
        prompt = READING_PROMPT.format(context=r["context"], question=r["question"])
        scores = lm.score_candidates([lm.encode(prompt + c) for c in r["choices"]])
        pred = argmax(scores)
        records.append({"id": r["id"], "pred": pred, "answer": r["answer"],
                        "correct": pred in r["acceptable_answers"], "scores": scores})
    return {"n": len(rows), "accuracy": float(np.mean([x["correct"] for x in records]))}, records


def reading_prompt_ids(lm: LM, context: str, question: str) -> list[int]:
    # Keep the head of the context, the full question and a 48-token generation reserve.
    limit = lm.max_len - READING_MAX_NEW
    ids = lm.encode(READING_PROMPT.format(context=context, question=question))
    if len(ids) <= limit:
        return ids
    lo, hi = 0, len(context)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(lm.encode(READING_PROMPT.format(context=context[:mid], question=question))) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return lm.encode(READING_PROMPT.format(context=context[:lo], question=question))


def run_reading_generation(lm: LM, task: dict, rows: list[dict], batch_size: int):
    prompts = [reading_prompt_ids(lm, r["context"], r["question"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    outputs: list[list[int]] = [[] for _ in rows]
    for lo in range(0, len(order), batch_size):
        idx = order[lo : lo + batch_size]
        for i, out in zip(idx, lm.generate([prompts[i] for i in idx], READING_MAX_NEW)):
            outputs[i] = out
    records = []
    for r, p, out in zip(rows, prompts, outputs):
        pred = lm.decode(out)
        records.append({"id": r["id"], "prediction": pred, "answers": r["answers"],
                        "em": reading_em(pred, r["answers"]), "f1": reading_f1(pred, r["answers"]),
                        "prompt_tokens": len(p)})
    metrics = {"n": len(rows), "em": float(np.mean([x["em"] for x in records])),
               "f1": float(np.mean([x["f1"] for x in records]))}
    return metrics, records


def run_minimal_pairs(lm: LM, task: dict, rows: list[dict], batch_size: int):
    alpha = task["alpha"]
    sents = [lm.encode(r[k]) for r in rows for k in ("good", "bad")]
    scored = lm.sequence_logprobs(sents, batch_size=batch_size)
    records, by_phen, by_paradigm = [], defaultdict(list), defaultdict(list)
    for j, r in enumerate(rows):
        (lp_g, n_g), (lp_b, n_b) = scored[2 * j], scored[2 * j + 1]
        good, bad = slln_lp(lp_g, n_g, alpha), slln_lp(lp_b, n_b, alpha)
        correct = good > bad  # ties fail
        by_phen[r["phenomenon"]].append(correct)
        by_paradigm[r["id"].rsplit("/", 1)[0]].append(correct)
        records.append({"id": r["id"], "phenomenon": r["phenomenon"], "good": good, "bad": bad, "correct": correct})
    metrics = {
        "n": len(rows),
        "accuracy": float(np.mean([x["correct"] for x in records])),
        "phenomena": {k: float(np.mean(v)) for k, v in sorted(by_phen.items())},
        "paradigms": {k: float(np.mean(v)) for k, v in sorted(by_paradigm.items())},
    }
    return metrics, records


def limit_rows(task: dict, n: int | None) -> list[dict]:
    rows = task["rows"]
    if n is None:
        return rows
    if task["kind"] == "filled_sentence_assignment":
        keep = list(dict.fromkeys(r["group_id"] for r in rows))[:n]
        return [r for r in rows if r["group_id"] in set(keep)]
    return rows[:n]


def summarize(tasks: dict) -> dict:
    clue_acc = {k: v["accuracy"] for k, v in tasks.items()
                if k.startswith("clue/") and v.get("accuracy") is not None}
    few_acc = {k: v["accuracy"] for k, v in tasks.items() if k.startswith("fewclue/")}
    summary = {}
    if clue_acc:
        summary["clue_avg_accuracy"] = float(np.mean(list(clue_acc.values())))
        summary["clue_avg_tasks"] = sorted(clue_acc)
    if few_acc:
        summary["fewclue_avg_accuracy"] = float(np.mean(list(few_acc.values())))
        summary["fewclue_avg_tasks"] = sorted(few_acc)
    if "zhoblimp" in tasks:
        summary["zhoblimp_accuracy"] = tasks["zhoblimp"]["accuracy"]
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-root", required=True, help="zh-baseline-5b-data directory")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tasks", default="all", help="'all', 'bpb', or comma-separated names/prefixes, e.g. clue/,zhoblimp")
    p.add_argument("--limit", type=int, help="first N rows (groups for CLUE ChID) per task, for smoke tests")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    # Protocol: FP32 with TF32 disabled.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root, out_dir = Path(args.data_root), Path(args.out_dir)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = load_model(args.ckpt, device)
    tokenizer = root / "tokenizer" / "tokenizer.model"
    lm = LM(model, tokenizer)

    results_path = out_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {"tasks": {}}
    results.update({"checkpoint": str(args.ckpt), "model_config": model.cfg.to_dict(),
                    "num_params": model.num_params(), "limit": args.limit})
    selected = [s.strip() for s in args.tasks.split(",")]

    def wanted(name: str) -> bool:
        return "all" in selected or any(name == s or (s.endswith("/") and name.startswith(s)) for s in selected)

    def save() -> None:
        results["summary"] = summarize(results["tasks"])
        results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    if "all" in selected or "bpb" in selected:
        t0 = time.time()
        ev = BPBEval(root / "eval" / "bpb", tokenizer, split="test", seq_len=model.cfg.max_seq_len)
        results["test_bpb"] = ev.evaluate(model, batch_size=args.batch_size)
        print(f"test BPB {results['test_bpb']} ({time.time() - t0:.0f}s)", flush=True)
        save()

    tasks = json.loads((root / "eval" / "benchmarks" / "tasks.json").read_text())
    for task in tasks:
        name, kind = task["name"], task["kind"]
        if not wanted(name):
            continue
        t0 = time.time()
        rows = limit_rows(task, args.limit)
        if kind == "classification":
            metrics, records = run_classification(lm, task, rows)
        elif kind == "filled_sentence":
            metrics, records = run_filled_sentence(lm, task, rows)
        elif kind == "filled_sentence_assignment":
            metrics, records = run_filled_sentence_assignment(lm, task, rows)
        elif kind == "reading_choices":
            metrics, records = run_reading_choices(lm, task, rows)
        elif kind == "reading_generation":
            metrics, records = run_reading_generation(lm, task, rows, args.batch_size)
        elif kind == "minimal_pairs":
            metrics, records = run_minimal_pairs(lm, task, rows, args.batch_size * 4)
        else:
            raise ValueError(f"unknown task kind {kind}")
        metrics.update(kind=kind, split=task["split"], random_accuracy=task.get("random_accuracy"),
                       majority_accuracy=task.get("majority_accuracy"), seconds=time.time() - t0)
        results["tasks"][name] = metrics
        pred_file = out_dir / "predictions" / (name.replace("/", "_") + ".jsonl")
        pred_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        shown = {k: metrics[k] for k in ("accuracy", "em", "f1") if metrics.get(k) is not None}
        print(f"{name}: {shown} n={metrics['n']} ({metrics['seconds']:.0f}s)", flush=True)
        save()
    save()
    print(json.dumps(results["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
