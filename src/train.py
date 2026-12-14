from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from bpb import BPBEval
from data import PretrainData
from model import ModelConfig, Transformer

# Changing any of these on resume would silently break the comparison between runs.
RESUME_LOCKED_ARGS = (
    "seed", "global_batch", "total_tokens", "lr", "min_lr", "warmup_frac", "weight_decay", "grad_clip",
)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-config", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bpb-dir")
    p.add_argument("--tokenizer")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--global-batch", type=int, default=64)
    p.add_argument("--micro-batch", type=int, default=32)
    p.add_argument("--total-tokens", type=float, default=5e9)
    p.add_argument("--max-steps", type=int, help="stop early without changing the LR schedule")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup-frac", type=float, default=0.01)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--keep-every", type=int, default=10000)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args(argv)


def lr_at(step: int, total_steps: int, warmup_steps: int, peak: float, floor: float) -> float:
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank, torch.device("cuda", local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def resolve_dtype(name: str, device: torch.device) -> str:
    if name != "auto":
        return name
    if device.type == "cuda":
        # is_bf16_supported() is True on V100 via slow emulation; require native support (sm80+).
        return "bf16" if torch.cuda.get_device_capability(device)[0] >= 8 else "fp16"
    return "fp32"


def git_commit() -> str | None:
    try:
        root = Path(__file__).resolve().parent
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def environment_info(device: torch.device, world_size: int, dtype: str) -> dict:
    info = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "host": platform.node(),
        "device": str(device),
        "world_size": world_size,
        "dtype": dtype,
        "git_commit": git_commit(),
        "command": " ".join(sys.argv),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["cuda"] = torch.version.cuda
    return info


def main(argv=None) -> None:
    args = parse_args(argv)
    rank, world_size, local_rank, device = setup_distributed()
    master = rank == 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = resolve_dtype(args.dtype, device)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype)
    autocast = partial(torch.autocast, device.type, dtype=amp_dtype) if amp_dtype else nullcontext
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = ModelConfig.from_json(args.model_config)
    data = PretrainData(args.data_dir)
    if data.seq_len != cfg.max_seq_len:
        raise ValueError(f"data seq_len {data.seq_len} != model max_seq_len {cfg.max_seq_len}")
    if args.global_batch % (world_size * args.micro_batch):
        raise ValueError("global_batch must be divisible by world_size * micro_batch")
    n_micro = args.global_batch // (world_size * args.micro_batch)
    total_steps = min(
        math.ceil(args.total_tokens / (args.global_batch * data.seq_len)), data.num_steps(args.global_batch)
    )
    warmup_steps = max(1, round(args.warmup_frac * total_steps))

    torch.manual_seed(args.seed)
    raw_model = Transformer(cfg).to(device)
    optimizer = torch.optim.AdamW(
        raw_model.param_groups(args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=device.type == "cuda",
    )
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == "fp16")

    start_step, tokens_seen, wall_prev, train_prev = 0, 0, 0.0, 0.0
    latest = out_dir / "ckpt_latest.pt"
    if args.resume and latest.exists():
        ckpt = torch.load(latest, map_location=device, weights_only=True)
        if ckpt["model_config"] != cfg.to_dict():
            raise ValueError("model config differs from checkpoint")
        for key in RESUME_LOCKED_ARGS:
            if ckpt["args"][key] != getattr(args, key):
                raise ValueError(f"--{key.replace('_', '-')} differs from checkpoint: {ckpt['args'][key]}")
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step, tokens_seen = ckpt["step"], ckpt["tokens_seen"]
        wall_prev, train_prev = ckpt["wall_seconds"], ckpt["train_seconds"]
        del ckpt

    model = torch.compile(raw_model) if args.compile else raw_model
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    bpb_eval = None
    if args.bpb_dir and master:
        bpb_eval = BPBEval(args.bpb_dir, args.tokenizer, split="dev", seq_len=cfg.max_seq_len)

    metrics_path = out_dir / "metrics.jsonl"

    def log(record: dict) -> None:
        if master:
            with metrics_path.open("a") as f:
                f.write(json.dumps(record) + "\n")

    env = environment_info(device, world_size, dtype)
    if master and start_step == 0:
        run_info = {
            "model_config": cfg.to_dict(),
            "num_params": raw_model.num_params(),
            "args": vars(args),
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "micro_steps_per_step": n_micro,
            "env": env,
        }
        (out_dir / "run.json").write_text(json.dumps(run_info, indent=2))
        print(f"params {raw_model.num_params():,} | steps {total_steps} | warmup {warmup_steps} | {env}")
    log({"type": "launch", "start_step": start_step, "time": time.time(), "env": env, "args": vars(args)})

    t_launch = time.perf_counter()
    t_last = t_launch
    interval_time, interval_tokens, train_seconds = 0.0, 0, train_prev
    last_eval: dict = {}

    def pause() -> None:
        nonlocal t_last, interval_time
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        now = time.perf_counter()
        interval_time += now - t_last
        t_last = now

    def resume_clock() -> None:
        nonlocal t_last
        t_last = time.perf_counter()

    def wall_seconds() -> float:
        return wall_prev + time.perf_counter() - t_launch

    def run_eval(step: int) -> None:
        nonlocal last_eval
        if bpb_eval is not None:
            t0 = time.perf_counter()
            result = bpb_eval.evaluate(raw_model, args.eval_batch, autocast)
            last_eval = {f"dev_bpb/{k}": v for k, v in result.items()}
            log({"type": "eval", "step": step, "tokens": tokens_seen, **last_eval, "eval_seconds": time.perf_counter() - t0})
            print(f"eval step {step} | " + " | ".join(f"{k} {v:.4f}" for k, v in last_eval.items()))
        if world_size > 1:
            dist.barrier()

    def save(step: int) -> None:
        if master:
            state = {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step,
                "tokens_seen": tokens_seen,
                "wall_seconds": wall_seconds(),
                "train_seconds": train_seconds + interval_time,
                "model_config": cfg.to_dict(),
                "args": vars(args),
            }
            tmp = latest.with_suffix(".tmp")
            torch.save(state, tmp)
            os.replace(tmp, latest)
            if args.keep_every and step % args.keep_every == 0:
                shutil.copyfile(latest, out_dir / f"ckpt_step{step:06d}.pt")
        if world_size > 1:
            dist.barrier()

    if start_step == 0 and args.eval_every:
        run_eval(0)
        resume_clock()

    step = start_step
    saved_step = start_step
    for step in range(start_step, total_steps):
        if args.max_steps is not None and step >= args.max_steps:
            break
        lr = lr_at(step, total_steps, warmup_steps, args.lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = data.batch(step, args.global_batch, rank, world_size)
        step_targets = data.num_targets(step, args.global_batch)
        loss_sum = torch.zeros((), device=device)
        for i, (xb, yb) in enumerate(zip(x.tensor_split(n_micro), y.tensor_split(n_micro))):
            if device.type == "cuda":
                xb, yb = xb.pin_memory().to(device, non_blocking=True), yb.pin_memory().to(device, non_blocking=True)
            sync = model.no_sync() if world_size > 1 and i < n_micro - 1 else nullcontext()
            with sync:
                with autocast():
                    _, loss = model(xb, yb, reduction="sum")
                # DDP averages gradients over ranks, so scale by world_size to get the global token mean.
                scaler.scale(loss * (world_size / step_targets)).backward()
            loss_sum += loss.detach()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        done = step + 1
        tokens_seen += step_targets
        interval_tokens += step_targets
        is_last = done == total_steps

        if done % args.log_every == 0 or is_last:
            if world_size > 1:
                dist.all_reduce(loss_sum)
            pause()
            train_seconds += interval_time
            record = {
                "type": "train",
                "step": done,
                "tokens": tokens_seen,
                "loss": loss_sum.item() / step_targets,
                "lr": lr,
                "grad_norm": grad_norm.item(),
                "tok_per_s": interval_tokens / interval_time,
                "wall_hours": wall_seconds() / 3600,
                "gpu_hours": wall_seconds() * world_size / 3600,
            }
            if device.type == "cuda":
                record["peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
            log(record)
            if master:
                print(
                    f"step {done}/{total_steps} | loss {record['loss']:.4f} | lr {lr:.2e} | "
                    f"gnorm {record['grad_norm']:.3f} | {record['tok_per_s']:,.0f} tok/s | "
                    f"{record['gpu_hours']:.2f} GPU-h"
                )
            interval_time, interval_tokens = 0.0, 0

        if args.eval_every and (done % args.eval_every == 0 or is_last):
            pause()
            run_eval(done)
            resume_clock()
        if done % args.ckpt_every == 0 or is_last:
            pause()
            save(done)
            saved_step = done
            resume_clock()
    else:
        step = total_steps

    if step != saved_step:
        pause()
        save(step)

    if master and step == total_steps:
        torch.save({"model": raw_model.state_dict(), "model_config": cfg.to_dict()}, out_dir / "model_final.pt")
        summary = {
            "num_params": raw_model.num_params(),
            "steps": total_steps,
            "tokens_seen": tokens_seen,
            "wall_hours": wall_seconds() / 3600,
            "gpu_hours": wall_seconds() * world_size / 3600,
            "train_tok_per_s": tokens_seen / max(train_seconds, 1e-9),
            "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
            **last_eval,
            "env": env,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
