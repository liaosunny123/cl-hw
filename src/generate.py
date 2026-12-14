from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lm_eval import LM, load_model


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--prompts", default="prompts/continuation.json")
    p.add_argument("--out", required=True)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.65)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--num-samples", type=int, default=3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    lm = LM(load_model(args.ckpt, device), args.tokenizer)
    prompts = json.loads(Path(args.prompts).read_text())
    settings = {k: getattr(args, k) for k in ("max_new_tokens", "temperature", "top_p", "repetition_penalty", "seed")}

    results = []
    for item in prompts:
        samples = []
        for s in range(args.num_samples):
            # Seed depends only on (seed, sample index), so both models see identical sampling noise.
            gen = torch.Generator(device=device).manual_seed(args.seed + s)
            out = lm.generate([lm.encode(item["text"])], args.max_new_tokens, args.temperature,
                              args.top_p, args.repetition_penalty, gen)[0]
            samples.append(lm.decode(out))
        results.append({**item, "samples": samples})
        print(f"== {item['id']} ({item['type']})\n{item['text']}")
        for i, text in enumerate(samples):
            print(f"-- sample {i}: {text}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"checkpoint": args.ckpt, "settings": settings, "results": results},
                                         indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
