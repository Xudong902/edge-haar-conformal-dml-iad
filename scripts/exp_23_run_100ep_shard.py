import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_ROOT / "src"))
sys.path.insert(0, str(EXP_ROOT / "scripts"))

from datasets import MVTEC_CATEGORIES
from env_paths import configure_local_caches
from exp_16_mvtec15_100ep import run_one


PRIORITY_CATS = [
    "toothbrush", "screw", "capsule", "transistor", "cable",
    "wood", "zipper", "pill", "grid", "metal_nut",
    "hazelnut", "carpet", "leather", "tile", "bottle",
]
assert set(PRIORITY_CATS) == set(MVTEC_CATEGORIES)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2026])
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--variant", choices=["wav", "nowav"], default="wav")
    args = parser.parse_args()

    configure_local_caches()
    torch.set_num_threads(args.threads)
    run_dir = EXP_ROOT / "runs" / "exp_16_mvtec15_100ep"
    for sub in ["artifacts", "checkpoints", "metrics", "logs"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)


    jobs = [(cat, s) for s in args.seeds for cat in PRIORITY_CATS]
    my_jobs = [j for i, j in enumerate(jobs) if (i % args.num_shards) == args.shard_idx]

    variant_name = "wav_linear_attn_100ep" if args.variant == "wav" else "nowav_linear_attn_100ep"
    use_w = args.variant == "wav"
    print(f"[SHARD {args.shard_idx}/{args.num_shards}] variant={variant_name} threads={args.threads} jobs={len(my_jobs)}", flush=True)
    t_all = time.perf_counter()
    for idx, (cat, s) in enumerate(my_jobs, 1):
        print(f"[SHARD {args.shard_idx}] ({idx}/{len(my_jobs)}) Starting {cat} seed={s}...", flush=True)
        run_one(cat, s, variant_name, use_w, run_dir, force=False)
    print(f"[SHARD {args.shard_idx}] ALL {len(my_jobs)} JOBS DONE in {(time.perf_counter()-t_all)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
