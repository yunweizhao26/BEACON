"""Fit BEACON on one prepared training matrix and score the requested regulators."""

import argparse
import json
from pathlib import Path
import resource
import time

from beacon.data import Bundle
from beacon.features import expression_features
from experiments.fixed_pools import fit_features
from experiments.fixed_pools import predict_pairs
from experiments.fixed_pools import seed_optimization
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--context", required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    bundle = Bundle(args.config)
    started = time.perf_counter()
    data = bundle.arrays(
        bundle.manifest["prepared"][args.context]["expression"]
    )
    axes = np.load(args.training.parent / f"{args.context}_axes.npz")
    if "genes" in data and not np.array_equal(data["genes"], axes["genes"]):
        raise ValueError("Expression and training axes differ")
    tfs = axes["tf_indices"]
    with np.load(args.training) as prepared:
        train, rows = prepared["train"], prepared["score_rows"]
    seed_optimization(args.seed)
    features = expression_features(
        np.asarray(data["expression"], dtype=np.float32)
        if args.context == "rpe1"
        else data["expression"],
        components=64,
    ).copy()
    fitted, projected, model, likelihood = fit_features(
        features, train, seed=args.seed, inducing_points=500, device=args.device
    )
    n = len(train)
    scores = np.empty((len(rows), n), dtype=np.float32)
    targets = np.arange(n)
    for k, row in enumerate(rows):
        pairs = np.column_stack([np.full(n, tfs[row]), targets])
        scores[k], _ = predict_pairs(
            projected,
            model,
            likelihood,
            pairs,
            device=args.device,
            batch_size=4096,
            variance=False,
        )
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    np.save(args.out / "gp.npy", scores)
    record = dict(
        context=args.context,
        training=args.training.name,
        seed=args.seed,
        known_interactions=int((train == 1).sum()),
        sampled_unlabeled=int((train == 0).sum()),
        scored_regulators=len(rows),
        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        seconds=time.perf_counter() - started,
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_cuda_allocated_mb=torch.cuda.max_memory_allocated() / 2**20
        if args.device == "cuda"
        else None,
        training_log=fitted.training_log,
    )
    (args.out / "record.json").write_text(
        json.dumps(record, indent=1, default=str)
    )
    print(json.dumps({k: v for k, v in record.items() if k != "training_log"}))


if __name__ == "__main__":
    main()
