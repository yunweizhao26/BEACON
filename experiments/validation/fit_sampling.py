"""Fit BEACON with 1, 5 or 20 sampled unlabeled pairs per known interaction.

Fixed pools: the test and validation pools of the paper are unchanged, and only
the number of sampled unlabeled training pairs changes. When a pool cannot
supply the requested number, the largest feasible whole ratio is used and
recorded. External contexts: the known interactions of the paper's prior are
kept and the unlabeled pairs are redrawn with the paper's rule and seed.
"""

import argparse
import json
from pathlib import Path
import resource
import time

from beacon import pairs
from beacon.data import Bundle
from beacon.features import expression_features
from evaluation.responses import context_fits
from experiments import fixed_pools
import numpy as np
import torch


def set_ratio(ratio):
    pairs.UNLABELED_PER_KNOWN = ratio
    fixed_pools.UNLABELED_PER_KNOWN = ratio


def fixed(bundle, args):
    expression, genes, truth, tfs = bundle.dataset(args.dataset)
    set_ratio(1)
    base = pairs.make_split(truth, tfs, args.split_seed, args.coverage)
    known = int((base["train"] == 1).sum())
    pool = (
        len(base["eligible_edges"])
        - int((base["valid"] != -1).sum())
        - int((base["test"] != -1).sum())
        - known
    )
    ratio = min(args.ratio, pool // known)
    set_ratio(ratio)
    split = pairs.make_split(truth, tfs, args.split_seed, args.coverage)
    for key in ("valid", "test"):
        if not np.array_equal(split[key], base[key]):
            raise ValueError(f"Held-out pool changed with the ratio: {key}")
    fixed_pools.seed_optimization(args.seed)
    features = expression_features(expression, components=64).copy()
    fitted, projected, model, likelihood = fixed_pools.fit_features(
        features, split["train"], seed=args.seed, device=args.device
    )
    edges = np.argwhere(split["test"] != -1)
    scores, _ = fixed_pools.predict_pairs(
        projected, model, likelihood, edges, device=args.device, variance=False
    )
    np.savez_compressed(
        args.out / "test.npz",
        edges=edges,
        labels=split["test"][tuple(edges.T)],
        scores=scores,
    )
    return dict(
        requested_ratio=args.ratio,
        ratio=ratio,
        known_interactions=known,
        sampled_unlabeled=int((split["train"] == 0).sum()),
    ), fitted


def external(bundle, args):
    prepared = bundle.manifest["prepared"][args.context]
    data = bundle.arrays(prepared["expression"])
    training = bundle.arrays(
        prepared["training"]
        if args.context == "rpe1"
        else context_fits(bundle, args.context)[0]["reference"]["training"]
    )
    paper, tfs = training["train"], training["tf_indices"]
    n = len(paper)
    allowed = np.zeros((n, n), dtype=bool)
    allowed[tfs] = True
    np.fill_diagonal(allowed, False)
    train = np.full((n, n), -1, dtype=np.int8)
    train[paper == 1] = 1
    known = int((train == 1).sum())
    unknown = np.flatnonzero(allowed & (train != 1))
    chosen = np.random.default_rng(42).choice(
        unknown, size=args.ratio * known, replace=False
    )
    train.flat[chosen] = 0
    if args.ratio == 5 and not np.array_equal(train, paper):
        raise ValueError(
            "Ratio 5 does not reproduce the paper's training matrix"
        )
    set_ratio(args.ratio)
    fixed_pools.seed_optimization(args.seed)
    features = expression_features(
        np.asarray(data["expression"], dtype=np.float32)
        if args.context == "rpe1"
        else data["expression"],
        components=64,
    ).copy()
    fitted, projected, model, likelihood = fixed_pools.fit_features(
        features, train, seed=args.seed, device=args.device
    )
    scores = np.empty((len(tfs), n), dtype=np.float32)
    targets = np.arange(n)
    for row, source in enumerate(tfs):
        edges = np.column_stack([np.full(n, source), targets])
        scores[row], _ = fixed_pools.predict_pairs(
            projected,
            model,
            likelihood,
            edges,
            device=args.device,
            batch_size=4096,
            variance=False,
        )
    np.save(args.out / "gp.npy", scores)
    np.savez_compressed(
        args.out / "unlabeled_mask.npz", values=train[tfs] == -1
    )
    return dict(
        requested_ratio=args.ratio,
        ratio=args.ratio,
        known_interactions=known,
        sampled_unlabeled=int((train == 0).sum()),
    ), fitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ratio", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset", type=int)
    parser.add_argument("--coverage", type=float)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--context")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    bundle = Bundle(args.config)
    started = time.perf_counter()
    record, fitted = (external if args.context else fixed)(bundle, args)
    record.update(
        dataset=args.dataset,
        coverage=args.coverage,
        split_seed=args.split_seed,
        context=args.context,
        seed=args.seed,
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
