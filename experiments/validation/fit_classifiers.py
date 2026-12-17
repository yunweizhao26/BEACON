"""One encoder, four scoring heads, every candidate pair.

For one context and optimization seed, refit BEACON exactly as the paper's
external fit does and score all candidate pairs with the GP classifier, the
pair decoder that trained the encoder, a logistic classifier on the
concatenated representations and a logistic classifier on the pair-interaction
features. The GP and concatenated-logistic scores are compared with the scores
saved in the data bundle.
"""

import argparse
import json
from pathlib import Path
import resource
import time

from beacon.data import Bundle
from beacon.features import expression_features
from beacon.features import feature_control
from beacon.pairs import classifier
from beacon.pairs import decoder_scores
from beacon.pairs import pair_features
from evaluation.responses import context_fits
from experiments.fixed_pools import fit_features
from experiments.fixed_pools import predict_pairs
from experiments.fixed_pools import seed_optimization
import numpy as np
import torch


def interaction_features(embedding, edges):
    source, target = embedding[edges[:, 0]], embedding[edges[:, 1]]
    return np.concatenate(
        [source, target, source * target, np.abs(source - target)], axis=1
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--context", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    bundle = Bundle(args.config)
    started = time.perf_counter()
    fit = next(
        f
        for f in context_fits(bundle, args.context)
        if f["condition"]["seed"] == args.seed
    )
    prepared = bundle.manifest["prepared"][args.context]
    data = bundle.arrays(prepared["expression"])
    training = bundle.arrays(
        prepared["training"]
        if args.context == "rpe1"
        else fit["reference"]["training"]
    )
    for key in ("genes", "tf_indices"):
        if key in data and not np.array_equal(data[key], training[key]):
            raise ValueError(f"Prepared and training axes differ: {key}")
    train, tfs = training["train"], training["tf_indices"]
    seed_optimization(args.seed)
    if args.context == "rpe1":
        features = expression_features(
            np.asarray(data["expression"], dtype=np.float32), components=64
        )
    else:
        features = feature_control(
            expression_features(data["expression"], components=64)
        )
    fitted, projected, model, likelihood = fit_features(
        features, train, seed=args.seed, inducing_points=500, device=args.device
    )
    edges = np.argwhere(train != -1)
    labels = train[tuple(edges.T)]
    concat = classifier(pair_features(projected, edges), labels)
    interaction = classifier(interaction_features(projected, edges), labels)
    n = len(train)
    heads = {
        name: np.empty((len(tfs), n), dtype=np.float32)
        for name in ("gp", "decoder", "logistic_concat", "logistic_interaction")
    }
    targets = np.arange(n)
    for row, source in enumerate(tfs):
        pairs = np.column_stack([np.full(n, source), targets])
        heads["gp"][row], _ = predict_pairs(
            projected,
            model,
            likelihood,
            pairs,
            device=args.device,
            batch_size=2048 if args.context != "rpe1" else 4096,
            variance=False,
        )
        logits = decoder_scores(fitted.encoder, features, pairs)
        heads["decoder"][row] = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
        heads["logistic_concat"][row] = concat.predict_proba(
            pair_features(projected, pairs)
        )[:, 1]
        heads["logistic_interaction"][row] = interaction.predict_proba(
            interaction_features(projected, pairs)
        )[:, 1]
    for name, values in heads.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite scores: {name}")
        np.save(args.out / f"{name}.npy", values)
    saved = bundle.array(fit["reference"]["beacon"])
    record = dict(
        context=args.context,
        seed=args.seed,
        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        seconds=time.perf_counter() - started,
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        peak_cuda_allocated_mb=torch.cuda.max_memory_allocated() / 2**20
        if args.device == "cuda"
        else None,
        gp_max_abs_difference_from_bundle=float(
            np.abs(heads["gp"] - saved).max()
        ),
        gp_identical_to_bundle=bool(np.array_equal(heads["gp"], saved)),
        training_log=fitted.training_log,
    )
    if "learned_logistic" in fit["reference"]:
        other = bundle.array(fit["reference"]["learned_logistic"])
        record["logistic_max_abs_difference_from_bundle"] = float(
            np.abs(heads["logistic_concat"] - other).max()
        )
    (args.out / "record.json").write_text(
        json.dumps(record, indent=1, default=str)
    )
    print(json.dumps({k: v for k, v in record.items() if k != "training_log"}))


if __name__ == "__main__":
    main()
