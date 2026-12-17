"""Build the training matrices of every label source."""

import argparse
import gzip
import json
from pathlib import Path

from beacon.data import Bundle
from evaluation.responses import context_fits
from evaluation.responses import label_bundle
import numpy as np
import pandas as pd

SIZES = {"k562": {"S": 796, "L": 5000}, "rpe1": {"S": 1000, "L": 5000}}
FOLDS = 5


def context_data(bundle, context):
    prepared = bundle.manifest["prepared"][context]
    training = bundle.arrays(
        prepared["training"]
        if context == "rpe1"
        else context_fits(bundle, context)[0]["reference"]["training"]
    )
    return training


def symbol_index(symbols):
    counts = pd.Series(symbols).value_counts()
    return {s: i for i, s in enumerate(symbols) if counts[s] == 1}


def frame_pairs(frame, index, tfs):
    source = frame.source_genesymbol.map(index)
    target = frame.target_genesymbol.map(index)
    keep = source.notna() & target.notna()
    pairs = np.column_stack([
        source[keep].astype(int),
        target[keep].astype(int),
    ])
    pairs = pairs[np.isin(pairs[:, 0], tfs) & (pairs[:, 0] != pairs[:, 1])]
    return np.unique(pairs, axis=0)


def string_pairs(folder, index, tfs, threshold=700):
    with gzip.open(folder / "9606.protein.info.v12.0.txt.gz", "rt") as handle:
        info = pd.read_csv(handle, sep="\t")
    name = dict(zip(info["#string_protein_id"], info.preferred_name))
    links = pd.read_csv(folder / "9606.protein.links.v12.0.txt.gz", sep=" ")
    links = links[links.combined_score >= threshold]
    frame = pd.DataFrame(
        dict(
            source_genesymbol=links.protein1.map(name),
            target_genesymbol=links.protein2.map(name),
        )
    ).dropna()
    return frame_pairs(frame, index, tfs)


def matrix_pairs(matrix, rows):
    """Ordered pairs (gene index of regulator, gene index of target) of a boolean matrix."""
    r, c = np.nonzero(matrix)
    pairs = np.column_stack([np.asarray(rows)[r], c])
    return pairs[pairs[:, 0] != pairs[:, 1]]


def build(n, tfs, positives, withheld=()):
    """Training matrix: known interactions, five sampled unlabeled pairs each."""
    allowed = np.zeros((n, n), dtype=bool)
    allowed[np.setdiff1d(tfs, np.asarray(withheld, dtype=int))] = True
    np.fill_diagonal(allowed, False)
    train = np.full((n, n), -1, dtype=np.int8)
    train[tuple(positives.T)] = 1
    if not allowed[tuple(positives.T)].all():
        raise ValueError("A known interaction lies outside the allowed pairs")
    unknown = np.flatnonzero(allowed & (train != 1))
    chosen = np.random.default_rng(42).choice(
        unknown, size=5 * len(positives), replace=False
    )
    train.flat[chosen] = 0
    return train


def subsample(pairs, size, seed=42):
    if len(pairs) < size:
        raise ValueError(f"Only {len(pairs)} interactions for size {size}")
    chosen = np.random.default_rng(seed).choice(len(pairs), size, replace=False)
    return pairs[np.sort(chosen)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    bundle = Bundle(args.config)
    collectri = bundle.frame(
        bundle.manifest["temporal"]["references"]["collectri"],
        sep="\t",
        low_memory=False,
    )
    records = []
    for context, sizes in SIZES.items():
        training = context_data(bundle, context)
        genes, symbols, tfs = (
            training["genes"],
            training["symbols"],
            training["tf_indices"],
        )
        n, index = len(genes), symbol_index(symbols)
        order = np.random.default_rng(42).permutation(len(tfs))
        fold = np.empty(len(tfs), dtype=int)
        fold[order] = np.arange(len(tfs)) % FOLDS
        np.savez_compressed(
            args.out / f"{context}_axes.npz",
            genes=genes,
            symbols=symbols,
            tf_indices=tfs,
            fold=fold,
            paper_train=training["train"],
        )
        labels = label_bundle(bundle, context, genes, genes[tfs])
        available = {
            "collectri": frame_pairs(collectri, index, tfs),
            "string": string_pairs(args.sources, index, tfs),
            "response": matrix_pairs(
                labels["support"], tfs[labels["selected"]]
            ),
        }
        if context == "k562":
            binding = bundle.arrays(bundle.manifest["prepared"]["binding"])
            rows = np.flatnonzero(binding["assayed"])
            available["binding"] = matrix_pairs(
                binding["primary"][rows] & binding["annotated"][None, :],
                tfs[rows],
            )
        for source, pairs in available.items():
            record = dict(
                context=context,
                source=source,
                mapped_interactions=len(pairs),
                regulators_with_interactions=len(np.unique(pairs[:, 0])),
            )
            records.append(record)
            for size_name, size in sizes.items():
                if source in ("response", "binding"):
                    for f in range(FOLDS):
                        withheld = tfs[fold == f]
                        outside = pairs[~np.isin(pairs[:, 0], withheld)]
                        chosen = subsample(outside, size)
                        train = build(n, tfs, chosen, withheld)
                        if (train[withheld] != -1).any():
                            raise ValueError(
                                "A withheld regulator entered training"
                            )
                        np.savez_compressed(
                            args.out
                            / f"{context}__{source}__{size_name}__fold{f}.npz",
                            train=train,
                            score_rows=np.flatnonzero(fold == f),
                        )
                else:
                    train = build(n, tfs, subsample(pairs, size))
                    np.savez_compressed(
                        args.out / f"{context}__{source}__{size_name}__all.npz",
                        train=train,
                        score_rows=np.arange(len(tfs)),
                    )
    (args.out / "sources.json").write_text(json.dumps(records, indent=1))
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
