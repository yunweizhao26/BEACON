"""Label sources at matched label counts."""

import argparse
from pathlib import Path

from beacon.data import Bundle
import numpy as np
import pandas as pd
from experiments.validation import rankings

SEEDS = (42, 14, 100)
FOLDS = 5
PAPER = "DoRothEA (paper)"
NAMES = {
    "collectri": "CollecTRI",
    "string": "STRING",
    "binding": "K562 binding",
    "response": "Response",
}


def mean_scores(folder):
    return np.mean(
        [
            np.load(folder / f"seed_{seed}" / "gp.npy").astype(np.float64)
            for seed in SEEDS
        ],
        axis=0,
    )


def source_matrices(root, context, source, size, tfs):
    """BEACON scores, target popularity and unlabeled mask for one label set."""
    n_tf = len(tfs)
    crossfit = source in ("binding", "response")
    parts = [f"fold{f}" for f in range(FOLDS)] if crossfit else ["all"]
    scores = popularity = free = None
    for part in parts:
        name = f"{context}__{source}__{size}__{part}"
        with np.load(root / "training" / f"{name}.npz") as prepared:
            train, rows = prepared["train"], prepared["score_rows"]
        values = mean_scores(root / "fits" / name)
        if scores is None:
            n = train.shape[0]
            scores = np.full((n_tf, n), np.nan)
            popularity = np.zeros((n_tf, n))
            free = np.zeros((n_tf, n), dtype=bool)
        scores[rows] = values
        popularity[rows] = (train == 1).sum(axis=0)[None, :]
        free[rows] = train[tfs[rows]] == -1
    free[np.arange(n_tf), tfs] = False
    if not np.isfinite(scores).all():
        raise ValueError(f"Incomplete scores: {context} {source} {size}")
    return scores, popularity, free


def summarize(frame, group, base):
    rows, paired = [], []
    for key, part in frame.groupby(group, sort=False):
        indices = rankings.boot_indices(len(part))
        ratio, low, high = rankings.ratio_interval(
            part.observed100.to_numpy(), part.expected100.to_numpy(), indices
        )
        row = dict(
            zip(group, key),
            tfs=len(part),
            ap_over_chance=part.ap.mean() / part.chance.mean(),
            top100=part.top100.mean(),
            prevalence=part.prevalence.mean(),
            matched_ratio100=ratio,
            matched_low=low,
            matched_high=high,
        )
        if "h100" in part and part.h100.notna().all():
            hr, hl, hh = rankings.ratio_interval(
                part.h100.to_numpy(), part.prevalence.to_numpy(), indices
            )
            row.update(h100_over_prevalence=hr, h100_low=hl, h100_high=hh)
        if "abs_effect100" in part and part.abs_effect100.notna().all():
            row["abs_effect100"] = part.abs_effect100.mean()
        rows.append(row)
    for (context, assay), part in frame.groupby(
        ["context", "assay"], sort=False
    ):
        for column in ("h100", "ap", "top100"):
            if column not in part or part[column].isna().any():
                continue
            wide = part.pivot(index="tf", columns="variant", values=column)
            indices = rankings.boot_indices(len(wide))
            for variant in wide.columns:
                if variant == base:
                    continue
                mean, low, high = rankings.interval(
                    (wide[variant] - wide[base]).to_numpy(), indices
                )
                paired.append(
                    dict(
                        context=context,
                        assay=assay,
                        endpoint=column,
                        variant=variant,
                        minus_paper_prior=mean,
                        low=low,
                        high=high,
                    )
                )
    return pd.DataFrame(rows), pd.DataFrame(paired)


def label_popularity_comparisons(frame):
    """Pair BEACON with label popularity within each source, size and assay."""
    data = frame.copy()
    data[["labels", "ranking"]] = data.variant.str.split(
        " | ", regex=False, expand=True
    )
    rows = []
    for (context, assay, labels), part in data.groupby(
        ["context", "assay", "labels"], sort=False
    ):
        for endpoint in ("ap", "top100", "h100"):
            if endpoint not in part or part[endpoint].isna().all():
                continue
            wide = part.pivot(index="tf", columns="ranking", values=endpoint)
            if wide.isna().any().any():
                raise ValueError(
                    f"Unpaired {endpoint}: {context} {assay} {labels}"
                )
            beacon = wide["BEACON"].to_numpy()
            popularity = wide["Target popularity"].to_numpy()
            difference, low, high = rankings.interval(
                beacon - popularity, rankings.boot_indices(len(wide))
            )
            rows.append(
                dict(
                    context=context,
                    assay=assay,
                    labels=labels,
                    endpoint=endpoint,
                    beacon=beacon.mean(),
                    popularity=popularity.mean(),
                    difference=difference,
                    low=low,
                    high=high,
                    sign="+" if low > 0 else "-" if high < 0 else "0",
                )
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bundle = Bundle(args.config)
    rows = []
    for context in ("k562", "rpe1"):
        train, scores, discovery, expression, labels = rankings.load(
            bundle, context
        )
        tfs, selected = train["tf_indices"], labels["selected"]
        variants = {
            f"{PAPER} | BEACON": np.asarray(scores["BEACON"], dtype=float),
            f"{PAPER} | Target popularity": np.asarray(
                scores["Target popularity"], dtype=float
            ),
        }
        common = discovery.copy()
        sources = ["collectri", "string", "response"] + (
            ["binding"] if context == "k562" else []
        )
        for source in sources:
            for size in ("S", "L"):
                beacon, popularity, free = source_matrices(
                    args.root, context, source, size, tfs
                )
                label = f"{NAMES[source]} {size}"
                variants[f"{label} | BEACON"] = beacon
                variants[f"{label} | Target popularity"] = popularity
                common &= free
        mask = common[selected] & labels["tested"]
        for variant, matrix in variants.items():
            for k, i in enumerate(selected):
                eligible = mask[k]
                level = expression[eligible]
                support = labels["support"][k, eligible]
                values = matrix[i, eligible]
                row = rankings.endpoint_rows(
                    dict(
                        context=context,
                        assay="response",
                        tf=str(labels["tf_genes"][k]),
                        variant=variant,
                    ),
                    values,
                    level,
                    support,
                    labels["standardized_effects"][k, eligible]
                    if context == "rpe1"
                    else None,
                )
                row["h100"] = rankings.stratified(
                    values,
                    rankings.strata(level, rankings.BINS),
                    rankings.BINS,
                    support.astype(float),
                    2,
                )
                rows.append(row)
        if context == "k562":
            rows += rankings.binding_rows(
                bundle,
                train,
                common,
                labels,
                expression,
                {
                    name: (lambda i, m=matrix: m[i])
                    for name, matrix in variants.items()
                },
                dict(context=context),
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out / "per_tf.csv", index=False)
    summary, paired = summarize(
        frame, ["context", "assay", "variant"], f"{PAPER} | BEACON"
    )
    summary.to_csv(args.out / "summary.csv", index=False)
    paired.to_csv(args.out / "paired.csv", index=False)
    label_popularity_comparisons(frame).to_csv(
        args.out / "beacon_vs_label_popularity.csv", index=False
    )


if __name__ == "__main__":
    main()
