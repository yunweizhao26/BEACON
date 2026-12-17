"""Compare 1, 5 or 20 sampled unlabeled pairs per known interaction."""

import argparse
import json
from pathlib import Path

from beacon.data import Bundle
from evaluation import seeds
from evaluation.metrics import pool_metrics
from evaluation.responses import CONTEXTS
import numpy as np
import pandas as pd
from experiments.validation import rankings

SEEDS = (42, 14, 100)
RATIOS = (1, 5, 20)
DATASETS = {1501: "hESC", 1605: "mDC", 1709: "mHSC-E", 1801: "mESC"}
COVERAGES = (0.2, 0.8)


def fixed(bundle, root):
    rows = []
    for dataset, name in DATASETS.items():
        for coverage in COVERAGES:
            for split in SEEDS:
                for ratio in RATIOS:
                    folders = [
                        root
                        / f"fixed/d{dataset}_c{coverage}_s{split}_r{ratio}/seed_{seed}"
                        for seed in SEEDS
                    ]
                    if not all((f / "record.json").exists() for f in folders):
                        continue
                    members = [np.load(f / "test.npz") for f in folders]
                    edges, labels = members[0]["edges"], members[0]["labels"]
                    for member in members[1:]:
                        if not (
                            np.array_equal(member["edges"], edges)
                            and np.array_equal(member["labels"], labels)
                        ):
                            raise ValueError(
                                "Seed fits score different test pairs"
                            )
                    scores = np.mean(
                        [m["scores"].astype(np.float64) for m in members],
                        axis=0,
                    )
                    record = json.loads(
                        (folders[0] / "record.json").read_text()
                    )
                    metrics = pool_metrics(labels, scores, edges)
                    row = dict(
                        context=name,
                        coverage=coverage,
                        split=split,
                        requested_ratio=ratio,
                        ratio=record["ratio"],
                        known=record["known_interactions"],
                        sampled_unlabeled=record["sampled_unlabeled"],
                        pooled_auprc=metrics["auprc_trapezoid"],
                        pooled_ap=metrics["average_precision"],
                        all_tf_ap=metrics["all_tf_ap"],
                        top100=metrics["top100_supported_fraction"],
                    )
                    if ratio == 5:
                        fits = seeds.experiments(
                            bundle,
                            "fixed_pools",
                            dataset=dataset,
                            split_seed=split,
                            coverage=coverage,
                            control="beacon",
                        )
                        paper = seeds.fit_arrays(bundle, fits, "predictions")
                        if not np.array_equal(paper["edges"], edges):
                            raise ValueError(
                                "Test pairs differ from the paper's pool"
                            )
                        row["max_abs_difference_from_paper"] = float(
                            np.abs(paper["beacon"] - scores).max()
                        )
                    rows.append(row)
    frame = pd.DataFrame(rows)
    summary = (
        frame
        .groupby(["context", "coverage", "requested_ratio"], sort=False)
        .agg(
            splits=("split", "size"),
            ratio=("ratio", "mean"),
            pooled_auprc=("pooled_auprc", "mean"),
            pooled_ap=("pooled_ap", "mean"),
            all_tf_ap=("all_tf_ap", "mean"),
            top100=("top100", "mean"),
            max_abs_difference_from_paper=(
                "max_abs_difference_from_paper",
                "max",
            ),
        )
        .reset_index()
    )
    return frame, summary


def external(bundle, root):
    rows = []
    for context in CONTEXTS:
        folders = {
            ratio: [
                root / f"external/{context}_r{ratio}/seed_{seed}"
                for seed in SEEDS
            ]
            for ratio in RATIOS
        }
        if not all(
            (f / "record.json").exists() for fs in folders.values() for f in fs
        ):
            continue
        train, scores, discovery, expression, labels = rankings.load(
            bundle, context
        )
        selected = labels["selected"]
        free = np.ones_like(discovery, dtype=bool)
        matrices = {}
        for ratio, members in folders.items():
            matrices[ratio] = np.mean(
                [np.load(f / "gp.npy").astype(np.float64) for f in members],
                axis=0,
            )
            with np.load(members[0] / "unlabeled_mask.npz") as stored:
                free &= stored["values"]
        difference = float(np.abs(matrices[5] - scores["BEACON"]).max())
        mask = discovery[selected] & labels["tested"] & free[selected]
        for ratio, matrix in matrices.items():
            agreement, _ = rankings.specificity(
                matrix, selected, mask, labels["support"]
            )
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
                        variant=f"ratio {ratio}",
                    ),
                    values,
                    level,
                    support,
                    labels["standardized_effects"][k, eligible]
                    if context == "rpe1"
                    else None,
                )
                bins = rankings.strata(level, rankings.BINS)
                row["h100"] = rankings.stratified(
                    values, bins, rankings.BINS, support.astype(float), 2
                )
                row["consensus_agreement"] = agreement
                row["max_abs_difference_from_paper"] = (
                    difference if ratio == 5 else np.nan
                )
                rows.append(row)
    frame = pd.DataFrame(rows)
    summary, paired = [], []
    for (context, variant), part in frame.groupby(
        ["context", "variant"], sort=False
    ):
        indices = rankings.boot_indices(len(part))
        ratio, low, high = rankings.ratio_interval(
            part.observed100.to_numpy(), part.expected100.to_numpy(), indices
        )
        hr, hl, hh = rankings.ratio_interval(
            part.h100.to_numpy(), part.prevalence.to_numpy(), indices
        )
        summary.append(
            dict(
                context=context,
                variant=variant,
                tfs=len(part),
                ap_over_chance=part.ap.mean() / part.chance.mean(),
                top100=part.top100.mean(),
                matched_ratio100=ratio,
                matched_low=low,
                matched_high=high,
                h100_over_prevalence=hr,
                h100_low=hl,
                h100_high=hh,
                consensus_agreement=part.consensus_agreement.iloc[0],
                max_abs_difference_from_paper=part.max_abs_difference_from_paper.max(),
            )
        )
    for other in ("ratio 1", "ratio 20"):
        part = rankings.summarize_pairs(
            frame[frame.variant.isin(["ratio 5", other])],
            "ratio 5",
            other,
            ("ap", "top100", "h100"),
            ["context", "assay"],
        )
        paired.append(
            part.rename(columns={other: "other"}).assign(compared=other)
        )
    return frame, pd.DataFrame(summary), pd.concat(paired, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--only", choices=("fixed", "external"))
    args = parser.parse_args()
    bundle = Bundle(args.config)
    fits = args.root / "fits"
    pd.set_option("display.width", 250, "display.max_columns", 30)
    if args.only != "external":
        frame, summary = fixed(bundle, fits)
        frame.to_csv(args.root / "fixed_per_split.csv", index=False)
        summary.to_csv(args.root / "fixed_summary.csv", index=False)
        print(summary.round(4).to_string(index=False))
    if args.only != "fixed":
        frame, summary, paired = external(bundle, fits)
        frame.to_csv(args.root / "external_per_tf.csv", index=False)
        summary.to_csv(args.root / "external_summary.csv", index=False)
        paired.to_csv(args.root / "external_paired.csv", index=False)
        print(summary.round(3).to_string(index=False))
        print(paired.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
