"""Four scoring heads on one encoder, external endpoints."""

import argparse
from pathlib import Path

from beacon.data import Bundle
from evaluation.responses import CONTEXTS
import numpy as np
import pandas as pd
from experiments.validation import rankings

HEADS = ("gp", "decoder", "logistic_concat", "logistic_interaction")
SEEDS = (42, 14, 100)


def head_scores(folder, context):
    return {
        head: np.mean(
            [
                np.load(
                    folder / context / f"seed_{seed}" / f"{head}.npy"
                ).astype(np.float64)
                for seed in SEEDS
            ],
            axis=0,
        )
        for head in HEADS
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bundle = Bundle(args.config)
    rows, agreement = [], []
    for context in CONTEXTS:
        train, scores, discovery, expression, labels = rankings.load(
            bundle, context
        )
        heads = head_scores(args.fits, context)
        if not np.allclose(heads["gp"], scores["BEACON"], atol=1e-7):
            raise ValueError(f"Refitted GP differs from the bundle: {context}")
        selected = labels["selected"]
        mask = discovery[selected] & labels["tested"]
        for head, matrix in heads.items():
            value, residual = rankings.specificity(
                matrix, selected, mask, labels["support"]
            )
            agreement.append(
                dict(context=context, head=head, consensus_agreement=value)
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
                        variant=head,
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
                if context == "rpe1":
                    row["h100_effect"] = rankings.stratified(
                        values,
                        bins,
                        rankings.BINS,
                        np.abs(
                            labels["standardized_effects"][k, eligible]
                        ).astype(float),
                        2,
                    )
                rows.append(row)
        if context == "k562":
            rows += rankings.binding_rows(
                bundle,
                train,
                discovery,
                labels,
                expression,
                {
                    head: (lambda i, m=matrix: m[i])
                    for head, matrix in heads.items()
                },
                dict(context=context),
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out / "per_tf.csv", index=False)
    pd.DataFrame(agreement).to_csv(args.out / "agreement.csv", index=False)
    columns = (*rankings.ENDPOINTS, "h100", "h100_effect")
    parts = []
    for head in HEADS[1:]:
        part = rankings.summarize_pairs(
            frame[frame.variant.isin(["gp", head])],
            "gp",
            head,
            columns,
            ["context", "assay"],
        )
        part = part.rename(columns={head: "other"}).assign(head=head)
        parts.append(part)
    pd.concat(parts, ignore_index=True).to_csv(
        args.out / "gp_vs_heads.csv", index=False
    )
    summary = []
    for (context, assay, head), part in frame.groupby(
        ["context", "assay", "variant"], sort=False
    ):
        indices = rankings.boot_indices(len(part))
        ratio, low, high = rankings.ratio_interval(
            part.observed100.to_numpy(), part.expected100.to_numpy(), indices
        )
        row = dict(
            context=context,
            assay=assay,
            head=head,
            tfs=len(part),
            ap=part.ap.mean(),
            ap_over_chance=part.ap.mean() / part.chance.mean(),
            top10=part.top10.mean(),
            top100=part.top100.mean(),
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
        summary.append(row)
    pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
