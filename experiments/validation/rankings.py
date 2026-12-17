"""Compare saved rankings with expression baselines, consensus rankings and alternative priors."""

import argparse
from pathlib import Path

from beacon.data import Bundle
from evaluation import seeds
from evaluation.matched import target_expression
from evaluation.metrics import binary_metrics
from evaluation.metrics import expected_random_ap
from evaluation.metrics import top_weights
from evaluation.responses import CONTEXTS
from evaluation.responses import label_bundle
from evaluation.responses import score_matrices
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.stats import spearmanr

KS = (10, 25, 50, 100, 200)
BINS = 50
RENAME = {
    "degree_logistic": "Degree baseline",
    "Degree logistic": "Degree baseline",
    "Prior target in-degree": "Target popularity",
    "target_control_detection": "Target detection",
    "expression_abs_correlation": "Expression correlation",
    "Learned logistic": "Logistic head",
}
EXPRESSION_METHODS = (
    "BEACON",
    "GNNLink",
    "RegGAIN",
    "Inferelator",
    "Degree baseline",
    "Target popularity",
    "Target expression",
    "Target detection",
    "Expression correlation",
)


def load(bundle, context):
    train, scores, discovery = score_matrices(bundle, context)
    genes, tfs = train["genes"], train["tf_indices"]
    scores = {RENAME.get(name, name): values for name, values in scores.items()}
    expression = target_expression(bundle, context, genes)
    scores["Target expression"] = np.broadcast_to(expression, discovery.shape)
    labels = label_bundle(bundle, context, genes, genes[tfs])
    return train, scores, discovery, expression, labels


def boot_indices(n, seed=42):
    return np.random.default_rng(seed).integers(n, size=(10000, n))


def interval(values, indices):
    low, high = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def ratio_interval(numerator, denominator, indices):
    boot = numerator[indices].mean(axis=1) / denominator[indices].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return float(numerator.mean() / denominator.mean()), float(low), float(high)


def strata(level, count):
    rank = np.argsort(np.argsort(level, kind="stable"), kind="stable")
    return rank * count // len(level)


def stratified(values, bins, count, outcome, quota, keep=None):
    total, used = 0.0, 0
    for b in range(count) if keep is None else keep:
        index = np.flatnonzero(bins == b)
        weights = top_weights(values[index], quota)
        total += len(index) * float(weights @ outcome[index]) / quota
        used += len(index)
    return total / used


def expression(bundle, out):
    rows = []
    for context in CONTEXTS:
        train, scores, discovery, expression, labels = load(bundle, context)
        mask = discovery[labels["selected"]] & labels["tested"]
        methods = [m for m in EXPRESSION_METHODS if m in scores]
        for i, tf in enumerate(labels["tf_genes"]):
            eligible = mask[i]
            level = expression[eligible]
            outcomes = {
                "response": labels["support"][i, eligible].astype(float)
            }
            if context == "rpe1":
                outcomes["abs_effect"] = np.abs(
                    labels["standardized_effects"][i, eligible]
                ).astype(float)
            for k in KS:
                count = min(k, BINS)
                bins = strata(level, count)
                thirds = np.array_split(np.arange(count), 3)
                for method in methods:
                    values = np.asarray(
                        scores[method][labels["selected"][i], eligible],
                        dtype=float,
                    )
                    for name, outcome in outcomes.items():
                        row = dict(
                            context=context,
                            tf=str(tf),
                            method=method,
                            k=k,
                            outcome=name,
                            h=stratified(
                                values, bins, count, outcome, k // count
                            ),
                            reference=float(outcome.mean()),
                        )
                        if k == 100:
                            for label, part in zip(
                                ("low", "mid", "high"), thirds
                            ):
                                row[f"h_{label}"] = stratified(
                                    values,
                                    bins,
                                    count,
                                    outcome,
                                    k // count,
                                    keep=part,
                                )
                                row[f"reference_{label}"] = float(
                                    outcome[np.isin(bins, part)].mean()
                                )
                        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "expression_per_tf.csv", index=False)
    summary, comparisons, thirds = [], [], []
    for (context, outcome, k), part in frame.groupby(
        ["context", "outcome", "k"], sort=False
    ):
        h = part.pivot(index="tf", columns="method", values="h")
        reference = part.pivot(index="tf", columns="method", values="reference")
        indices = boot_indices(len(h))
        for method in h.columns:
            ratio, low, high = ratio_interval(
                h[method].to_numpy(), reference[method].to_numpy(), indices
            )
            summary.append(
                dict(
                    context=context,
                    outcome=outcome,
                    k=k,
                    method=method,
                    tfs=len(h),
                    h=h[method].mean(),
                    reference=reference[method].mean(),
                    ratio=ratio,
                    ratio_low=low,
                    ratio_high=high,
                )
            )
            if method != "BEACON":
                delta = (h["BEACON"] - h[method]).to_numpy()
                mean, low, high = interval(delta, indices)
                comparisons.append(
                    dict(
                        context=context,
                        outcome=outcome,
                        k=k,
                        comparator=method,
                        beacon_minus_comparator=mean,
                        low=low,
                        high=high,
                        beacon_higher=int((delta > 0).sum()),
                        comparator_higher=int((delta < 0).sum()),
                        tfs=len(delta),
                    )
                )
        if k == 100:
            for label in ("low", "mid", "high"):
                ht = part.pivot(
                    index="tf", columns="method", values=f"h_{label}"
                )
                rt = part.pivot(
                    index="tf", columns="method", values=f"reference_{label}"
                )
                for method in ht.columns:
                    ratio, low, high = ratio_interval(
                        ht[method].to_numpy(), rt[method].to_numpy(), indices
                    )
                    row = dict(
                        context=context,
                        outcome=outcome,
                        third=label,
                        method=method,
                        h=ht[method].mean(),
                        reference=rt[method].mean(),
                        ratio=ratio,
                        ratio_low=low,
                        ratio_high=high,
                    )
                    if method != "BEACON":
                        mean, low, high = interval(
                            (ht["BEACON"] - ht[method]).to_numpy(), indices
                        )
                        row.update(
                            beacon_minus=mean, diff_low=low, diff_high=high
                        )
                    thirds.append(row)
    pd.DataFrame(summary).to_csv(out / "expression_summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "expression_paired.csv", index=False)
    pd.DataFrame(thirds).to_csv(out / "expression_thirds.csv", index=False)


def consensus_scores(matrix, rows, pool):
    """Leave-one-out consensus for each row in `rows`, summed over `pool`."""
    ranks = {i: rankdata(matrix[i]) for i in set(rows) | set(pool)}
    total = np.sum([ranks[i] for i in pool], axis=0)
    members = set(pool)
    return {i: total - ranks[i] if i in members else total for i in rows}, ranks


def matched_parts(values, level, support, k=100):
    rank = np.argsort(np.argsort(level, kind="stable"), kind="stable")
    bins = rank * BINS // len(level)
    rate = np.bincount(bins, support, BINS) / np.maximum(
        np.bincount(bins, minlength=BINS), 1
    )
    weights = top_weights(values, k)
    return float(weights @ support / k), float(weights @ rate[bins] / k)


def endpoint_rows(key, values, level, support, effects=None):
    y = support.astype(int)
    metrics = binary_metrics(y, values)
    observed, expected = matched_parts(values, level, support.astype(float))
    row = dict(
        key,
        ap=metrics["average_precision"],
        chance=float(expected_random_ap(len(y), y.sum())) if y.any() else 0.0,
        prevalence=metrics["prevalence"],
        observed100=observed,
        expected100=expected,
        **{f"top{k}": metrics[f"top{k}_supported_fraction"] for k in KS},
    )
    if effects is not None:
        row["abs_effect100"] = float(
            top_weights(values, 100) @ np.abs(effects)
        ) / (100)
    return row


def summarize_pairs(frame, left, right, columns, group):
    """Paired difference `left` minus `right` of each column within `group`."""
    rows = []
    columns = [c for c in columns if c in frame.columns]
    for key, part in frame.groupby(group, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        wide = part.pivot(index="tf", columns="variant", values=list(columns))
        indices = boot_indices(len(wide))
        for column in columns:
            if column not in wide or wide[column].isna().all().all():
                continue
            a, b = wide[column][left].to_numpy(), wide[column][right].to_numpy()
            mean, low, high = interval(a - b, indices)
            rows.append(
                dict(
                    zip(group, key),
                    endpoint=column,
                    tfs=len(a),
                    **{left: a.mean(), right: b.mean()},
                    difference=mean,
                    low=low,
                    high=high,
                    left_higher=int((a > b).sum()),
                    right_higher=int((a < b).sum()),
                )
            )
        if {"observed100", "expected100"} <= set(columns):
            for variant in (left, right):
                ratio, low, high = ratio_interval(
                    wide["observed100"][variant].to_numpy(),
                    wide["expected100"][variant].to_numpy(),
                    indices,
                )
                rows.append(
                    dict(
                        zip(group, key),
                        endpoint=f"matched_ratio100_{variant}",
                        tfs=len(wide),
                        difference=ratio,
                        low=low,
                        high=high,
                    )
                )
            if "chance" in columns:
                for variant in (left, right):
                    rows.append(
                        dict(
                            zip(group, key),
                            endpoint=f"ap_over_chance_{variant}",
                            tfs=len(wide),
                            difference=float(
                                wide["ap"][variant].mean()
                                / wide["chance"][variant].mean()
                            ),
                        )
                    )
    return pd.DataFrame(rows)


ENDPOINTS = (
    "ap",
    "chance",
    "top10",
    "top25",
    "top50",
    "top100",
    "top200",
    "observed100",
    "expected100",
    "abs_effect100",
)


def binding_rows(bundle, train, discovery, labels, expression, variants, key):
    """K562 promoter-binding and joint-support rows for each score variant."""
    data = bundle.arrays(bundle.manifest["prepared"]["binding"])
    genes, tfs = train["genes"], train["tf_indices"]
    lookup = {str(g): i for i, g in enumerate(labels["tf_genes"])}
    rows = []
    for i in np.flatnonzero(data["assayed"]):
        tf = str(genes[tfs[i]])
        allowed = discovery[i] & data["annotated"]
        outcomes = [("binding", allowed, data["primary"][i])]
        if tf in lookup:
            j = lookup[tf]
            outcomes.append((
                "joint",
                allowed & labels["tested"][j],
                data["primary"][i] & labels["support"][j],
            ))
        for assay, eligible, support in outcomes:
            for variant, getter in variants.items():
                values = getter(i)
                if values is None:
                    continue
                rows.append(
                    endpoint_rows(
                        dict(key, assay=assay, tf=tf, variant=variant),
                        np.asarray(values[eligible], dtype=float),
                        expression[eligible],
                        support[eligible],
                    )
                )
    return rows


def consensus(bundle, out):
    rows = []
    for context in CONTEXTS:
        train, scores, discovery, expression, labels = load(bundle, context)
        selected = labels["selected"]
        mask = discovery[selected] & labels["tested"]
        everyone = list(range(len(train["tf_indices"])))
        for method in ("BEACON", "GNNLink"):
            matrix = np.asarray(scores[method], dtype=float)
            evaluated, _ = consensus_scores(
                matrix, list(selected), list(selected)
            )
            candidates, _ = consensus_scores(matrix, everyone, everyone)
            for k, i in enumerate(selected):
                eligible = mask[k]
                effects = (
                    labels["standardized_effects"][k, eligible]
                    if context == "rpe1"
                    else None
                )
                for variant, values in (
                    ("full", matrix[i]),
                    ("consensus", evaluated[i]),
                    ("consensus_all_candidates", candidates[i]),
                ):
                    rows.append(
                        endpoint_rows(
                            dict(
                                context=context,
                                method=method,
                                assay="response",
                                tf=str(labels["tf_genes"][k]),
                                variant=variant,
                            ),
                            values[eligible],
                            expression[eligible],
                            labels["support"][k, eligible],
                            effects,
                        )
                    )
            if context == "k562":
                rows += binding_rows(
                    bundle,
                    train,
                    discovery,
                    labels,
                    expression,
                    {
                        "full": lambda i, m=matrix: m[i],
                        "consensus_all_candidates": lambda i, c=candidates: c[
                            i
                        ],
                    },
                    dict(context=context, method=method),
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "consensus_per_tf.csv", index=False)
    group = ["context", "method", "assay"]
    response = frame[frame.assay == "response"]
    parts = [
        summarize_pairs(
            response[response.variant.isin(["full", "consensus"])],
            "full",
            "consensus",
            ENDPOINTS,
            group,
        ).assign(consensus_pool="evaluated regulators"),
        summarize_pairs(
            frame[frame.variant.isin(["full", "consensus_all_candidates"])],
            "full",
            "consensus_all_candidates",
            ENDPOINTS,
            group,
        ).assign(consensus_pool="all candidate regulators"),
    ]
    pd.concat(parts, ignore_index=True).to_csv(
        out / "full_vs_consensus.csv", index=False
    )


def logistic(bundle, out):
    rows = []
    for context in ("k562", "tcell_resting", "tcell_stimulated"):
        train, scores, discovery, expression, labels = load(bundle, context)
        selected = labels["selected"]
        mask = discovery[selected] & labels["tested"]
        heads = {"gp": scores["BEACON"], "logistic": scores["Logistic head"]}
        for k, i in enumerate(selected):
            eligible = mask[k]
            level = expression[eligible]
            support = labels["support"][k, eligible]
            bins = strata(level, BINS)
            for variant, matrix in heads.items():
                values = np.asarray(matrix[i, eligible], dtype=float)
                row = endpoint_rows(
                    dict(
                        context=context,
                        assay="response",
                        tf=str(labels["tf_genes"][k]),
                        variant=variant,
                    ),
                    values,
                    level,
                    support,
                )
                row["h100"] = stratified(
                    values, bins, BINS, support.astype(float), 2
                )
                rows.append(row)
        if context == "k562":
            rows += binding_rows(
                bundle,
                train,
                discovery,
                labels,
                expression,
                {
                    name: (lambda i, m=matrix: np.asarray(m[i], dtype=float))
                    for name, matrix in heads.items()
                },
                dict(context=context),
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "logistic_per_tf.csv", index=False)
    summarize_pairs(
        frame, "gp", "logistic", (*ENDPOINTS, "h100"), ["context", "assay"]
    ).to_csv(out / "logistic_gp_vs_logistic.csv", index=False)


def specificity(matrix, selected, mask, support):
    ranks = np.vstack([rankdata(matrix[i]) for i in selected])
    total, others = ranks.sum(axis=0), len(selected) - 1
    agreement, residual = [], []
    for k in range(len(selected)):
        consensus = total - ranks[k]
        agreement.append(spearmanr(ranks[k][mask[k]], consensus[mask[k]])[0])
        y = support[k, mask[k]]
        if y.any():
            residual.append(
                binary_metrics(
                    y.astype(int), (others * ranks[k] - consensus)[mask[k]]
                )["average_precision"]
            )
    return float(np.median(agreement)), float(np.mean(residual))


def priors(bundle, out):
    rows, summary = [], []
    temporal = bundle.manifest["temporal"]["settings"]
    for context in CONTEXTS:
        train, scores, discovery, expression, labels = load(bundle, context)
        selected, tfs = labels["selected"], train["tf_indices"]
        priors = {
            "DoRothEA A/B (paper)": dict(
                train=train["train"],
                discovery=discovery,
                scores={
                    "BEACON": scores["BEACON"],
                    "GNNLink": scores["GNNLink"],
                    "Degree baseline": scores["Degree baseline"],
                },
            )
        }
        for entry in temporal:
            if entry["context"] != context:
                continue
            other = bundle.arrays(entry["training"])
            for key in ("genes", "tf_indices"):
                if not np.array_equal(other[key], train[key]):
                    raise ValueError(f"Temporal axes differ: {key}")
            priors[f"CollecTRI to {entry['cutoff']}"] = dict(
                train=other["train"],
                discovery=bundle.array(entry["discovery"]),
                scores={
                    "BEACON": seeds.stored(bundle, entry["scores"]["beacon"]),
                    "GNNLink": seeds.stored(bundle, entry["scores"]["gnnlink"]),
                    "Degree baseline": seeds.stored(
                        bundle, entry["scores"]["degree_logistic"]
                    ),
                },
            )
        common = np.logical_and.reduce([
            p["discovery"] for p in priors.values()
        ])
        mask = common[selected] & labels["tested"]
        positives = np.array([
            labels["support"][k, mask[k]].sum() for k in range(len(selected))
        ])
        chance = np.array([
            float(expected_random_ap(mask[k].sum(), positives[k]))
            if positives[k]
            else 0.0
            for k in range(len(selected))
        ])
        for prior, item in priors.items():
            positive = item["train"] == 1
            own = positive[tfs].sum(axis=1)
            for method, matrix in item["scores"].items():
                matrix = np.asarray(matrix, dtype=float)
                agreement, residual = specificity(
                    matrix, selected, mask, labels["support"]
                )
                eligible_chance = chance[positives > 0].mean()
                summary.append(
                    dict(
                        context=context,
                        prior=prior,
                        method=method,
                        known_interactions=int(positive.sum()),
                        regulators_with_known=int((own > 0).sum()),
                        known_per_candidate_regulator=float(
                            own.sum() / len(tfs)
                        ),
                        known_per_evaluated_regulator=float(
                            own[selected].mean()
                        ),
                        evaluated_pairs=int(mask.sum()),
                        consensus_agreement=agreement,
                        residual_ap_over_chance=residual / eligible_chance,
                    )
                )
                for k, i in enumerate(selected):
                    eligible = mask[k]
                    level = expression[eligible]
                    support = labels["support"][k, eligible]
                    values = matrix[i, eligible]
                    row = endpoint_rows(
                        dict(
                            context=context,
                            prior=prior,
                            method=method,
                            tf=str(labels["tf_genes"][k]),
                        ),
                        values,
                        level,
                        support,
                        labels["standardized_effects"][k, eligible]
                        if context == "rpe1"
                        else None,
                    )
                    row["h100"] = stratified(
                        values,
                        strata(level, BINS),
                        BINS,
                        support.astype(float),
                        2,
                    )
                    rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "prior_per_tf.csv", index=False)
    result = []
    for (context, prior, method), part in frame.groupby(
        ["context", "prior", "method"], sort=False
    ):
        indices = boot_indices(len(part))
        ratio, low, high = ratio_interval(
            part.observed100.to_numpy(), part.expected100.to_numpy(), indices
        )
        hr, hl, hh = ratio_interval(
            part.h100.to_numpy(), part.prevalence.to_numpy(), indices
        )
        result.append(
            dict(
                context=context,
                prior=prior,
                method=method,
                tfs=len(part),
                ap=part.ap.mean(),
                ap_over_chance=part.ap.mean() / part.chance.mean(),
                top100=part.top100.mean(),
                prevalence=part.prevalence.mean(),
                matched_ratio100=ratio,
                matched_low=low,
                matched_high=high,
                h100=part.h100.mean(),
                h100_over_prevalence=hr,
                h100_low=hl,
                h100_high=hh,
                abs_effect100=part.abs_effect100.mean()
                if "abs_effect100" in part
                else np.nan,
            )
        )
    merged = pd.DataFrame(result).merge(
        pd.DataFrame(summary), on=["context", "prior", "method"]
    )
    merged.to_csv(out / "priors.csv", index=False)
    paired = []
    for (context, method), part in frame.groupby(
        ["context", "method"], sort=False
    ):
        base = "DoRothEA A/B (paper)"
        for column in ("ap", "top100", "h100"):
            wide = part.pivot(index="tf", columns="prior", values=column)
            indices = boot_indices(len(wide))
            for prior in wide.columns:
                if prior == base:
                    continue
                mean, low, high = interval(
                    (wide[prior] - wide[base]).to_numpy(), indices
                )
                paired.append(
                    dict(
                        context=context,
                        method=method,
                        endpoint=column,
                        prior=prior,
                        prior_minus_paper_prior=mean,
                        low=low,
                        high=high,
                    )
                )
    pd.DataFrame(paired).to_csv(out / "prior_paired.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["expression", "consensus", "logistic", "priors"],
        default=["expression", "consensus", "logistic", "priors"],
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bundle = Bundle(args.config)
    import resource
    import time

    for name in args.only:
        start = time.perf_counter()
        {
            "expression": expression,
            "consensus": consensus,
            "logistic": logistic,
            "priors": priors,
        }[name](bundle, args.out)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        print(
            f"{name} done: {time.perf_counter() - start:.0f} s wall,"
            f" {usage.ru_utime + usage.ru_stime:.0f} s CPU,"
            f" {usage.ru_maxrss / 1024:.0f} MiB peak RSS",
            flush=True,
        )


if __name__ == "__main__":
    main()
