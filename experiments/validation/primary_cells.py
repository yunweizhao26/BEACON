"""Saved T-cell rankings against further primary-cell perturbation data.

The analysis uses the fitted models without retraining.
"""

import argparse
from pathlib import Path
import resource
import time

from beacon.data import Bundle
import numpy as np
import pandas as pd
from experiments.validation import rankings

METHODS = (
    "BEACON",
    "GNNLink",
    "RegGAIN",
    "Degree baseline",
    "Target popularity",
    "Target expression",
)
CONSENSUS = "BEACON consensus"
PAIRING = {
    "tcell_resting": ("Rest",),
    "tcell_stimulated": ("Stim8hr", "Stim48hr"),
}
ENDPOINTS = ("ap", "top100", "h100", "h100_effect")


def rows_for(
    context,
    key,
    scores,
    discovery,
    expression,
    selected,
    tested,
    support,
    effect,
    names,
):
    """Per-regulator endpoints of every method for one label set."""
    matrix = np.asarray(scores["BEACON"], dtype=float)
    consensus, _ = rankings.consensus_scores(
        matrix, list(selected), list(selected)
    )
    rows = []
    for k, i in enumerate(selected):
        eligible = discovery[i] & tested[k]
        if eligible.sum() < 200:
            raise ValueError(f"Too few evaluated genes for {names[k]}")
        level = expression[eligible]
        y = support[k, eligible]
        size = np.abs(effect[k, eligible]).astype(float)
        if not np.isfinite(size).all():
            raise ValueError(f"Nonfinite effect for {names[k]}")
        bins = rankings.strata(level, rankings.BINS)
        for method in (*METHODS, CONSENSUS):
            values = np.asarray(
                consensus[i][eligible]
                if method == CONSENSUS
                else scores[method][i, eligible],
                dtype=float,
            )
            row = rankings.endpoint_rows(
                dict(key, context=context, tf=str(names[k]), variant=method),
                values,
                level,
                y,
            )
            row["h100"] = rankings.stratified(
                values, bins, rankings.BINS, y.astype(float), 2
            )
            row["h100_effect"] = rankings.stratified(
                values, bins, rankings.BINS, size, 2
            )
            row["effect_reference"] = float(size.mean())
            row["evaluated_genes"] = int(eligible.sum())
            row["supported_genes"] = int(y.sum())
            rows.append(row)
    return rows


def screen(bundle, root, loaded):
    data = np.load(
        root / "downloads/zhu_dann2026/de_stats_candidate_regulators.npz"
    )
    table = pd.read_csv(
        root / "downloads/zhu_dann2026/DE_stats.suppl_table.csv", index_col=0
    )
    screen_genes = {g: j for j, g in enumerate(data["gene_index"].astype(str))}
    target, condition = (
        data["target"].astype(str),
        data["condition"].astype(str),
    )
    adjusted, zscore = data["adj_p_value"], data["zscore"]
    rows = []
    for context, conditions in PAIRING.items():
        train, scores, discovery, expression, _ = loaded[context]
        genes = train["genes"].astype(str)
        position = {g: r for r, g in enumerate(genes[train["tf_indices"]])}
        column = np.array([screen_genes.get(g, -1) for g in genes])
        shared = column >= 0
        for name in conditions:
            keep = [
                r
                for r in np.flatnonzero(condition == name)
                if target[r] in position
                and bool(
                    table.loc[f"{target[r]}_{name}", "ontarget_significant"]
                )
            ]
            selected = np.array([position[target[r]] for r in keep])
            p = np.full((len(keep), len(genes)), np.nan)
            z = np.zeros((len(keep), len(genes)))
            p[:, shared] = adjusted[keep][:, column[shared]]
            z[:, shared] = zscore[keep][:, column[shared]]
            tested = np.isfinite(p)
            z[~tested | ~np.isfinite(z)] = 0.0
            info = table.loc[[f"{target[r]}_{name}" for r in keep]]
            flags = dict(
                downstream10=(info.n_downstream >= 10).to_numpy(),
                clean=(
                    ~info.neighboring_gene_KD
                    & ~info.distal_offtarget_flag
                    & ~info.single_guide_estimate
                ).to_numpy(),
            )
            for threshold in (0.1, 0.05):
                part = rows_for(
                    context,
                    dict(
                        dataset="CRISPRi screen",
                        condition=name,
                        threshold=threshold,
                    ),
                    scores,
                    discovery,
                    expression,
                    selected,
                    tested,
                    tested & (p < threshold),
                    z,
                    target[keep],
                )
                lookup = {t: k for k, t in enumerate(target[keep])}
                for row in part:
                    k = lookup[row["tf"]]
                    row.update({
                        flag: bool(values[k]) for flag, values in flags.items()
                    })
                rows += part
            print(f"{context} {name}: {len(keep)} regulators", flush=True)
    return rows


def knockouts(bundle, root, loaded):
    table = pd.read_csv(
        root
        / "downloads/freimer2022/extracted/Supplementary_Data_1_RNA_Seq_results.csv"
    )
    table["ko"] = table["sample"].str.replace(" KO", "", regex=False)
    rows = []
    for context in PAIRING:
        train, scores, discovery, expression, _ = loaded[context]
        genes = train["genes"].astype(str)
        symbols = train["symbols"].astype(str)
        tfs = train["tf_indices"]
        position = {s: r for r, s in enumerate(symbols[tfs])}
        column = {g: j for j, g in enumerate(genes)}
        names = [k for k in sorted(table.ko.unique()) if k in position]
        selected = np.array([position[k] for k in names])
        p = np.full((len(names), len(genes)), np.nan)
        t = np.zeros((len(names), len(genes)))
        for k, name in enumerate(names):
            part = table[(table.ko == name) & table.ens_id.isin(column)]
            part = part.drop_duplicates("ens_id")
            index = part.ens_id.map(column).to_numpy()
            p[k, index] = part["adj.P.Val"].to_numpy()
            t[k, index] = part["t"].to_numpy()
        tested = np.isfinite(p)
        part = rows_for(
            context,
            dict(
                dataset="Arrayed knockouts",
                condition="knockout",
                threshold=0.05,
            ),
            scores,
            discovery,
            expression,
            selected,
            tested,
            tested & (p < 0.05),
            t,
            np.array(names),
        )
        for row in part:
            row.update(downstream10=True, clean=True)
        rows += part
        print(
            f"{context} knockouts: {len(names)} regulators {names}", flush=True
        )
    return rows


def summarize(frame, label, *, include_effect=True):
    group = ["dataset", "context", "condition", "threshold"]
    summary, paired = [], []
    for key, part in frame.groupby(group, sort=False):
        for method, sub in part.groupby("variant", sort=False):
            indices = rankings.boot_indices(len(sub))
            ratio, low, high = rankings.ratio_interval(
                sub.observed100.to_numpy(), sub.expected100.to_numpy(), indices
            )
            hr, hl, hh = rankings.ratio_interval(
                sub.h100.to_numpy(), sub.prevalence.to_numpy(), indices
            )
            # The donor-pair screen provides adjusted p-values only.
            er = el = eh = np.nan
            if include_effect:
                er, el, eh = rankings.ratio_interval(
                    sub.h100_effect.to_numpy(),
                    sub.effect_reference.to_numpy(),
                    indices,
                )
            summary.append(
                dict(
                    zip(group, key),
                    regulators=label,
                    method=method,
                    tfs=len(sub),
                    tfs_with_support=int((sub.supported_genes > 0).sum()),
                    prevalence=sub.prevalence.mean(),
                    ap_over_chance=sub.ap.mean() / sub.chance.mean(),
                    top100=sub.top100.mean(),
                    matched_ratio100=ratio,
                    matched_low=low,
                    matched_high=high,
                    h100_over_prevalence=hr,
                    h100_low=hl,
                    h100_high=hh,
                    effect_ratio=er,
                    effect_low=el,
                    effect_high=eh,
                )
            )
        for other in (*METHODS[1:], CONSENSUS):
            pairs = rankings.summarize_pairs(
                part[part.variant.isin(["BEACON", other])],
                "BEACON",
                other,
                ENDPOINTS,
                group,
            )
            paired.append(
                pairs.rename(columns={other: "other"}).assign(
                    comparator=other, regulators=label
                )
            )
    return pd.DataFrame(summary), pd.concat(paired, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    bundle = Bundle(args.config)
    loaded = {context: rankings.load(bundle, context) for context in PAIRING}
    frame = pd.DataFrame(
        screen(bundle, args.root, loaded) + knockouts(bundle, args.root, loaded)
    )
    frame.to_csv(args.root / "per_tf.csv", index=False)
    summaries, pairs = [], []
    for label, subset in (
        ("significant knockdown", frame),
        ("at least 10 downstream genes", frame[frame.downstream10]),
        ("no off-target flag, several guides", frame[frame.clean]),
    ):
        if label != "significant knockdown":
            subset = subset[
                (subset.dataset == "CRISPRi screen") & (subset.threshold == 0.1)
            ]
        summary, paired = summarize(subset, label)
        summaries.append(summary)
        pairs.append(paired)
    pd.concat(summaries, ignore_index=True).to_csv(
        args.root / "summary.csv", index=False
    )
    pd.concat(pairs, ignore_index=True).to_csv(
        args.root / "paired.csv", index=False
    )
    usage = resource.getrusage(resource.RUSAGE_SELF)
    print(
        f"wall {time.perf_counter() - started:.0f}s cpu {usage.ru_utime + usage.ru_stime:.0f}s"
        f" peak_rss {usage.ru_maxrss / 1024:.0f}MB"
    )


if __name__ == "__main__":
    main()
