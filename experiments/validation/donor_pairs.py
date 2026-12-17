"""Primary endpoints with labels from each donor pair.

We include regulators with significant on-target knockdown in the full
analysis and statistics for all six donor pairs in the same condition.
"""

import argparse
from pathlib import Path

from beacon.data import Bundle
import numpy as np
import pandas as pd
from experiments.validation import rankings
from experiments.validation import primary_cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    bundle = Bundle(args.config)
    folder = args.root / "downloads/zhu_dann2026"
    data = np.load(folder / "de_stats_by_donor_pair.npz")
    table = pd.read_csv(folder / "DE_stats.suppl_table.csv", index_col=0)
    pairs = sorted({name.split("__")[0] for name in data.files})
    rows = []
    for context, conditions in primary_cells.PAIRING.items():
        train, scores, discovery, expression, _ = rankings.load(bundle, context)
        genes = train["genes"].astype(str)
        position = {g: r for r, g in enumerate(genes[train["tf_indices"]])}
        for name in conditions:
            present = None
            for pair in pairs:
                index = data[f"{pair}__index"].astype(str)
                found = {
                    i.split("_")[0]
                    for i in index
                    if i.endswith(f"_{name}")
                    and i.split("_")[0] in position
                    and bool(table.loc[i, "ontarget_significant"])
                }
                present = found if present is None else present & found
            names = np.array(sorted(present))
            selected = np.array([position[t] for t in names])
            for pair in pairs:
                index = list(data[f"{pair}__index"].astype(str))
                screen = {
                    g: j
                    for j, g in enumerate(data[f"{pair}__genes"].astype(str))
                }
                column = np.array([screen.get(g, -1) for g in genes])
                shared = column >= 0
                keep = [index.index(f"{t}_{name}") for t in names]
                p = np.full((len(keep), len(genes)), np.nan)
                p[:, shared] = data[f"{pair}__adj_p_value"][keep][
                    :, column[shared]
                ]
                tested = np.isfinite(p)
                rows += primary_cells.rows_for(
                    context,
                    dict(dataset=pair, condition=name, threshold=0.1),
                    scores,
                    discovery,
                    expression,
                    selected,
                    tested,
                    tested & (p < 0.1),
                    np.zeros_like(p),
                    names,
                )
            print(
                f"{context} {name}: {len(names)} regulators in all donor pairs",
                flush=True,
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.root / "donor_pairs_per_tf.csv", index=False)
    summary, paired = primary_cells.summarize(
        frame, "all six donor pairs", include_effect=False
    )
    summary.drop(columns=["effect_ratio", "effect_low", "effect_high"]).to_csv(
        args.root / "donor_pairs_summary.csv", index=False
    )
    paired[paired.endpoint != "h100_effect"].to_csv(
        args.root / "donor_pairs_paired.csv", index=False
    )


if __name__ == "__main__":
    main()
