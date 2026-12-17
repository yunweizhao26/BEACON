"""Write the LaTeX bodies of Supplementary Tables S21 to S26 from the result tables."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONTEXTS = {
    "k562": "K562",
    "tcell_resting": "Resting T cells",
    "tcell_stimulated": "Re-stimulated T cells",
    "rpe1": "RPE1",
}
METHODS = (
    "BEACON",
    "RegGAIN",
    "GNNLink",
    "Inferelator",
    "Degree baseline",
    "Target popularity",
    "Expression correlation",
    "Target expression",
    "Target detection",
)
METHOD_LABELS = {"Inferelator": "Inferelator 3.0"}
UP, DOWN = r"$^{\uparrow}$", r"$^{\downarrow}$"


def sign(low, high):
    return 1 if low > 0 else (-1 if high < 0 else 0)


def mark(direction):
    return UP if direction > 0 else (DOWN if direction < 0 else "")


def num(value, digits=2):
    return "--" if pd.isna(value) else f"{value:.{digits}f}"


def interval(value, low, high, digits=2):
    if pd.isna(value):
        return "--"

    def formatted(x):
        text = f"{x:.{digits}f}"
        if float(text) == 0:
            return text.lstrip("-")
        return text.replace("-", "$-$")

    return f"{formatted(value)} [{formatted(low)}, {formatted(high)}]"


def bold_best(cells, values):
    """Bold every cell whose printed value equals the column maximum."""
    shown = [None if pd.isna(v) else round(float(v), 6) for v in values]
    finite = [v for v in shown if v is not None]
    if not finite:
        return cells
    best = max(finite)
    return [
        rf"\textbf{{{cell}}}" if value is not None and value == best else cell
        for cell, value in zip(cells, shown)
    ]


def block(title, columns):
    return rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\textit{{{title}}}}} \\"


def rows_to_tex(rows):
    return "\n".join(" & ".join(row) + r" \\" for row in rows)


def write(path, text):
    path.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {path.name}")


def table_s21(root, out):
    summary = pd.read_csv(root / "rankings/expression_summary.csv")
    paired = pd.read_csv(root / "rankings/expression_paired.csv")
    ks = (10, 25, 50, 100, 200)
    body = []
    blocks = [(c, "response") for c in CONTEXTS] + [("rpe1", "abs_effect")]
    for context, outcome in blocks:
        part = summary[
            (summary.context == context) & (summary.outcome == outcome)
        ]
        pairs = paired[
            (paired.context == context) & (paired.outcome == outcome)
        ]
        tfs = int(part.tfs.iloc[0])
        label = (
            f"{CONTEXTS[context]}, mean absolute effect of the selected genes, {tfs} regulators"
            if outcome == "abs_effect"
            else f"{CONTEXTS[context]}, response-supported fraction, {tfs} regulators"
        )
        body.append(r"\midrule")
        body.append(block(label, 6))
        methods = [m for m in METHODS if m in set(part.method)]
        columns = []
        for k in ks:
            at = part[part.k == k].set_index("method")
            cells, values = [], []
            for method in methods:
                row = at.loc[method]
                cell = interval(row.ratio, row.ratio_low, row.ratio_high)
                if method != "BEACON":
                    pair = pairs[
                        (pairs.k == k) & (pairs.comparator == method)
                    ].iloc[0]
                    cell += mark(-sign(pair.low, pair.high))
                cells.append(cell)
                values.append(round(row.ratio, 2))
            columns.append(bold_best(cells, values))
        for i, method in enumerate(methods):
            body.append(
                " & ".join(
                    [METHOD_LABELS.get(method, method)]
                    + [c[i] for c in columns]
                )
                + r" \\"
            )
    write(out / "s21_shared_weights.tex", "\n".join(body))


def table_s22(root, out):
    frame = pd.read_csv(root / "rankings/full_vs_consensus.csv")
    frame = frame[frame.method == "BEACON"]
    names = {
        "ap": "AP",
        "top10": "Top 10",
        "top25": "Top 25",
        "top50": "Top 50",
        "top100": "Top 100",
        "top200": "Top 200",
        "abs_effect100": "Mean absolute effect, top 100",
    }
    body = []

    def add(title, part, consensus_column):
        body.append(r"\midrule")
        body.append(block(title, 4))
        part = part.set_index("endpoint")
        for endpoint, label in names.items():
            if endpoint not in part.index:
                continue
            row = part.loc[endpoint]
            full, consensus = row.full, row[consensus_column]
            if pd.isna(full):
                continue
            digits = 4 if max(full, consensus) < 0.1 else 3
            cells = [f"{full:.{digits}f}", f"{consensus:.{digits}f}"]
            cells = bold_best(
                cells, [round(full, digits), round(consensus, digits)]
            )
            difference = interval(row.difference, row.low, row.high, digits)
            difference += mark(sign(row.low, row.high))
            body.append(" & ".join([label, *cells, difference]) + r" \\")

    for context, name in CONTEXTS.items():
        part = frame[
            (frame.context == context)
            & (frame.assay == "response")
            & (frame.consensus_pool == "evaluated regulators")
        ]
        add(
            f"{name}, perturbation response, {int(part.tfs.iloc[0])} regulators",
            part,
            "consensus",
        )
    for assay, label in (
        ("binding", "promoter binding"),
        ("joint", "joint support"),
    ):
        part = frame[(frame.context == "k562") & (frame.assay == assay)]
        add(
            f"K562, {label}, {int(part.tfs.iloc[0])} regulators",
            part,
            "consensus_all_candidates",
        )
    primary = pd.read_csv(root / "primary_cells/paired.csv")
    primary = primary[
        (primary.comparator == "BEACON consensus")
        & (primary.regulators == "significant knockdown")
    ]
    analyses = (
        (
            "CRISPRi screen",
            "Rest",
            0.1,
            "tcell_resting",
            "Primary T-cell screen, resting cells",
        ),
        (
            "CRISPRi screen",
            "Stim8hr",
            0.1,
            "tcell_stimulated",
            "Primary T-cell screen, 8 h after stimulation",
        ),
        (
            "CRISPRi screen",
            "Stim48hr",
            0.1,
            "tcell_stimulated",
            "Primary T-cell screen, 48 h after stimulation",
        ),
        (
            "Arrayed knockouts",
            "knockout",
            0.05,
            "tcell_resting",
            "Primary T-cell knockouts, resting ranking",
        ),
        (
            "Arrayed knockouts",
            "knockout",
            0.05,
            "tcell_stimulated",
            "Primary T-cell knockouts, re-stimulated ranking",
        ),
    )
    labels = {
        "ap": "AP",
        "top100": "Top 100",
        "h100": "Shared-weight fraction, $K=100$",
    }
    for dataset, condition, threshold, context, title in analyses:
        part = primary[
            (primary.dataset == dataset)
            & (primary.condition == condition)
            & (primary.threshold == threshold)
            & (primary.context == context)
        ].set_index("endpoint")
        body.append(r"\midrule")
        body.append(block(f"{title}, {int(part.tfs.iloc[0])} regulators", 4))
        for endpoint, label in labels.items():
            row = part.loc[endpoint]
            digits = 4 if max(row.BEACON, row.other) < 0.1 else 3
            cells = bold_best(
                [f"{row.BEACON:.{digits}f}", f"{row.other:.{digits}f}"],
                [round(row.BEACON, digits), round(row.other, digits)],
            )
            difference = interval(row.difference, row.low, row.high, digits)
            difference += mark(sign(row.low, row.high))
            body.append(" & ".join([label, *cells, difference]) + r" \\")
    write(out / "s22_full_vs_consensus.tex", "\n".join(body))


def table_s23(root, out):
    # The GP response column repeats S21 at K=100. Use its original interval,
    # not a second bootstrap of the same regulators in a different row order.
    shared = pd.read_csv(root / "rankings/expression_summary.csv")
    shared = shared[
        (shared.method == "BEACON")
        & (shared.outcome == "response")
        & (shared.k == 100)
    ].set_index("context", verify_integrity=True)
    summary = pd.read_csv(root / "classifiers/summary.csv")
    paired = pd.read_csv(root / "classifiers/gp_vs_heads.csv")
    agreement = pd.read_csv(root / "classifiers/agreement.csv")
    heads = {
        "gp": "GP classifier (BEACON)",
        "decoder": "Pair decoder",
        "logistic_concat": "Logistic, concatenated",
        "logistic_interaction": "Logistic, pair interaction",
    }
    body = []
    order = [(c, "response") for c in CONTEXTS] + [
        ("k562", "binding"),
        ("k562", "joint"),
    ]
    assay_names = {
        "response": "perturbation response",
        "binding": "promoter binding",
        "joint": "joint support",
    }
    for context, assay in order:
        part = summary[
            (summary.context == context) & (summary.assay == assay)
        ].set_index("head")
        pairs = paired[(paired.context == context) & (paired.assay == assay)]
        if assay == "response":
            original = shared.loc[context]
            gp = part.loc["gp"]
            if gp.tfs != original.tfs or not np.isclose(
                gp.h100_over_prevalence, original.ratio, rtol=1e-12, atol=0
            ):
                raise ValueError(
                    f"S21 and S23 disagree on the GP response estimate: {context}"
                )
            part.loc["gp", ["h100_low", "h100_high"]] = [
                original.ratio_low,
                original.ratio_high,
            ]
        body.append(r"\midrule")
        body.append(
            block(
                f"{CONTEXTS[context]}, {assay_names[assay]}, {int(part.tfs.iloc[0])} regulators",
                8,
            )
        )

        def marked(head, endpoint):
            if head == "gp":
                return ""
            rows = pairs[(pairs["head"] == head) & (pairs.endpoint == endpoint)]
            if rows.empty or pd.isna(rows.iloc[0].low):
                return ""
            return mark(-sign(rows.iloc[0].low, rows.iloc[0].high))

        columns = []
        specs = (
            ("ap_over_chance", "ap", 3 if assay == "binding" else 2),
            ("top10", "top10", 3),
            ("top100", "top100", 3),
        )
        for column, endpoint, digits in specs:
            cells = [
                num(part.loc[h, column], digits) + marked(h, endpoint)
                for h in heads
            ]
            columns.append(
                bold_best(
                    cells, [round(part.loc[h, column], digits) for h in heads]
                )
            )
        cells = [
            interval(
                part.loc[h, "matched_ratio100"],
                part.loc[h, "matched_low"],
                part.loc[h, "matched_high"],
            )
            for h in heads
        ]
        columns.append(
            bold_best(
                cells,
                [round(part.loc[h, "matched_ratio100"], 2) for h in heads],
            )
        )
        cells = [
            interval(
                part.loc[h, "h100_over_prevalence"],
                part.loc[h, "h100_low"],
                part.loc[h, "h100_high"],
            )
            + (
                marked(h, "h100")
                if not pd.isna(part.loc[h, "h100_over_prevalence"])
                else ""
            )
            for h in heads
        ]
        columns.append(
            bold_best(
                cells,
                [
                    round(v, 2) if not pd.isna(v) else np.nan
                    for v in part.loc[list(heads), "h100_over_prevalence"]
                ],
            )
        )
        cells = [
            num(part.loc[h, "abs_effect100"], 3)
            + (
                marked(h, "abs_effect100")
                if not pd.isna(part.loc[h, "abs_effect100"])
                else ""
            )
            for h in heads
        ]
        columns.append(
            bold_best(
                cells,
                [
                    round(v, 3) if not pd.isna(v) else np.nan
                    for v in part.loc[list(heads), "abs_effect100"]
                ],
            )
        )
        agree = (
            agreement[agreement.context == context]
            .set_index("head")
            .consensus_agreement
        )
        columns.append([
            num(agree[h], 2) if assay == "response" else "--" for h in heads
        ])
        for i, head in enumerate(heads):
            body.append(
                " & ".join([heads[head]] + [c[i] for c in columns]) + r" \\"
            )
    write(out / "s23_scoring_heads.tex", "\n".join(body))


def table_s24(root, out):
    summary = pd.read_csv(root / "primary_cells/summary.csv")
    paired = pd.read_csv(root / "primary_cells/paired.csv")
    methods = (
        "BEACON",
        "RegGAIN",
        "GNNLink",
        "Degree baseline",
        "Target popularity",
        "Target expression",
        "BEACON consensus",
    )
    conditions = (
        ("CRISPRi screen", "tcell_resting", "Rest", "Screen, resting cells"),
        (
            "CRISPRi screen",
            "tcell_stimulated",
            "Stim8hr",
            "Screen, 8 h after stimulation",
        ),
        (
            "CRISPRi screen",
            "tcell_stimulated",
            "Stim48hr",
            "Screen, 48 h after stimulation",
        ),
    )
    blocks = [
        (d, c, n, 0.1, "significant knockdown", f"{t}, adjusted $P<0.1$")
        for d, c, n, t in conditions
    ]
    blocks += [
        (
            "Arrayed knockouts",
            "tcell_resting",
            "knockout",
            0.05,
            "significant knockdown",
            "Knockouts, resting ranking, adjusted $P<0.05$",
        ),
        (
            "Arrayed knockouts",
            "tcell_stimulated",
            "knockout",
            0.05,
            "significant knockdown",
            "Knockouts, re-stimulated ranking, adjusted $P<0.05$",
        ),
    ]
    for subset, text in (
        (
            "at least 10 downstream genes",
            "regulators with at least 10 downstream genes",
        ),
        (
            "no off-target flag, several guides",
            "regulators without an off-target flag and with several guides",
        ),
    ):
        blocks += [
            (d, c, n, 0.1, subset, f"{t}, {text}") for d, c, n, t in conditions
        ]
    blocks += [
        (d, c, n, 0.05, "significant knockdown", f"{t}, adjusted $P<0.05$")
        for d, c, n, t in conditions
    ]
    body = []
    for dataset, context, condition, threshold, subset, title in blocks:
        key = lambda f: (
            (f.dataset == dataset)
            & (f.context == context)
            & (f.condition == condition)
            & (f.threshold == threshold)
            & (f.regulators == subset)
        )
        part = summary[key(summary)].set_index("method")
        pairs = paired[key(paired)]
        first = part.loc["BEACON"]
        body.append(r"\midrule")
        body.append(
            block(
                f"{title}: {int(first.tfs)} regulators, {int(first.tfs_with_support)} with a supported gene, prevalence {first.prevalence:.3f}",
                6,
            )
        )

        def marked(method, endpoint):
            if method == "BEACON":
                return ""
            row = pairs[
                (pairs.comparator == method) & (pairs.endpoint == endpoint)
            ].iloc[0]
            return mark(-sign(row.low, row.high))

        columns = []
        cells = [
            num(part.loc[m, "ap_over_chance"]) + marked(m, "ap")
            for m in methods
        ]
        columns.append(
            bold_best(
                cells,
                [round(part.loc[m, "ap_over_chance"], 2) for m in methods],
            )
        )
        cells = [
            num(part.loc[m, "top100"], 3) + marked(m, "top100") for m in methods
        ]
        columns.append(
            bold_best(cells, [round(part.loc[m, "top100"], 3) for m in methods])
        )
        cells = [
            interval(
                part.loc[m, "matched_ratio100"],
                part.loc[m, "matched_low"],
                part.loc[m, "matched_high"],
            )
            for m in methods
        ]
        columns.append(
            bold_best(
                cells,
                [round(part.loc[m, "matched_ratio100"], 2) for m in methods],
            )
        )
        cells = [
            interval(
                part.loc[m, "h100_over_prevalence"],
                part.loc[m, "h100_low"],
                part.loc[m, "h100_high"],
            )
            + marked(m, "h100")
            for m in methods
        ]
        columns.append(
            bold_best(
                cells,
                [
                    round(part.loc[m, "h100_over_prevalence"], 2)
                    for m in methods
                ],
            )
        )
        cells = [
            interval(
                part.loc[m, "effect_ratio"],
                part.loc[m, "effect_low"],
                part.loc[m, "effect_high"],
            )
            + marked(m, "h100_effect")
            for m in methods
        ]
        columns.append(
            bold_best(
                cells, [round(part.loc[m, "effect_ratio"], 2) for m in methods]
            )
        )
        for i, method in enumerate(methods):
            label = (
                "BEACON's consensus" if method == "BEACON consensus" else method
            )
            body.append(" & ".join([label] + [c[i] for c in columns]) + r" \\")
    write(out / "s24_primary_cells.tex", "\n".join(body))

    donors = pd.read_csv(root / "primary_cells/donor_pairs_summary.csv")
    donor_pairs = pd.read_csv(root / "primary_cells/donor_pairs_paired.csv")
    lines = []
    for condition in ("Rest", "Stim8hr", "Stim48hr"):
        part = donors[
            (donors.condition == condition) & (donors.method == "BEACON")
        ]
        counts = {}
        for comparator in (
            "Target expression",
            "GNNLink",
            "Degree baseline",
            "Target popularity",
        ):
            for endpoint in ("h100", "ap"):
                rows = donor_pairs[
                    (donor_pairs.condition == condition)
                    & (donor_pairs.comparator == comparator)
                    & (donor_pairs.endpoint == endpoint)
                ]
                counts[comparator, endpoint] = (
                    int((rows.low > 0).sum()),
                    int((rows.high < 0).sum()),
                    len(rows),
                )
        lines.append(
            f"{condition}: regulators {int(part.tfs.min())}-{int(part.tfs.max())},"
            f" BEACON H/prev {part.h100_over_prevalence.min():.2f}-{part.h100_over_prevalence.max():.2f},"
            f" AP/chance {part.ap_over_chance.min():.2f}-{part.ap_over_chance.max():.2f}; "
            + "; ".join(
                f"{c} {e}: higher {v[0]}, lower {v[1]} of {v[2]}"
                for (c, e), v in counts.items()
            )
        )
    write(out / "s24_donor_pairs_notes.txt", "\n".join(lines))


def table_s25(root, out):
    summary = pd.read_csv(root / "training_evidence/summary.csv")
    paired = pd.read_csv(root / "training_evidence/paired.csv")
    popularity = pd.read_csv(
        root / "training_evidence/beacon_vs_label_popularity.csv"
    )
    summary[["labels", "ranking"]] = summary.variant.str.split(
        " | ", regex=False, expand=True
    )
    sources = (
        ("DoRothEA (paper)", "DoRothEA A/B, manuscript prior"),
        ("CollecTRI S", "CollecTRI, manuscript size"),
        ("CollecTRI L", "CollecTRI, 5,000"),
        ("STRING S", "STRING, manuscript size"),
        ("STRING L", "STRING, 5,000"),
        ("K562 binding S", "K562 promoter binding, manuscript size"),
        ("K562 binding L", "K562 promoter binding, 5,000"),
        ("Response S", "Perturbation response, manuscript size"),
        ("Response L", "Perturbation response, 5,000"),
    )
    cells_spec = (
        ("k562", "response", "ap_over_chance", "ap", 2),
        ("k562", "response", "top100", "top100", 3),
        ("k562", "response", "h100_over_prevalence", "h100", 2),
        ("k562", "binding", "ap_over_chance", "ap", 3),
        ("k562", "binding", "top100", "top100", 3),
        ("rpe1", "response", "ap_over_chance", "ap", 2),
        ("rpe1", "response", "top100", "top100", 3),
        ("rpe1", "response", "h100_over_prevalence", "h100", 2),
    )
    body = []
    for ranking, title in (
        ("BEACON", "BEACON trained on each label set"),
        (
            "Target popularity",
            "Target genes ranked by their number of training labels in each label set",
        ),
    ):
        body.append(r"\midrule")
        body.append(block(title, 9))
        part = summary[summary.ranking == ranking]
        columns = []
        for context, assay, column, endpoint, digits in cells_spec:
            cells, values = [], []
            for key, _ in sources:
                rows = part[
                    (part.context == context)
                    & (part.assay == assay)
                    & (part.labels == key)
                ]
                if rows.empty:
                    cells.append("--")
                    values.append(np.nan)
                    continue
                row = rows.iloc[0]
                if column == "h100_over_prevalence":
                    cell = interval(
                        row.h100_over_prevalence, row.h100_low, row.h100_high
                    )
                else:
                    cell = num(row[column], digits)
                if ranking == "BEACON" and key != "DoRothEA (paper)":
                    pair = paired[
                        (paired.context == context)
                        & (paired.assay == assay)
                        & (paired.endpoint == endpoint)
                        & (paired.variant == f"{key} | BEACON")
                    ].iloc[0]
                    cell += mark(sign(pair.low, pair.high))
                if ranking != "BEACON":
                    pair = popularity[
                        (popularity.context == context)
                        & (popularity.assay == assay)
                        & (popularity.endpoint == endpoint)
                        & (popularity["labels"] == key)
                    ].iloc[0]
                    cell += mark(-sign(pair.low, pair.high))
                cells.append(cell)
                values.append(round(row[column], digits))
            # Panel A compares both blocks, including the label-popularity baseline.
            both = summary[
                (summary.context == context)
                & (summary.assay == assay)
                & summary.labels.isin([key for key, _ in sources])
                & summary.ranking.isin(["BEACON", "Target popularity"])
            ]
            best = round(both[column].max(), digits)
            columns.append([
                rf"\textbf{{{cell}}}" if value == best else cell
                for cell, value in zip(cells, values)
            ])
        for i, (_, label) in enumerate(sources):
            body.append(" & ".join([label] + [c[i] for c in columns]) + r" \\")
    write(out / "s25a_label_sources.tex", "\n".join(body))

    priors = pd.read_csv(root / "rankings/priors.csv")
    priors = priors[priors.method == "BEACON"]
    names = {
        "DoRothEA A/B (paper)": "DoRothEA A/B",
        "CollecTRI to 2000": "CollecTRI, discovered by 2000",
        "CollecTRI to 2005": "CollecTRI, discovered by 2005",
        "CollecTRI to 2010": "CollecTRI, discovered by 2010",
    }
    body = []
    for context, name in CONTEXTS.items():
        part = priors[priors.context == context].set_index("prior")
        body.append(r"\midrule")
        body.append(block(f"{name}, {int(part.tfs.iloc[0])} regulators", 8))
        for key, label in names.items():
            row = part.loc[key]
            body.append(
                " & ".join([
                    label,
                    f"{int(row.known_interactions):,}",
                    num(row.known_per_candidate_regulator, 1),
                    num(row.ap_over_chance),
                    num(row.top100, 3),
                    interval(
                        row.h100_over_prevalence, row.h100_low, row.h100_high
                    ),
                    num(row.consensus_agreement, 3),
                    num(row.residual_ap_over_chance),
                ])
                + r" \\"
            )
    write(out / "s25b_collectri_priors.tex", "\n".join(body))


def table_s26(root, out):
    fixed = pd.read_csv(root / "sampling/fixed_summary.csv")
    body = []
    for context in ("hESC", "mDC", "mHSC-E", "mESC"):
        for coverage in (0.2, 0.8):
            part = fixed[
                (fixed.context == context) & (fixed.coverage == coverage)
            ].set_index("requested_ratio")
            cells = [context, f"{int(coverage * 100)}\\%"]
            for column in ("pooled_auprc", "all_tf_ap", "top100"):
                values = [part.loc[r, column] for r in (1, 5, 20)]
                shown = [num(v, 3) for v in values]
                if int(part.loc[20, "ratio"]) != 20:
                    shown[2] += r"$^{\ast}$"
                cells += bold_best(shown, [round(v, 3) for v in values])
            body.append(" & ".join(cells) + r" \\")
    write(out / "s26a_ratio_fixed_pools.tex", "\n".join(body))

    external = pd.read_csv(root / "sampling/external_summary.csv")
    paired = pd.read_csv(root / "sampling/external_paired.csv")
    body = []
    for context, name in CONTEXTS.items():
        part = external[external.context == context].set_index("variant")
        body.append(r"\midrule")
        body.append(block(f"{name}, {int(part.tfs.iloc[0])} regulators", 6))
        ratios = ("ratio 1", "ratio 5", "ratio 20")

        def marked(variant, endpoint):
            if variant == "ratio 5":
                return ""
            row = paired[
                (paired.context == context)
                & (paired.endpoint == endpoint)
                & (paired.compared == variant)
            ].iloc[0]
            return mark(-sign(row.low, row.high))

        columns = []
        cells = [
            num(part.loc[v, "ap_over_chance"]) + marked(v, "ap") for v in ratios
        ]
        columns.append(
            bold_best(
                cells, [round(part.loc[v, "ap_over_chance"], 2) for v in ratios]
            )
        )
        cells = [
            num(part.loc[v, "top100"], 3) + marked(v, "top100") for v in ratios
        ]
        columns.append(
            bold_best(cells, [round(part.loc[v, "top100"], 3) for v in ratios])
        )
        cells = [
            interval(
                part.loc[v, "matched_ratio100"],
                part.loc[v, "matched_low"],
                part.loc[v, "matched_high"],
            )
            for v in ratios
        ]
        columns.append(
            bold_best(
                cells,
                [round(part.loc[v, "matched_ratio100"], 2) for v in ratios],
            )
        )
        cells = [
            interval(
                part.loc[v, "h100_over_prevalence"],
                part.loc[v, "h100_low"],
                part.loc[v, "h100_high"],
            )
            + marked(v, "h100")
            for v in ratios
        ]
        columns.append(
            bold_best(
                cells,
                [round(part.loc[v, "h100_over_prevalence"], 2) for v in ratios],
            )
        )
        columns.append([
            num(part.loc[v, "consensus_agreement"], 3) for v in ratios
        ])
        for i, variant in enumerate(ratios):
            body.append(
                " & ".join(
                    [variant.replace("ratio ", "")] + [c[i] for c in columns]
                )
                + r" \\"
            )
    write(out / "s26b_ratio_perturbation.tex", "\n".join(body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "validation",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results/validation_tables")
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    table_s21(args.root, out)
    table_s22(args.root, out)
    table_s23(args.root, out)
    table_s24(args.root, out)
    table_s25(args.root, out)
    table_s26(args.root, out)


if __name__ == "__main__":
    main()
