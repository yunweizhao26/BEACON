# Reproduce Supplementary Tables S21–S26

To generate the LaTeX tables from the published summaries, run
`python -m figures.validation_tables` from the repository root. It reads
`data/validation/` and writes eight LaTeX files and the donor-pair notes to
`results/validation_tables/`. Tables S25 and S26 each have two parts.

To recompute the summaries, install the [full environment](../../README.md#install)
and download the [Zenodo bundle](../../README.md#data). Set `data_root` in
`config.toml` to the extracted bundle. Run the commands below from the repository
root in the same Bash session. Use a new output directory for each run.

```bash
set -eu
root=results/validation
mkdir -p "$root"
```

## Compare rankings (S21, S22 and S25B)

This step uses the saved predictions to compare methods at matched target
expression levels, compare each regulator's ranking with the consensus, and
evaluate alternative priors. The primary-cell comparisons in S22 also use the
results from the next step.

```bash
python -m experiments.validation.rankings --config config.toml \
  --only expression consensus priors --out "$root/rankings"
```

## Test the T-cell rankings in two other studies (S22 and S24)

Use the published differential-expression statistics from Zhu, Dann *et al.*
and Supplementary Data 1 from Freimer *et al.* The two Python downloaders
read only the required rows of the large files over HTTP. This step requires
`aiohttp`, `curl` and `unzip`. The evaluation reuses the saved T-cell rankings.

```bash
python -m pip install aiohttp
cells=$root/primary_cells
screen=$cells/downloads/zhu_dann2026
knockout=$cells/downloads/freimer2022
mkdir -p "$screen" "$knockout/extracted"
url=https://genome-scale-tcell-perturb-seq.s3.amazonaws.com/marson2025_data
curl -fL "$url/suppl_tables/DE_stats.suppl_table.csv" -o "$screen/DE_stats.suppl_table.csv"
curl -fL 'https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-022-01106-y/MediaObjects/41588_2022_1106_MOESM4_ESM.zip' \
  -o "$knockout/rna.zip"
unzip -j "$knockout/rna.zip" '*Supplementary_Data_1_RNA_Seq_results.csv' -d "$knockout/extracted"
python -m experiments.validation.fetch_screen --config config.toml \
  --out "$screen/de_stats_candidate_regulators.npz"
python -m experiments.validation.fetch_donors --config config.toml \
  --out "$screen/de_stats_by_donor_pair.npz"
python -m experiments.validation.primary_cells --config config.toml --root "$cells"
python -m experiments.validation.donor_pairs --config config.toml --root "$cells"
```

## Refit models (S23, S25A and S26)

The three commands below run **12, 114 and 252 fits**, respectively. They use
CUDA and run one fit at a time. The Zenodo archive supplies the original
inputs and predictions, not these additional fits. The [fit script](fit.sh)
shows the individual commands, output paths and seeds. If you have already
saved the fits in those directories, run just the corresponding comparison
command.

For **S23**, each fit scores candidate pairs with four classifiers trained on
the same encoder representations.

```bash
bash experiments/validation/fit.sh classifiers "$root"
python -m experiments.validation.compare_classifiers --config config.toml \
  --fits "$root/classifiers/fits" --out "$root/classifiers"
```

For **S25A**, download the human STRING v12.0 files. The other sources are
in the bundle. For labels derived from perturbation or binding assays, we
hold out the regulators in each evaluation fold when preparing the training
matrix.

```bash
training=$root/training_evidence
mkdir -p "$training/sources"
for kind in info links; do
  file="9606.protein.$kind.v12.0.txt.gz"
  curl -fL "https://stringdb-downloads.org/download/protein.$kind.v12.0/$file" \
    -o "$training/sources/$file"
done
python -m experiments.validation.prepare_training --config config.toml \
  --sources "$training/sources" --out "$training/training"
bash experiments/validation/fit.sh training_evidence "$root"
python -m experiments.validation.compare_training --config config.toml \
  --root "$training" --out "$training"
```

For **S26**, the requested numbers of unlabeled pairs per known interaction
are 1, 5 and 20. When a fixed training pool has too few pairs, the script
records the largest feasible whole ratio. The validation and test pairs stay
the same across ratios.

```bash
bash experiments/validation/fit.sh sampling "$root"
python -m experiments.validation.compare_sampling --config config.toml \
  --root "$root/sampling"
```

## Build the tables from the new summaries

This command reads your results instead of the summaries in `data/validation/`.

```bash
python -m figures.validation_tables --root "$root" --out "$root/tables"
```
