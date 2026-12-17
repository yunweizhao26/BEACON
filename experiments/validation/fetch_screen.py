"""Read the differential-expression rows of candidate regulators.

Reads rows of the public statistics matrix of the genome-scale CRISPRi screen
in primary CD4+ T cells by HTTP range requests, so the 16.8 GB file is not
downloaded. Only rows whose perturbed gene is a candidate regulator of the
T-cell contexts are read.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

from beacon.data import Bundle
from evaluation.responses import context_fits
import fsspec
import h5py
import numpy as np

URL = "https://genome-scale-tcell-perturb-seq.s3.amazonaws.com/marson2025_data/GWCD4i.DE_stats.h5ad"
LAYERS = ("adj_p_value", "zscore", "log_fc")


def text(values):
    return np.asarray(values).astype(str)


def categorical(group):
    return text(group["categories"][:])[group["codes"][:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bundle = Bundle(args.config)
    regulators = set()
    for context in ("tcell_resting", "tcell_stimulated"):
        training = bundle.arrays(
            context_fits(bundle, context)[0]["reference"]["training"]
        )
        regulators |= set(map(str, training["genes"][training["tf_indices"]]))
    started = time.perf_counter()
    fs = fsspec.filesystem("http")
    with (
        fs.open(URL, "rb", block_size=2**20, cache_type="blockcache") as handle,
        h5py.File(handle, "r") as h,
    ):
        obs, var = h["obs"], h["var"]
        index = text(obs[obs.attrs["_index"]][:])
        target = categorical(obs["target_contrast"])
        condition = categorical(obs["culture_condition"])
        gene_ids = text(var[var.attrs["_index"]][:])
        var_keys = sorted(var.keys())
        gene_alt = {
            k: text(var[k][:])
            for k in var_keys
            if k in ("gene_ids", "gene_name")
        }
        layout = {}
        for layer in LAYERS:
            dataset = h["layers"][layer]
            if dataset.chunks is not None or dataset.compression is not None:
                raise ValueError(f"{layer} is not a contiguous array")
            layout[layer] = (
                dataset.id.get_offset(),
                dataset.shape,
                dataset.dtype.str,
            )
    rows = np.flatnonzero(np.isin(target, list(regulators)))
    print(
        f"rows {len(index)} genes {len(gene_ids)} regulator rows {len(rows)}"
        f" var keys {var_keys} layout {layout}"
    )
    arrays = {}
    for layer, (offset, shape, dtype) in layout.items():
        width = shape[1] * np.dtype(dtype).itemsize
        values = np.empty((len(rows), shape[1]), dtype=np.float32)
        for begin in range(0, len(rows), 200):
            part = rows[begin : begin + 200]
            starts = [int(offset + r * width) for r in part]
            raw = fs.cat_ranges(
                [URL] * len(part), starts, [s + width for s in starts]
            )
            for k, block in enumerate(raw):
                values[begin + k] = np.frombuffer(block, dtype=dtype)
        arrays[layer] = values
        print(
            f"{layer} read {values.shape} {time.perf_counter() - started:.0f}s"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        obs_index=index[rows],
        target=target[rows],
        condition=condition[rows],
        gene_index=gene_ids,
        **{f"var_{k}": v for k, v in gene_alt.items()},
        **arrays,
    )
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.out.with_suffix(".json").write_text(
        json.dumps(
            dict(
                url=URL,
                rows=int(len(rows)),
                genes=int(len(gene_ids)),
                layers=LAYERS,
                sha256=digest,
                seconds=time.perf_counter() - started,
            ),
            indent=1,
        )
    )
    print(f"saved {args.out} sha256 {digest[:12]}")


if __name__ == "__main__":
    main()
