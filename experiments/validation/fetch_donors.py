"""Adjusted p-values of candidate regulators per donor pair.

Reads the public per-donor-pair statistics by HTTP range requests. Each
modality of the file holds the statistics fitted on the cells of two donors.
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

URL = "https://genome-scale-tcell-perturb-seq.s3.amazonaws.com/marson2025_data/GWCD4i.DE_stats.by_donors.h5mu"
LAYER = "adj_p_value"


def text(values):
    return np.asarray(values).astype(str)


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
    layout = {}
    with (
        fs.open(URL, "rb", block_size=2**20, cache_type="blockcache") as handle,
        h5py.File(handle, "r") as h,
    ):
        for pair, group in h["mod"].items():
            obs, var = group["obs"], group["var"]
            dataset = group["layers"][LAYER]
            if dataset.chunks is not None or dataset.compression is not None:
                raise ValueError(f"{pair} is not a contiguous array")
            layout[pair] = dict(
                index=text(obs[obs.attrs["_index"]][:]),
                genes=text(var[var.attrs["_index"]][:]),
                offset=dataset.id.get_offset(),
                shape=dataset.shape,
                dtype=dataset.dtype.str,
            )
    arrays = {}
    for pair, item in layout.items():
        rows = np.flatnonzero([
            name.split("_")[0] in regulators for name in item["index"]
        ])
        width = item["shape"][1] * np.dtype(item["dtype"]).itemsize
        values = np.empty((len(rows), item["shape"][1]), dtype=np.float32)
        for begin in range(0, len(rows), 200):
            part = rows[begin : begin + 200]
            starts = [int(item["offset"] + r * width) for r in part]
            raw = fs.cat_ranges(
                [URL] * len(part), starts, [s + width for s in starts]
            )
            for k, block in enumerate(raw):
                values[begin + k] = np.frombuffer(block, dtype=item["dtype"])
        arrays[f"{pair}__adj_p_value"] = values
        arrays[f"{pair}__index"] = item["index"][rows]
        arrays[f"{pair}__genes"] = item["genes"]
        print(
            f"{pair} rows {len(rows)} of {len(item['index'])} genes {item['shape'][1]} {time.perf_counter() - started:.0f}s",
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.out.with_suffix(".json").write_text(
        json.dumps(
            dict(
                url=URL,
                layer=LAYER,
                pairs=sorted(layout),
                sha256=digest,
                seconds=time.perf_counter() - started,
            ),
            indent=1,
        )
    )
    print(f"saved sha256 {digest[:12]}")


if __name__ == "__main__":
    main()
