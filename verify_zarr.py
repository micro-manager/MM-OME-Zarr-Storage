#!/usr/bin/env python3
"""Cross-language conformance check for MM-OME-Zarr-Storage output.

Reads a dataset written by the Java library using the standard zarr-python v3 stack and
asserts it is valid OME-Zarr (OME-NGFF v0.5 / Zarr v3): correct multiscales metadata with
one dataset per pyramid level, scaled coordinate transformations, omero channels, and exact
pixel-value round-tripping (including the downsampled levels).

Usage:
    python verify_zarr.py [path-to.ome.zarr]

Defaults to target/verify-fixture.ome.zarr (produced by VerificationFixtureTest).
Requires: zarr >= 3.0, numpy.
"""
import json
import sys
from pathlib import Path

import numpy as np
import zarr

DEFAULT = Path("target/verify-fixture.ome.zarr")
SHARDED = Path("target/verify-sharded.ome.zarr")


def fail(msg):
    print("FAIL:", msg)
    sys.exit(1)


def check(cond, msg):
    if not cond:
        fail(msg)
    print("  ok:", msg)


def verify_sharded(path):
    """A sharded dataset (written by ShardingTest): 3 time points of 10 x 7, value 1000t+10y+x."""
    print(f"Verifying {path}")
    meta = json.loads((path / "0" / "zarr.json").read_text())
    check(meta["codecs"][0]["name"] == "sharding_indexed", "array is sharded")
    inner = meta["codecs"][0]["configuration"]["chunk_shape"]
    outer = meta["chunk_grid"]["configuration"]["chunk_shape"]
    check(all(o % i == 0 for o, i in zip(outer, inner)) and outer != inner,
          f"shards {outer} hold whole chunks {inner}")
    arr = zarr.open_array(store=str(path / "0"), mode="r")
    check(arr.shape == (3, 7, 10) and str(arr.dtype) == "uint16", "shape (3, 7, 10), uint16")
    t, y, x = np.mgrid[0:3, 0:7, 0:10]
    check(np.array_equal(arr[:], (1000 * t + 10 * y + x).astype(np.uint16)),
          "all pixels of the sharded array read back exactly")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    if len(sys.argv) == 1 and SHARDED.exists():
        verify_sharded(SHARDED)
    if not path.exists():
        fail(f"dataset not found: {path} (run the Java VerificationFixtureTest first)")
    print(f"Verifying {path}")

    root_json = json.loads((path / "zarr.json").read_text())
    check(root_json["zarr_format"] == 3, "root zarr_format == 3")
    check(root_json["node_type"] == "group", "root node_type == group")

    attrs = root_json.get("attributes", {})
    ome = attrs.get("ome")
    check(ome is not None, "OME-NGFF metadata is under the 'ome' attribute (OME-NGFF 0.5)")
    check(ome["version"] == "0.5", "ome version == 0.5")
    ms = ome.get("multiscales")
    check(ms is not None, "root has multiscales (single-position layout)")
    ms0 = ms[0]

    axes = ms0["axes"]
    names = [a["name"] for a in axes]
    check(names == ["time", "channel", "y", "x"], f"axes == time,channel,y,x (got {names})")
    for ds in ms0["datasets"]:
        dims = json.loads((path / ds["path"] / "zarr.json").read_text()).get("dimension_names")
        check(dims == names, f"array {ds['path']} dimension_names == axis names (got {dims})")
    check(axes[0]["type"] == "time", "time axis type")
    check(axes[1]["type"] == "channel", "channel axis type")
    check(axes[2]["type"] == "space" and axes[3]["type"] == "space", "y/x spatial type")
    check(axes[3].get("unit") == "micrometer", "x axis unit == micrometer")

    datasets = ms0["datasets"]
    check(len(datasets) == 3, f"3 pyramid datasets (got {len(datasets)})")
    for level, ds in enumerate(datasets):
        check(ds["path"] == str(level), f"dataset {level} path")
        scale = ds["coordinateTransformations"][0]["scale"]
        factor = 2 ** level
        check(abs(scale[0] - 2.0) < 1e-9, f"level {level} time scale == 2.0")
        check(abs(scale[2] - 0.1 * factor) < 1e-9, f"level {level} y scale == {0.1 * factor}")
        check(abs(scale[3] - 0.1 * factor) < 1e-9, f"level {level} x scale == {0.1 * factor}")

    omero = ome.get("omero")
    check(omero is not None, "omero block present")
    labels = [c["label"] for c in omero["channels"]]
    check(labels == ["DAPI", "GFP"], f"omero channel labels (got {labels})")
    check(omero["channels"][0]["color"] == "0000FF", "DAPI color 0000FF")

    mm = attrs.get("micro-manager", {})
    check(mm.get("summary", {}).get("MicroManagerVersion") == "test", "summary metadata present")
    check("acquisitionNote" in mm.get("custom", {}), "custom metadata present")

    # Pixel round-trip at every level (value = t*10 + c, uniform per frame; averaging preserves it).
    for level in range(3):
        arr = zarr.open_array(store=str(path / str(level)), mode="r")
        expected_dim = 8 // (2 ** level)
        check(tuple(arr.shape) == (3, 2, expected_dim, expected_dim),
              f"level {level} shape == (3,2,{expected_dim},{expected_dim}) (got {tuple(arr.shape)})")
        check(str(arr.dtype) == "uint16", f"level {level} dtype uint16")
        data = arr[:]
        for t in range(3):
            for c in range(2):
                vals = np.unique(data[t, c])
                check(vals.tolist() == [t * 10 + c],
                      f"level {level} t={t} c={c} value == {t * 10 + c}")

    print("\nAll checks passed [OK]")


if __name__ == "__main__":
    main()
