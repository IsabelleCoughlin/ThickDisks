#!/usr/bin/env python3

import sys
from pathlib import Path

import numpy as np


fenrir_file = Path("/deac/phy/cardenasGrp/cougig23/fenrir_reflection/software/fenrir_rt/outputs/output_fig46_N3000/fig4_disk_a0.0_i0.5_cat3.npy")

if not fenrir_file.exists():
    raise FileNotFoundError(
        f"File not found: {fenrir_file}"
    )

disk = np.load(fenrir_file, allow_pickle=True)

print("File:", fenrir_file)
print("Number of top-level entries:", len(disk))
print()

for index, item in enumerate(disk):
    try:
        arr = np.asarray(item, dtype=float)
        finite = arr[np.isfinite(arr)]

        print(
            f"index {index}: "
            f"shape={arr.shape}, "
            f"dtype={arr.dtype}, "
            f"finite={finite.size}/{arr.size}"
        )

        if finite.size:
            print(
                f"    min={np.min(finite)}, "
                f"max={np.max(finite)}, "
                f"mean={np.mean(finite)}"
            )
        else:
            print("    no finite numeric values")

    except (TypeError, ValueError) as error:
        print(
            f"index {index}: non-numeric object "
            f"({type(item).__name__})"
        )
        print(f"    conversion error: {error}")

r = np.asarray(disk[4], dtype=float)
theta = np.asarray(disk[5], dtype=float)
z = np.asarray(disk[7], dtype=float)
rho = np.asarray(disk[8], dtype=float)

print(
    "maximum |rho - r sin(theta)|:",
    np.nanmax(np.abs(rho - r * np.sin(theta))),
)

print(
    "maximum |z - r cos(theta)|:",
    np.nanmax(np.abs(z - r * np.cos(theta))),
)