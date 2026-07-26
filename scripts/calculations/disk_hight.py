from pathlib import Path
import numpy as np


disk_dir = Path(
    "/deac/phy/cardenasGrp/cougig23/"
    "fenrir_reflection/software/fenrir_rt/"
    "outputs/convergence_tests/"
    "a0.0_i0.5_size80_N2000"
)

eta = 1.0 - np.sqrt(8.0 / 9.0)
r_isco = 6.0

for cat in range(4):
    candidates = [
        disk_dir / f"a0.0_i0.5_size80_N2000_cat{cat}.npy",
        disk_dir / f"disk_a0.0_i0.5_size80_N2000_cat{cat}.npy",
    ]

    filename = next(
        (f for f in candidates if f.exists()),
        None,
    )

    if filename is None:
        raise FileNotFoundError(
            f"No disk file found for cat{cat}"
        )

    disk = np.load(filename, allow_pickle=True)

    g = np.asarray(disk[2], dtype=float).ravel()
    z = np.abs(
        np.asarray(disk[7], dtype=float).ravel()
    )
    rho = np.asarray(disk[8], dtype=float).ravel()

    denominator = 1.0 - np.sqrt(r_isco / rho)

    good = (
        np.isfinite(g)
        & np.isfinite(z)
        & np.isfinite(rho)
        & np.isfinite(denominator)
        & (g > 0.0)
        & (rho > 10.0)
        & (rho < 30.0)
        & (denominator > 0.0)
    )

    h0_estimate = np.median(
        z[good] / denominator[good]
    )

    mdot_estimate = h0_estimate * eta / 3.0

    print()
    print("category:", cat)
    print("file:", filename)
    print("estimated H0:", h0_estimate)
    print("estimated mdot/Edd:", mdot_estimate)
    print("maximum z:", np.nanmax(z[good]))