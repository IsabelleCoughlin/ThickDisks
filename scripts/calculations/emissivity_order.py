from pathlib import Path
import numpy as np


emiss_dir = Path(
    "/deac/phy/cardenasGrp/cougig23/"
    "fenrir_reflection/software/fenrir_rt/"
    "outputs/convergence_tests/"
    "a0p0_h3p0_N5000000_bins_150"
)

for cat in range(4):
    filename = (
        emiss_dir
        / f"test_corona_test_hist{cat}.npy"
    )

    em = np.load(filename, allow_pickle=True)

    rho = np.asarray(
        em[0][0],
        dtype=float,
    ).ravel()

    flux = np.asarray(
        em[0][1],
        dtype=float,
    ).ravel()

    good = (
        np.isfinite(rho)
        & np.isfinite(flux)
    )

    rho = rho[good]
    flux = flux[good]

    order = np.argsort(rho)
    rho = rho[order]
    flux = flux[order]

    print()
    print("hist category:", cat)
    print("E(7): ", np.interp(7.0, rho, flux))
    print("E(8): ", np.interp(8.0, rho, flux))
    print("E(10):", np.interp(10.0, rho, flux))
    print("E(20):", np.interp(20.0, rho, flux))
    print("maximum:", np.max(flux))