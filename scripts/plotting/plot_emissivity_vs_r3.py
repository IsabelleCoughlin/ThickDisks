import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl

emiss_dir = (
    "/deac/phy/cardenasGrp/cougig23/fenrir_reflection/software/fenrir_rt/"
    "outputs/emissivity_plots/a0p0_h3p0"
)

out_png = "emissivity_vs_rminus3.png"

colors = {
    3: "k",
    2: "0.5",
    1: "tab:red",
    0: "tab:blue",
}

labels = {
    3: r"$\dot{m}=0.0$",
    2: r"$\dot{m}=0.1$",
    1: r"$\dot{m}=0.2$",
    0: r"$\dot{m}=0.3$",
}

pl.figure(figsize=(8, 6))

for cat in [3, 2, 1, 0]:
    em_file = os.path.join(emiss_dir, f"test_corona_test_hist{cat}.npy")
    em = np.load(em_file, allow_pickle=True)

    r = np.asarray(em[0][0], dtype=float).ravel()
    f = np.asarray(em[0][1], dtype=float).ravel()

    good = np.isfinite(r) & np.isfinite(f) & (r > 0) & (f > 0)
    r = r[good]
    f = f[good]

    order = np.argsort(r)
    r = r[order]
    f = f[order]

    ref = r ** -3.

    idx = np.argmin(np.abs(r - 10.0))
    f_norm = f / f[idx]
    ref_norm = ref / ref[idx]

    pl.loglog(r, f_norm, color=colors[cat], linewidth=2, label=labels[cat])

pl.loglog(r, ref_norm, "--", color="0.3", linewidth=1.5, label=r"$r^{-3}$")

pl.xlabel(r"$\rho\ [r_g]$")
pl.ylabel("normalized emissivity")
pl.legend(frameon=False)
pl.tight_layout()
pl.savefig(out_png, dpi=200)
pl.close()

print(f"Saved {out_png}")