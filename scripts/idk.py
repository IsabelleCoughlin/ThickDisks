import numpy as np

base = "/deac/phy/cardenasGrp/cougig23/fenrir_reflection/software/fenrir_rt/outputs/lineprof_disk_2/a0.0_i0.5"

thin_cat = 3

for zoom in [1, 2, 3]:
    thin = np.load(f"{base}/zoom{zoom}/disk_zoom{zoom}_a0.0_i0.5_cat{thin_cat}.npy")
    g_thin = thin[2]
    r_thin = thin[8]
    h_thin = thin[7]

    print(f"\nzoom{zoom}")

    for cat in [0, 1, 2]:
        d = np.load(f"{base}/zoom{zoom}/disk_zoom{zoom}_a0.0_i0.5_cat{cat}.npy")

        g = d[2]
        r = d[8]
        h = d[7]

        good = (
            np.isfinite(g)
            & np.isfinite(g_thin)
            & np.isfinite(r)
            & np.isfinite(r_thin)
            & np.isfinite(h)
            & np.isfinite(h_thin)
        )

        dg = np.abs(g[good] - g_thin[good])
        dr = np.abs(r[good] - r_thin[good])
        dh = np.abs(h[good] - h_thin[good])

        print(
            "cat", cat,
            "dg p50/p95/max =", np.percentile(dg, [50, 95, 100]),
            "dr p50/p95/max =", np.percentile(dr, [50, 95, 100]),
            "dh p50/p95/max =", np.percentile(dh, [50, 95, 100]),
        )