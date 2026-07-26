import numpy as np
import matplotlib.pyplot as plt


profile_dir = (
    "/deac/phy/cardenasGrp/cougig23/"
    "fenrir_reflection/software/fenrir_rt/"
    "outputs/bins_tests_300"
)

profiles = {
    3: {
        "label": "thin disk",
        "color": "black",
        "zorder": 2,
    },
    2: {
        "label": "intermediate thickness 1",
        "color": "0.55",
        "zorder": 3,
    },
    1: {
        "label": "intermediate thickness 2",
        "color": "red",
        "zorder": 4,
    },
    0: {
        "label": "thickest disk",
        "color": "blue",
        "zorder": 5,
    },
}


# --------------------------------------------------------------
# Load the thin disk first and obtain the single normalization
# --------------------------------------------------------------

thin_file = f"{profile_dir}/profile_cat3_hist3.npz"
thin_data = np.load(thin_file)

thin_flux = np.asarray(
    thin_data["flux"],
    dtype=float,
)

thin_peak = np.nanmax(thin_flux)

if not np.isfinite(thin_peak) or thin_peak <= 0.0:
    raise ValueError(
        f"Invalid thin-disk peak: {thin_peak}"
    )

print("Thin-disk normalization peak:", thin_peak)


# --------------------------------------------------------------
# Plot every thickness using that same normalization
# --------------------------------------------------------------

fig, ax = plt.subplots(figsize=(6, 6))

'''
for category, style in profiles.items():
    filename = f"{profile_dir}/profile_cat3_hist{category}.npz"
    data = np.load(filename)

    energy = np.asarray(
        data["energy"],
        dtype=float,
    )

    flux = np.asarray(
        data["flux"],
        dtype=float,
    )

    # Same denominator for every category.
    flux_norm = flux / thin_peak

    ax.plot(
        energy,
        flux_norm,
        color=style["color"],
        linewidth=1.5,
        label=style["label"],
        zorder=style["zorder"],
    )
'''
for category, style in profiles.items():
    filename = f"{profile_dir}/profile_cat{category}_hist{category}.npz"
    data = np.load(filename)

    energy = np.asarray(data["energy"], dtype=float)
    flux = np.asarray(data["flux"], dtype=float)
    edges = np.asarray(data["energy_edges"], dtype=float)

    # Common normalization: thin-disk peak equals 1.
    flux_norm = flux / thin_peak

    # Integrate the blue feature.
    bin_widths = np.diff(edges)
    blue = (energy >= 1.12) & (energy <= 1.23)

    blue_flux = np.sum(
        flux_norm[blue] * bin_widths[blue]
    )

    print()
    print("Category:", category)
    print("Peak relative to thin:", np.max(flux_norm))
    print("Integrated blue feature:", blue_flux)

    ax.plot(
        energy,
        flux_norm,
        color=style["color"],
        linewidth=2.5,
        label=style["label"],
        zorder=style["zorder"],
    )
    print()
    print("Category:", category)
    print("Peak relative to thin disk:", np.nanmax(flux_norm))
    print("Peak g:", float(data["peak_g"]))
    print("Centroid g:", float(data["centroid_g"]))
    print("Total flux:", float(data["total_flux"]))


ax.set_xlim(0.1, 1.5)
ax.set_ylim(bottom=-0.005)

ax.set_xlabel(
    r"$g=E_{\rm obs}/E_{\rm em}$",
    fontsize=20,
)

ax.set_ylabel(
    "line flux normalized to thin-disk peak",
    fontsize=18,
)

ax.tick_params(
    axis="both",
    which="major",
    direction="in",
    length=8,
    width=2,
    labelsize=15,
)

for spine in ax.spines.values():
    spine.set_linewidth(2.5)

ax.legend(frameon=False, fontsize=11)

fig.tight_layout()

fig.savefig(
    f"{profile_dir}/binnumtest.png",
    dpi=300,
)

plt.show()