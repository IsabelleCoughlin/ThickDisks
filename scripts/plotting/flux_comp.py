import numpy as np
import matplotlib.pyplot as plt


files = {
    "1M": (
        "outputs/convergence_tests/"
        "profile_img80_N2000_e1000000_bins150.npz"
    ),
    "5M": (
        "outputs/convergence_tests/"
        "profile_img80_N2000_e5000000_bins150.npz"
    ),
    "15M": (
        "outputs/convergence_tests/"
        "profile_img80_N2000_e15000000_bins150.npz"
    ),
}

profiles = {}

for label, filename in files.items():
    data = np.load(filename)

    energy = np.asarray(data["energy"], dtype=float)
    edges = np.asarray(data["energy_edges"], dtype=float)
    flux = np.asarray(data["flux"], dtype=float)

    widths = np.diff(edges)
    area = np.sum(flux * widths)
    normalized = flux / area

    profiles[label] = {
        "energy": energy,
        "widths": widths,
        "normalized": normalized,
        "centroid": float(data["centroid_g"]),
        "peak": float(data["peak_g"]),
    }

    print(label)
    print("  raw total flux:", area)
    print("  centroid:", float(data["centroid_g"]))
    print("  peak:", float(data["peak_g"]))


reference = profiles["15M"]

for label in ["1M", "5M"]:
    profile = profiles[label]

    if not np.allclose(
        profile["energy"],
        reference["energy"],
    ):
        raise ValueError("Energy grids are different.")

    difference = (
        profile["normalized"]
        - reference["normalized"]
    )

    l1_difference = np.sum(
        np.abs(difference)
        * profile["widths"]
    )

    maximum_difference = np.max(
        np.abs(difference)
    )

    mean_absolute_difference = np.mean(
        np.abs(difference)
    )

    print()
    print(f"{label} versus 15M")
    print("  L1 shape difference:", l1_difference)
    print("  mean absolute difference:", mean_absolute_difference)
    print("  maximum difference:", maximum_difference)
    print(
        "  centroid difference:",
        profile["centroid"] - reference["centroid"],
    )


plt.figure(figsize=(7, 5))

for label, profile in profiles.items():
    plt.plot(
        profile["energy"],
        profile["normalized"],
        label=f"{label} photons",
    )

plt.xlabel(r"$g=E_{\rm obs}/E_{\rm em}$")
plt.ylabel("area-normalized flux")
plt.xlim(0.4, 1.3)
plt.ylim(bottom=0.0)
plt.legend(frameon=False)
plt.tight_layout()

plt.savefig(
    "outputs/convergence_tests/"
    "photon_number_convergence.png",
    dpi=250,
)

plt.close()