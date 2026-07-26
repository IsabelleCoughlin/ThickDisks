import numpy as np
import matplotlib.pyplot as plt


files = {
    "cat3": (
        "outputs/convergence_tests/"
        "profile_img80_N2000_e1000000_bins150_energy81_cat3.npz"
    ),
    "cat2": (
        "outputs/convergence_tests/"
        "profile_img80_N2000_e1000000_bins150_energy81_cat2.npz"
    ),
    "cat1": (
        "outputs/convergence_tests/"
        "profile_img80_N2000_e1000000_bins150_energy81_cat1.npz"
    ),
    "cat0": (
        "outputs/convergence_tests/"
        "profile_img80_N2000_e1000000_bins150_energy81_cat0.npz"
    ),
    
}

plt.figure(figsize=(8, 5))

for label, filename in files.items():
    data = np.load(filename)

    energy = np.asarray(data["energy"], dtype=float)
    flux = np.asarray(data["flux"], dtype=float)

    peak_normalized_flux = flux / np.max(flux)

    plt.plot(
        energy,
        peak_normalized_flux,
        #where="mid",
        label=label,
    )

    print(label)
    print("  number of bins:", len(energy))
    print("  total flux:", float(data["total_flux"]))
    print("  centroid:", float(data["centroid_g"]))
    print("  reported peak center:", float(data["peak_g"]))

plt.xlabel(r"$g=E_{\rm obs}/E_{\rm em}$")
plt.ylabel("peak-normalized line flux")
plt.xlim(0.4, 1.3)
plt.ylim(0.0, 1.05)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(
    "outputs/convergence_tests/"
    "thickness_comparison.png",
    dpi=250,
)
plt.show()

'''
import numpy as np
import matplotlib.pyplot as plt


files = {
    "size 80, N=2000, bins=50": (
        "outputs/convergence_tests/num_radial_bins/profile_img80_N2000_e1000000_bins50.npz"
    ),
    "size 80, N=2000, bins=100": (
        "outputs/convergence_tests/num_radial_bins/profile_img80_N2000_e1000000_bins100.npz"
    ),
    "size 80, N=2000, bins=150": (
        "outputs/convergence_tests/num_radial_bins/profile_img80_N2000_e1000000_bins150.npz"
    ),
}

profiles = {}

for label, filename in files.items():
    data = np.load(filename)

    energy = np.asarray(data["energy"], dtype=float)
    flux = np.asarray(data["flux"], dtype=float)

    dg = np.gradient(energy)
    area = np.sum(flux * dg)

    profiles[label] = {
        "energy": energy,
        "flux": flux,
        "area": area,
        "area_norm": flux / area,
        "peak_norm": flux / np.max(flux),
    }

    print()
    print(label)
    print("  safe rmax:", float(data["safe_rmax"]))
    print("  total flux:", area)
    print("  peak g:", float(data["peak_g"]))
    print("  centroid g:", float(data["centroid_g"]))


# Largest screen is the reference.
reference_label = "size 80, N=2000, bins=150"
reference = profiles[reference_label]

for label, profile in profiles.items():
    if label == reference_label:
        continue

    if not np.allclose(
        profile["energy"],
        reference["energy"],
    ):
        raise ValueError("Profiles do not use the same energy grid.")

    energy = profile["energy"]
    dg = np.gradient(energy)

    l1_shape_difference = np.sum(
        np.abs(
            profile["area_norm"]
            - reference["area_norm"]
        )
        * dg
    )

    peak_normalized_mae = np.mean(
        np.abs(
            profile["peak_norm"]
            - reference["peak_norm"]
        )
    )

    peak_normalized_max = np.max(
        np.abs(
            profile["peak_norm"]
            - reference["peak_norm"]
        )
    )

    relative_flux_difference = (
        profile["area"] / reference["area"] - 1.0
    )

    print()
    print(label, "versus", reference_label)
    print(
        "  relative total-flux difference:",
        relative_flux_difference,
    )
    print(
        "  L1 area-normalized shape difference:",
        l1_shape_difference,
    )
    print(
        "  peak-normalized MAE:",
        peak_normalized_mae,
    )
    print(
        "  peak-normalized maximum difference:",
        peak_normalized_max,
    )


plt.figure(figsize=(7, 5))

for label, profile in profiles.items():
    plt.plot(
        profile["energy"],
        profile["peak_norm"],
        label=label,
    )

plt.xlabel(r"$g=E_{\rm obs}/E_{\rm em}$")
plt.ylabel("peak-normalized flux")
plt.xlim(0.4, 1.3)
plt.ylim(bottom=0.0)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(
    "outputs/convergence_tests/radial_bins_convergence.png",
    dpi=250,
)
plt.close()
'''