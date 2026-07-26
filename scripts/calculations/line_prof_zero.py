import sys
from pathlib import Path

import h5py
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Usage:
#
# python compare_fenrir_lineaart.py \
#     comparison.png \
#     0.0001 \
#     103 \
#     disk_cat0.npy \
#     disk_cat1.npy \
#     disk_cat2.npy \
#     disk_cat3.npy
#
# Only disk_cat3.npy, corresponding to mdot = 0, is used in this
# direct LineAART comparison.
# ----------------------------------------------------------------------

if len(sys.argv) < 8:
    raise SystemExit(
        "Usage:\n"
        "python compare_fenrir_lineaart.py "
        "out.png spin r_out "
        "disk_cat0.npy disk_cat1.npy disk_cat2.npy disk_cat3.npy"
    )

outfile = sys.argv[1]
a = float(sys.argv[2])
r_out = float(sys.argv[3])

disk_files = sys.argv[4:8]

# In your ordering, category 3 is the zero-thickness disk.
fenrir_thin_file = disk_files[3]
img_size = 80


# ----------------------------------------------------------------------
# Matching LineAART line-profile file
# ----------------------------------------------------------------------

lineaart_file = Path(
    "/deac/phy/cardenasGrp/cougig23/LineAART/"
    "Results_Examples_Part1/"
    "SpectraData111_a_0.0001_i_60/"
    "LineProfile111_a_0.0001_i_60_"
    "subkep_1.0_Br_1.0_Bphi_1.0_"
    "sig_3_r0_inf_Es_1.0_"
    "rmin_isco_rmax_103.h5"
)

if not lineaart_file.exists():
    raise FileNotFoundError(
        f"Could not find LineAART file:\n{lineaart_file}"
    )

if not Path(fenrir_thin_file).exists():
    raise FileNotFoundError(
        f"Could not find FENRIR disk file:\n{fenrir_thin_file}"
    )


# ----------------------------------------------------------------------
# Read the LineAART profile
# ----------------------------------------------------------------------

# False: compare against direct image n = 0 only
# True: compare against n = 0 + n = 1 + n = 2
use_total_lineaart = False

with h5py.File(lineaart_file, "r") as h5f:
    lp0 = np.asarray(h5f["lp0"][:], dtype=float)
    energy_binwidth = float(h5f["binwidth"][0])

    lineaart_energy = lp0[0]
    lineaart_flux = lp0[1].copy()

    if use_total_lineaart:
        lp1 = np.asarray(h5f["lp1"][:], dtype=float)
        lp2 = np.asarray(h5f["lp2"][:], dtype=float)

        if not (
            np.allclose(lp0[0], lp1[0])
            and np.allclose(lp0[0], lp2[0])
        ):
            raise ValueError(
                "LineAART lp0, lp1, and lp2 do not use identical energy bins."
            )

        lineaart_flux += lp1[1] + lp2[1]


# Reconstruct the exact LineAART histogram edges from its bin centers.
energy_bins = np.concatenate(
    (
        [lineaart_energy[0] - energy_binwidth / 2.0],
        lineaart_energy + energy_binwidth / 2.0,
    )
)

mid_energy = 0.5 * (energy_bins[:-1] + energy_bins[1:])

print("LineAART file:", lineaart_file)
print("LineAART bin width:", energy_binwidth)
print("Number of energy bins:", len(mid_energy))
print("Energy range:", energy_bins[0], energy_bins[-1])


# ----------------------------------------------------------------------
# Kerr ISCO
# ----------------------------------------------------------------------

def r_isco(spin):
    """Prograde/retrograde Kerr ISCO in units of GM/c^2."""

    if not -1.0 <= spin <= 1.0:
        raise ValueError(f"Spin must be between -1 and 1, received {spin}")

    z1 = (
        1.0
        + (1.0 - spin**2) ** (1.0 / 3.0)
        * (
            (1.0 + spin) ** (1.0 / 3.0)
            + (1.0 - spin) ** (1.0 / 3.0)
        )
    )

    z2 = np.sqrt(3.0 * spin**2 + z1**2)

    root = np.sqrt(
        (3.0 - z1)
        * (3.0 + z1 + 2.0 * z2)
    )

    if spin < 0.0:
        return 3.0 + z2 + root

    return 3.0 + z2 - root


def load_emissivity(emiss_file):
    em = np.load(emiss_file, allow_pickle=True)

    em_rho = np.asarray(em[0][0], dtype=float).ravel()
    em_flux = np.asarray(em[0][1], dtype=float).ravel()

    good = np.isfinite(em_rho) & np.isfinite(em_flux)
    em_rho = em_rho[good]
    em_flux = em_flux[good]

    order = np.argsort(em_rho)
    return em_rho[order], em_flux[order]

def check_screen_coverage(
    disk,
    outer_radius,
    radius_index=8,
):
    """
    Check whether the projected disk fits inside the Cartesian image.

    radius_index=8 uses the cylindrical source radius, consistent with
    the radial coordinate used for the emissivity and outer-disk cut.
    """

    g = np.asarray(disk[2], dtype=float).ravel()
    radius = np.asarray(
        disk[radius_index],
        dtype=float,
    ).ravel()

    n_side = int(round(np.sqrt(radius.size)))

    if n_side * n_side != radius.size:
        raise ValueError(
            f"{radius.size} rays cannot be reshaped into a square image."
        )

    g_grid = g.reshape(n_side, n_side)
    radius_grid = radius.reshape(n_side, n_side)

    sides = {
        "bottom": (radius_grid[0, :], g_grid[0, :]),
        "top": (radius_grid[-1, :], g_grid[-1, :]),
        "left": (radius_grid[:, 0], g_grid[:, 0]),
        "right": (radius_grid[:, -1], g_grid[:, -1]),
    }

    side_minima = {}

    for side_name, (side_radius, side_g) in sides.items():
        good = (
            np.isfinite(side_radius)
            & np.isfinite(side_g)
            & (side_g > 0.0)
        )

        finite_fraction = np.mean(good)

        if not np.any(good):
            raise ValueError(
                f"No valid rays were found on the {side_name} boundary."
            )

        side_minimum = np.min(side_radius[good])
        side_minima[side_name] = side_minimum

        print(
            f"{side_name:>6} boundary: "
            f"finite fraction={finite_fraction:.6f}, "
            f"minimum source radius={side_minimum:.6f}"
        )

    safe_rmax = min(side_minima.values())

    print("Requested disk outer radius:", outer_radius)
    print("Fully covered radius:", safe_rmax)
    print("Coverage passed:", safe_rmax >= outer_radius)

    return safe_rmax
# ----------------------------------------------------------------------
# Construct FENRIR profile
# ----------------------------------------------------------------------

def make_fenrir_line_profile(
    disk_file,
    spin,
    outer_radius,
    bins,
    img_size,
    q=3.0,
):
    """
    Construct a line profile using

        emissivity(r) proportional to r^(-q)
        observed intensity proportional to emissivity * g^3.
    """


    disk = np.load(disk_file, allow_pickle=True)

    safe_rmax = check_screen_coverage(
        disk=disk,
        outer_radius=outer_radius,
        radius_index=8,
    )

    if safe_rmax < outer_radius:
        raise ValueError(
            f"The screen does not fully cover r={outer_radius}. "
            f"It safely covers only r={safe_rmax:.4f}."
        )


    # FENRIR output-array locations used in your existing script.
    g = np.asarray(disk[2], dtype=float).ravel()
    radius = np.asarray(disk[8], dtype=float).ravel()

    if g.shape != radius.shape:
        raise ValueError(
            f"g and radius have different shapes: "
            f"{g.shape} versus {radius.shape}"
        )

    inner_radius = r_isco(spin)
 
    emiss_file = Path("/deac/phy/cardenasGrp/cougig23/fenrir_reflection/software/fenrir_rt/outputs/emissivity_plots/a0p0_h3p0_N500000_bins_50_mdot/test_corona_test_hist3.npy")
    em_rho, em_flux = load_emissivity(emiss_file)

    emissivity_rmin = np.min(em_rho)
    emissivity_rmax = np.max(em_rho)

    print("Disk radial range:")
    print("   inner radius:", inner_radius)
    print("   outer radius:", outer_radius)

    print("Emissivity radial range:")
    print("   minimum:", emissivity_rmin)
    print("   maximum:", emissivity_rmax)

    #if emissivity_rmax < outer_radius:
    #    raise ValueError(
    #        "The emissivity profile does not reach the disk outer radius. "
    #        f"Emissivity ends at r={emissivity_rmax}, "
    #        f"but the disk extends to r={outer_radius}. "
    #        "Use a larger emissivity grid or reduce outer_radius."
    #   )

    #if emissivity_rmin > inner_radius:
    #    print(
    #        "Warning: the emissivity grid begins outside the disk inner radius. "
    #        f"Emissivity starts at r={emissivity_rmin}, "
    #        f"while the disk begins at r={inner_radius}."
    #    )

    valid = (
        np.isfinite(g)
        & np.isfinite(radius)
        & (g >= bins[0])
        & (g < bins[-1])
        & (radius >= inner_radius)
        & (radius <= outer_radius)
        & (radius >= emissivity_rmin)
        & (radius <= emissivity_rmax)
    )

    spec_g = g[valid]
    spec_radius = radius[valid]

    if spec_g.size == 0:
        raise ValueError(
            "No FENRIR rays passed the energy and radial cuts."
        )

    local_emissivity = np.interp(
        spec_radius,
        em_rho,
        em_flux,
    )

    n_side = int(round(np.sqrt(g.size)))
    pixel_width = img_size / n_side
    pixel_area = pixel_width**2

    weights = (
        local_emissivity
        * spec_g**3
        * pixel_area
    )

    #weights = local_emissivity * spec_g**3

    hist, _ = np.histogram(
        spec_g,
        bins=bins,
        weights=weights,
    )

    # Match LineAART's conversion from integrated bin weight
    # to flux density per unit g.
    bin_widths = np.diff(bins)
    hist = hist / bin_widths

    print("FENRIR input rays:", g.size)
    print("FENRIR selected rays:", spec_g.size)
    print("ISCO:", inner_radius)
    print("Outer radius:", outer_radius)
    print("Selected radius range:",
          np.min(spec_radius),
          np.max(spec_radius))
    print("Selected g range:",
          np.min(spec_g),
          np.max(spec_g))

    return hist


fenrir_flux = make_fenrir_line_profile(
    disk_file=fenrir_thin_file,
    spin=a,
    outer_radius=30.0,#100.0,#r_out,
    bins=energy_bins,
    img_size=img_size,
    q=3.0
)


# ----------------------------------------------------------------------
# Normalize both profiles independently to maximum = 1
# ----------------------------------------------------------------------

fenrir_max = np.nanmax(fenrir_flux)
lineaart_max = np.nanmax(lineaart_flux)

if not np.isfinite(fenrir_max) or fenrir_max <= 0.0:
    raise ValueError(
        f"Invalid FENRIR profile maximum: {fenrir_max}"
    )

if not np.isfinite(lineaart_max) or lineaart_max <= 0.0:
    raise ValueError(
        f"Invalid LineAART profile maximum: {lineaart_max}"
    )

fenrir_norm = fenrir_flux / fenrir_max
lineaart_norm = lineaart_flux / lineaart_max


# ----------------------------------------------------------------------
# Quantitative comparison
# ----------------------------------------------------------------------

difference = fenrir_norm - lineaart_norm

mean_absolute_difference = np.mean(np.abs(difference))
maximum_absolute_difference = np.max(np.abs(difference))

print("Mean absolute normalized difference:",
      mean_absolute_difference)
print("Maximum absolute normalized difference:",
      maximum_absolute_difference)


# ----------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(
    mid_energy,
    fenrir_norm,
    linewidth=2,
    label="fenrir",
)

lineaart_label = (
    "lineaart total"
    if use_total_lineaart
    else "lineaart n=0"
)

ax.plot(
    lineaart_energy,
    lineaart_norm,
    linewidth=2,
    linestyle="--",
    label=lineaart_label,
)

ax.set_xlabel(r"$g = E_{\rm obs}/E_{\rm em}$")
ax.set_ylabel("normalized flux")
ax.set_xlim(0.0, 1.5)
ax.set_ylim(bottom=0.0)
ax.legend(frameon=False)

fig.tight_layout()
fig.savefig(outfile, dpi=250)
plt.close(fig)

print("Saved:", outfile)

#np.savez(
#    "profile_img80_N2000_mdps.npz",
#    energy=mid_energy,
#    flux=fenrir_flux,
##    img_size=img_size,
#    n_side=n_side,
#    safe_rmax=safe_rmax,
#)