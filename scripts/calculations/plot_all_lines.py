import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl


def r_isco(a):
    z1 = 1 + (((1 - a * a) ** (1. / 3.)) * (((1 + a) ** (1. / 3.)) + ((1 - a) ** (1. / 3.))))
    z2 = ((3 * a * a) + (z1 * z1)) ** 0.5

    if a < 0:
        return 3 + z2 + (((3 - z1) * (3 + z1 + (2. * z2))) ** 0.5)

    return 3 + z2 - (((3 - z1) * (3 + z1 + (2. * z2))) ** 0.5)

def efficiency(a):
    r = r_isco(a)
    num = r**2 - 2*r + a*np.sqrt(r)
    den = r * np.sqrt(r**2 - 3*r + 2*a*np.sqrt(r))
    return 1.0 - num / den


def hd_from_mdot(a, mdot):
    return 3.0 * mdot / efficiency(a)


# ------------------
# User settings
# ------------------

a = 0.9

h = 6.0
disk_a_str = "0.9"
disk_i_str = "0.5" #"0.9659258" #"0.8660" #"0.9659258" # #"0.5"

emiss_dir = (
    "/deac/phy/cardenasGrp/cougig23/fenrir_reflection/software/fenrir_rt/"
    "outputs/emissivity_plots/a0p9_h6p0"
)

disk_dir = (
    "/deac/phy/cardenasGrp/cougig23/fenrir_reflection/software/fenrir_rt/"
    f"outputs/lineprof_disk_3/a{disk_a_str}_i{disk_i_str}"
)

out_png = f"outputs/lineprof_disk_3/a{disk_a_str}_i{disk_i_str}_{h}line_pr.png"

n_energy_bins = 100
cats = [0, 1, 2, 3]


# ------------------
# Grids and zoom info
# ------------------

r_in_vals = [r_isco(a), 10.]#, 30.]
r_out_vals = [10., 30.]#, 100.]

total_image_lengths = np.array([30., 70.])#, 210.])
solid_ang_correct = (total_image_lengths / total_image_lengths[-1]) ** 2.

energy_bins = np.linspace(0.002, 2.002, n_energy_bins + 1)
mid_energy = 0.5 * (energy_bins[1:] + energy_bins[:-1])


def load_emissivity(cat):
    emiss_file = os.path.join(emiss_dir, f"test_corona_test_hist{cat}.npy")

    em = np.load(emiss_file, allow_pickle=True)

    lp_radii = np.asarray(em[0][0], dtype=float).ravel()
    lp_flux = np.asarray(em[0][1], dtype=float).ravel()

    good = np.isfinite(lp_radii) & np.isfinite(lp_flux)
    lp_radii = lp_radii[good]
    lp_flux = lp_flux[good]

    order = np.argsort(lp_radii)
    lp_radii = lp_radii[order]
    lp_flux = lp_flux[order]

    return lp_radii, lp_flux

def emissivity_for_rays(lp_radii, lp_flux, spec_radius):
    rad_indices = np.searchsorted(lp_radii, spec_radius, side="right") - 1
    rad_indices = np.clip(rad_indices, 0, len(lp_flux) - 1)

    return lp_flux[rad_indices]

# GitHub exact radial lookup
def emissivity_original(lp_radii, lp_flux, spec_radius):
    idx = np.searchsorted(lp_radii, spec_radius)
    idx = np.clip(idx, 0, len(lp_flux) - 1)
    return lp_flux[idx]

# physically intuitive lower-edge bin lookup
def emissivity_containing_bin(lp_radii, lp_flux, spec_radius):
    idx = np.searchsorted(lp_radii, spec_radius, side="right") - 1
    idx = np.clip(idx, 0, len(lp_flux) - 1)
    return lp_flux[idx]

def emissivity_weight(lp_radii, lp_flux, spec_radius, mode="local"):
    # Treat lp_radii as lower bin edges, because emissivity_calc_auto saves binLimArray[:-1]
    edges = np.asarray(lp_radii, dtype=float)
    flux = np.asarray(lp_flux, dtype=float)

    ratio = np.median(edges[1:] / edges[:-1])
    upper_edges = np.r_[edges[1:], edges[-1] * ratio]

    idx = np.searchsorted(upper_edges, spec_radius, side="right")
    idx = np.clip(idx, 0, len(flux) - 1)

    eps = flux[idx]
    r_lo = edges[idx]
    r_hi = upper_edges[idx]
    dr = r_hi - r_lo
    r_mid = np.sqrt(r_lo * r_hi)

    if mode == "local":
        return eps

    if mode == "times_dr":
        return eps * dr

    if mode == "divide_dr":
        return eps / dr

    if mode == "times_r":
        return eps * r_mid

    if mode == "divide_r":
        return eps / r_mid

    if mode == "annulus":
        return eps * (2.0 * np.pi * r_mid * dr)

    if mode == "per_log_r":
        return eps * r_mid * np.log(r_hi / r_lo)

    raise ValueError(f"Unknown radial weighting mode: {mode}")



def make_line_profile(cat):
    lp_radii, lp_flux = load_emissivity(cat)

    line_profile = np.zeros(n_energy_bins)

    #for zoom, r_in, r_out, correction in zip([1, 2, 3], r_in_vals, r_out_vals, solid_ang_correct):
    for zoom, r_in, r_out, correction in zip([1, 2], r_in_vals, r_out_vals, solid_ang_correct):
        disk_file = os.path.join(
            disk_dir,
            f"zoom{zoom}",
            f"disk_zoom{zoom}_a{disk_a_str}_i{disk_i_str}_cat{cat}.npy",
        )

        disk_data = np.load(disk_file)

        g_ratio = disk_data[2]
        projected_radius = disk_data[8]

        cut = (
            (projected_radius >= r_in)
            & (projected_radius < r_out)
            & np.isfinite(projected_radius)
            & np.isfinite(g_ratio)
            & (g_ratio > energy_bins[0])
            & (g_ratio < energy_bins[-1])
        )

        spec_radius = projected_radius[cut]
        spec_energy = g_ratio[cut]

        #photon_lp_flux = emissivity_for_rays(lp_radii, lp_flux, spec_radius)
        #photon_lp_flux = emissivity_original(lp_radii, lp_flux, spec_radius)
        photon_lp_flux = emissivity_weight(
            lp_radii,
            lp_flux,
            spec_radius,
            mode="divide_dr",
        )

        #indiv_flux = (spec_energy ** 3.) * (spec_radius ** -3.) * correction
        indiv_flux = (spec_energy ** 3.) * photon_lp_flux * correction
        #indiv_flux = (spec_energy ** 3.) * correction

        line_profile += np.histogram(
            spec_energy,
            bins=energy_bins,
            weights=indiv_flux,
        )[0]


    return line_profile


# ------------------
# Plot
# ------------------


plot_order = [3, 2, 1, 0]  # thin to thick
# ------------------
# Plot
# ------------------

pl.figure(figsize=(10., 10.))

mdot_vals = {
    3: 0.0,
    2: 0.1,
    1: 0.2,
    0: 0.3,
}

h0_vals = {
    cat: hd_from_mdot(a, mdot)
    for cat, mdot in mdot_vals.items()
}

print("Expected disk thickness values for this spin:")
for cat in plot_order:
    print(f"cat{cat}: mdot={mdot_vals[cat]}  hd={h0_vals[cat]:.6f}")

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

profiles = {}

for cat in plot_order:
    profiles[cat] = make_line_profile(cat)
    
for cat in plot_order:
    line_profile = profiles[cat] / np.max(profiles[3])

    pl.plot(
        mid_energy,
        line_profile,
        color=colors[cat],
        linewidth=2.5,
        label=labels[cat],
    )

pl.xlabel(r"$g \equiv E_{\rm obs} / E_{\rm em}$")
pl.ylabel(r"$\Phi$ [Arbitrary Units]")

pl.xlim([0.0, 1.5])
pl.ylim([0.0, 1.5])

pl.legend(frameon=False)
pl.tight_layout()

os.makedirs(os.path.dirname(out_png), exist_ok=True)
pl.savefig(out_png, dpi=250)
pl.close()

print(f"Saved {out_png}")