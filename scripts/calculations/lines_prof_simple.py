import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Usage:
# python line_profile_onefile.py out.png spin r_out \
#   disk_cat0.npy disk_cat1.npy disk_cat2.npy disk_cat3.npy \
#   hist0.npy hist1.npy hist2.npy hist3.npy

outfile = sys.argv[1]
a = float(sys.argv[2])
r_out = float(sys.argv[3])

disk_files = sys.argv[4:8]
emiss_files = sys.argv[8:12]

n_energy_bins = 20
energy_bins = np.linspace(0.0, 2.0, n_energy_bins + 1)
mid_energy = 0.5 * (energy_bins[1:] + energy_bins[:-1])


def r_isco(a):
    z1 = 1.0 + (1.0 - a*a)**(1.0/3.0) * (
        (1.0 + a)**(1.0/3.0) + (1.0 - a)**(1.0/3.0)
    )
    z2 = (3.0*a*a + z1*z1)**0.5
    if a < 0:
        return 3.0 + z2 + ((3.0 - z1) * (3.0 + z1 + 2.0*z2))**0.5
    return 3.0 + z2 - ((3.0 - z1) * (3.0 + z1 + 2.0*z2))**0.5


def load_emissivity(emiss_file):
    em = np.load(emiss_file, allow_pickle=True)

    em_rho = np.asarray(em[0][0], dtype=float).ravel()
    em_flux = np.asarray(em[0][1], dtype=float).ravel()

    good = np.isfinite(em_rho) & np.isfinite(em_flux)
    em_rho = em_rho[good]
    em_flux = em_flux[good]

    order = np.argsort(em_rho)
    return em_rho[order], em_flux[order]


def make_line_profile(cat, disk_file, emiss_file):
    disk = np.load(disk_file, allow_pickle=True)

    g = np.asarray(disk[2], dtype=float)
    rho = np.asarray(disk[8], dtype=float)

    em_rho, em_flux = load_emissivity(emiss_file)

    cut = (
        (rho >= r_isco(a))
        & (rho < r_out)
        & np.isfinite(rho)
        & np.isfinite(g)
        & (g > energy_bins[0])
        & (g < energy_bins[-1])
    )

    spec_energy = g[cut]
    spec_radius = rho[cut]

  
    idx = np.searchsorted(em_rho, spec_radius)
    idx = np.clip(idx, 0, len(em_flux) - 1)

    local_emiss = spec_radius ** (-3.0)

    #local_emiss = em_flux[idx]
    #local_emiss = np.interp(
    #    spec_radius,
    #    em_rho,
    #    em_flux,
    #    left=em_flux[0],
    #    right=em_flux[-1],
    #)
    
    weights = local_emiss * (spec_energy ** 3.0)
    
    hist = np.histogram(
        spec_energy,
        bins=energy_bins,
        weights=weights,
    )[0]



    return hist

plot_order = [3, 2, 1, 0]  # thin to thick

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

for cat in range(4):
    profiles[cat] = make_line_profile(cat, disk_files[cat], emiss_files[cat])
    print(cat, "sum =", np.sum(profiles[cat]), "max =", np.max(profiles[cat]))

norm = np.max(profiles[3])

plt.figure(figsize=(7, 5))

for cat in plot_order:
    plt.plot(
        mid_energy,
        profiles[cat] / norm,
        color=colors[cat],
        lw=2,
        label=labels[cat],
    )

plt.xlabel(r"$g = E_{\rm obs}/E_{\rm em}$")
plt.ylabel(r"$\Phi$ [Arbitrary Units]")
plt.xlim(0.0, 1.5)
plt.ylim(bottom=0.0)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(outfile, dpi=250)
