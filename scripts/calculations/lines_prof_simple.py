import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Usage:
# python line_profile_onefile.py out.png disk_cat.npy emissivity_hist.npy spin

outfile = sys.argv[1]
disk_file = sys.argv[2]
emiss_file = sys.argv[3]
a = float(sys.argv[4])

def r_isco(a):
    z1 = 1.0 + (1.0 - a*a)**(1.0/3.0) * (
        (1.0 + a)**(1.0/3.0) + (1.0 - a)**(1.0/3.0)
    )
    z2 = (3.0*a*a + z1*z1)**0.5
    if a < 0:
        return 3.0 + z2 + ((3.0 - z1) * (3.0 + z1 + 2.0*z2))**0.5
    return 3.0 + z2 - ((3.0 - z1) * (3.0 + z1 + 2.0*z2))**0.5

disk = np.load(disk_file, allow_pickle=True)
em = np.load(emiss_file, allow_pickle=True)

g = np.asarray(disk[2], dtype=float)
rho = np.asarray(disk[8], dtype=float)

em_rho = np.asarray(em[0][0], dtype=float)
em_flux = np.asarray(em[0][1], dtype=float)

lineProfile = np.zeros(nEnergyBins)


local_emiss = np.interp(rho, em_rho, em_flux, left=0.0, right=0.0)

r_in = r_isco(a)
r_out = 100.0 # increase to 100

#indivFlux = (specEnergy**3.)*(specRadius**emPower)*correction
#lineProfile = lineProfile + (np.histogram(specEnergy, bins = energyBins, weights = indivFlux))[0]

weights = local_emiss * g**3

bins = np.linspace(0.0, 2.0, 300)
hist, edges = np.histogram(g, bins=bins, weights=weights)
centers = 0.5 * (edges[:-1] + edges[1:])

#if hist.max() > 0:
#    hist = hist / hist.max()

plt.figure(figsize=(7, 5))
plt.plot(centers, hist, color="k", lw=2)
plt.xlabel(r"$g = E_{\rm obs}/E_{\rm em}$")
plt.ylabel("Normalized line flux")
plt.xlim(0, 2)
#plt.ylim(0, 1.05)
plt.tight_layout()
plt.savefig(outfile, dpi=250)