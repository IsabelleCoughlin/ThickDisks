import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

infile = sys.argv[1]
outfile = sys.argv[2]

data = np.load(infile, allow_pickle=True)

rho = np.array(data[0][0], dtype=float)
flux = np.array(data[0][1], dtype=float)
delta = np.array(data[0][2], dtype=float)
spin = float(data[1])
height = float(data[2])

good = np.isfinite(rho) & np.isfinite(flux) & (rho > 0) & (flux > 0)

plt.figure(figsize=(7, 5))
plt.loglog(rho[good], flux[good], color="black", lw=2)
plt.xlabel(r"$\rho\ [r_g]$")
plt.ylabel("Irradiation / emissivity flux")
plt.title(f"a={spin}, h={height}")
plt.tight_layout()
plt.savefig(outfile, dpi=200)
