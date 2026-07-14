import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

outfile = sys.argv[1]
a = float(sys.argv[2])
files = sys.argv[3:]

def rIsco(a):
	z1 = 1 + (((1-(a*a))**(1./3.))*(((1+a)**(1./3.))+((1-a)**(1./3.))))
	z2 = ((3*(a*a))+(z1*z1))**0.5
	rOut = 3+z2-(((3-z1)*(3+z1+(2.*z2)))**0.5)
	return rOut


# plotting extras
titles = [
    r"$\dot{M}/\dot{M}_{Edd}=0.0$",
    r"$\dot{M}/\dot{M}_{Edd}=0.1$",
    r"$\dot{M}/\dot{M}_{Edd}=0.2$",
    r"$\dot{M}/\dot{M}_{Edd}=0.3$",
]


levels = [
    [8, 12, 16, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 72, 74],
    [8, 12, 16, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 72, 74],
    [10, 15, 20, 25, 30, 35],
    [10, 15, 20, 25, 30, 35],
]

# compute risco for limiting inner value of rho
rIsco_val = rIsco(a)

fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)

all_logg = []
payloads = []

# unpack all the data
for f in files:
    data = np.load(f)

    x = data[0]
    y = data[1]
    g = data[2]
    rho = data[8]

    # make sure rho is in the limits
    good = (np.isfinite(x) & np.isfinite(y) & np.isfinite(g) & (rho >= rIsco_val) & (rho <= 30) & (g > 0))
    logg = np.log10(g)
    payloads.append((x, y, logg, rho, good))
    all_logg.append(logg[good])

# reorder from input order [0.3, 0.2, 0.1, 0.0]
order = [3, 2, 1, 0]
payloads = [payloads[i] for i in order]

# plot all the data with 
last_sc = None
for ax, title, payload, level in zip(axes.flat, titles, payloads, levels):
    x, y, logg, rho, good = payload

    last_sc = ax.scatter(
        x[good],
        y[good],
        c=logg[good],
        s=1,
        cmap="gist_rainbow",
        vmin=-0.30,
        vmax=0.10,
        rasterized=True,
    )

    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.set_xlabel(r"$x\ [r_g]$")
    ax.set_ylabel(r"$y\ [r_g]$")

    cs = ax.tricontour(
        x[good], y[good], rho[good],
        levels=level,
        colors="k",
        linewidths=0.6,
        alpha=0.75,
    )

    ax.clabel(cs, inline=True, fontsize=7, fmt=r"%d $r_g$")

fig.colorbar(
    last_sc,
    ax=axes.ravel().tolist(),
    label=r"$\log_{10}(g)$"
)
fig.savefig(outfile, dpi=250)