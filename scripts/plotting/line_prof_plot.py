import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
import sys

# Usage:
# python plot_lineprofiles_from_txt.py output.png line0.txt line1.txt line2.txt line3.txt

outPlot = sys.argv[1]
files = sys.argv[2:]


# Create the grid of energy
nEnergyBins = 4096
relxillEmin = 0.00035
relxillEmax = 2000.0
#nEnergyBins = 800
#energyBins = np.linspace(0.0, 1.5, nEnergyBins + 1)
#midEnergy = 0.5 * (energyBins[1:] + energyBins[:-1])

#nEnergyBins = 400
#energyBins = np.linspace(0., 2., nEnergyBins+1)
#midEnergy = (energyBins[1:] + energyBins[:-1])/2.

energyBins = 10.**np.linspace(np.log10(relxillEmin), np.log10(relxillEmax), nEnergyBins+1)
midEnergy = (energyBins[1:] + energyBins[:-1])/2.

labels = [
	r"$\dot{M}/\dot{M}_{Edd}=0.3$",
	r"$\dot{M}/\dot{M}_{Edd}=0.2$",
	r"$\dot{M}/\dot{M}_{Edd}=0.1$",
	r"$\dot{M}/\dot{M}_{Edd}=0.0$",
]

profiles = []

i = 0
while (i < len(files)):
	lineProfile = np.loadtxt(files[i])
	profiles.append(lineProfile)
	i += 1

thinPeak = np.max(profiles[3])   # cat3 / Mdot=0.0

pl.figure(figsize=(7.,5.))

i = 0
while (i < len(profiles)):
	lineProfile = profiles[i] / thinPeak

	label = labels[i] if i < len(labels) else "profile " + str(i)
	pl.plot(midEnergy, lineProfile, label=label)

	i += 1

pl.xlabel(r"$g = E_{\rm obs}/E_{\rm em}$")
pl.ylabel("Normalized line flux")
pl.xlim([0.,1.5])
pl.ylim([0.,2.0])
pl.legend(frameon=False)
pl.tight_layout()
pl.savefig(outPlot,dpi=250)