import numpy as np
import numpy.ma as mask
import matplotlib.pyplot as pl
import matplotlib
import csv
import sys


def rIsco(a):
    z1 = 1 + (((1 - (a * a)) ** (1. / 3.)) * (((1 + a) ** (1. / 3.)) + ((1 - a) ** (1. / 3.))))
    z2 = ((3 * (a * a)) + (z1 * z1)) ** 0.5
    rOut = 3 + z2 - (((3 - z1) * (3 + z1 + (2. * z2))) ** 0.5)
    return rOut


a = 0.0
emPower = -3.
nEnergyBins = 50

filePath = "/deac/phy/cardenasGrp/cougig23/fenrir_reflection/software/fenrir_rt/outputs/lineprof_disk_2/a0.0_i0.5/"

rInVals = [rIsco(a), 10., 30.]
rOutVals = [10., 30., 100.]
solidAngCorrect = [(1. / 49.), (1. / 9.), 1.]

energyBins = np.linspace(0.002, 2.002, nEnergyBins + 1)
midEnergy = (energyBins[1:] + energyBins[:-1]) / 2.

def make_line_profile(cat):
    emiss_file = (
        "/deac/phy/cardenasGrp/cougig23/fenrir_reflection/software/fenrir_rt/"
        f"outputs/emissivity_plots/a0p0_h3p0/test_corona_test_hist{cat}.npy"
    )

    em = np.load(emiss_file, allow_pickle=True)

    em = np.load(emiss_file, allow_pickle=True)

    print("em type:", type(em))
    print("em shape:", np.shape(em))
    print("em[0] shape:", np.shape(em[0]))
    print("em[0][0] shape:", np.shape(em[0][0]))
    print("em[0][1] shape:", np.shape(em[0][1]))

    em_rho = np.asarray(em[0][0], dtype=float)
    em_flux = np.asarray(em[0][1], dtype=float)

    fileNames = [
        filePath + f"zoom1/disk_zoom1_a0.0_i0.5_cat{cat}.npy",
        filePath + f"zoom2/disk_zoom2_a0.0_i0.5_cat{cat}.npy",
        filePath + f"zoom3/disk_zoom3_a0.0_i0.5_cat{cat}.npy",
    ]

    lineProfile = np.zeros(nEnergyBins)

    for diskFile, rIn, rOut, correction in zip(fileNames, rInVals, rOutVals, solidAngCorrect):
        diskData = np.load(diskFile)

        gRatio = diskData[2]
        projectedRadius = diskData[8]

        iRcut = np.where(
            np.logical_and(projectedRadius >= rIn, projectedRadius < rOut)
        )

        specRadius = projectedRadius[iRcut]
        specEnergy = gRatio[iRcut]

        em_at_ray = np.interp(
            specRadius,
            em_rho,
            em_flux,
            left=0.0,
            right=0.0,
        )

        indivFlux = (specEnergy ** 3.) * em_at_ray * correction

        lineProfile += np.histogram(
            specEnergy,
            bins=energyBins,
            weights=indivFlux
        )[0]

    return lineProfile


def make_line_profile_2(cat):
    fileNames = [
        filePath + f"zoom1/disk_zoom1_a0.0_i0.5_cat{cat}.npy",
        filePath + f"zoom2/disk_zoom2_a0.0_i0.5_cat{cat}.npy",
        filePath + f"zoom3/disk_zoom3_a0.0_i0.5_cat{cat}.npy",
    ]

    lineProfile = np.zeros(nEnergyBins)

    for diskFile, rIn, rOut, correction in zip(fileNames, rInVals, rOutVals, solidAngCorrect):
        diskData = np.load(diskFile)

        x = diskData[0]
        y = diskData[1]
        gRatio = diskData[2]
        time = diskData[3]
        radius = diskData[4]
        theta = diskData[5]
        phi = diskData[6]
        scaleHeight = diskData[7]
        projectedRadius = diskData[8]

        iRcut = np.where(
            np.logical_and(projectedRadius >= rIn, projectedRadius < rOut)
        )

        specRadius = projectedRadius[iRcut]
        specEnergy = gRatio[iRcut]

        #indivFlux = (specEnergy ** 3.) * (specRadius ** emPower) * correction
        lineProfile += np.histogram(
            specEnergy,
            bins=energyBins,
            weights=indivFlux
        )[0]

    return lineProfile


pl.figure(figsize=(10., 10.))

colors = ["k", "tab:blue", "tab:orange", "tab:green"]
linestyles = ["-", "--", "-.", ":"]

for cat in range(4):
    lineProfile = make_line_profile(cat)

    norm = np.sum(lineProfile)
    if norm > 0:
        lineProfile = lineProfile / norm

    pl.plot(
        midEnergy,
        lineProfile,
        color=colors[cat],
        linestyle=linestyles[cat],
        linewidth=2,
        label=f"cat{cat}",
    )

pl.xlabel(r"$g \equiv E_{\rm obs} / E_{\rm em}$")
pl.ylabel(r"$\Phi$ [Arbitrary Units]")
pl.xlim([0.1, 2.])
pl.legend(frameon=False)

pl.tight_layout()
pl.savefig("line_profile_all_cats_5.png", dpi=200)
pl.show()