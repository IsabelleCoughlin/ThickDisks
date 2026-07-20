import numpy as np
import numpy.ma as mask
import matplotlib.pyplot as pl
import matplotlib
import csv
import sys

def rIsco(a):
	"""Calculates the inner-most stable circular orbit (or rIsco, in gravitational
	radii Rg) for a given dimensionless spin value. |a| <= 1

	Example: rIsco(0) => 6.0 """

	if type(a) not in [int, float]:
		raise TypeError('Spin must be either a int or float type between -1 and 1, inclusive.')
	
	z1 = 1 + (((1-(a*a))**(1./3.))*(((1+a)**(1./3.))+((1-a)**(1./3.))))
	z2 = ((3*(a*a))+(z1*z1))**0.5
	
	if (a < 0) and (a >= -1):
		rIscoOut = 3+z2+(((3-z1)*(3+z1+(2.*z2)))**0.5)
	elif (a >= 0) and (a <= 1):
		rIscoOut = 3+z2-(((3-z1)*(3+z1+(2.*z2)))**0.5)
	else:
		raise ValueError('Spin value must be between -1 and 1, inclusive.')
	
	return rIscoOut



def writeDataToTextFile(fileName, dataToWrite, numberDataColumns=1):
	if numberDataColumns <= 0:
		raise ValueError('You must have a positive number of data columns to write')
	if type(fileName) != str:
		raise TypeError('File name must be specified with a path string')

	outputToFile = open(fileName,'w')

	if numberDataColumns == 1:
		for i in range(len(dataToWrite)):
			outputToFile.write(str(dataToWrite[i]) + '\n')
	else:
		for i in range(numberDataColumns):
			currentRow = ''
			for j in range(len(dataToWrite[0])):
				currentRow += currentRow + str(dataToWrite[i][j]) + ' '
				outputToFile.write(currentRow[:-1] + '\n')
	outputToFile.close()

def calculateLineProfileContribution(lpFlux, lpRadii, specEnergy, specRadius):#\
	#For each photon in disk file, finding corresponding lpFlux from its cylindrical radius (specRadius) using binary search
	radIndices = np.searchsorted(lpRadii,specRadius,sorter=None)
	photonLPFlux = np.array([lpFlux[radIndices[j]] for j in range(len(radIndices))])
	
	#Creating line profile via histogram
	indivFlux = (specEnergy**3.)*photonLPFlux*correction
	lineProfileContribution = np.histogram(specEnergy, bins = energyBins, weights = indivFlux)[0]
	return lineProfileContribution


a = float(sys.argv[1]) #spin as a float

#Parameter indices to find correct input files
#diskCombinationIndex = sys.argv[2]
#lpCombinationIndex = sys.argv[3]
diskThicknessIndex = sys.argv[2]

#Input directory paths
diskDirectoryPath = sys.argv[3]
lpDirectoryPath = sys.argv[4]

#Output directory path
outDirectoryPath = sys.argv[5]



inDiskFiles = [
	diskDirectoryPath + 'zoom' + str(zoomLevel) + '/disk_zoom' + str(zoomLevel)
	+ '_a0.9_i0.5_cat' + diskThicknessIndex + '.npy'
	for zoomLevel in range(1,3)
]

inLpFile = lpDirectoryPath + 'a0p9_h3p0/test_corona_test_hist' + diskThicknessIndex + '.npy'

print("inDiskFiles:")
for f in inDiskFiles:
	print(f)

print("inLpFile:")
print(inLpFile)

outLineFile = outDirectoryPath + 'line_disk_a0p9_i60_h3_thickness' + diskThicknessIndex + '.txt'


rInVals = [rIsco(a),10.]#,30.]
rOutVals = [10.,30.]#,100.]

#Solid angle correction factors based on size of disk images. Calculated as relative size of solid angle of single pixel, relative largest image
totalImageLengths = np.array([30., 70.])#, 210.])
solidAngCorrect = (totalImageLengths/totalImageLengths[-1])**2.


nEnergyBins = 4096
relxillEmin = 0.00035
relxillEmax = 2000.0
energyBins = 10.**np.linspace(np.log10(relxillEmin), np.log10(relxillEmax), nEnergyBins+1)
deltaE = energyBins[1:]-energyBins[:-1]
midEnergy = (energyBins[1:] + energyBins[:-1])/2.
#nEnergyBins = 800
#energyBins = np.linspace(0.0, 1.5, nEnergyBins + 1)
#midEnergy = 0.5 * (energyBins[1:] + energyBins[:-1])



lpData = np.load(inLpFile, allow_pickle=True)
lpRadii = lpData[0][0]
lpFlux = lpData[0][1]


lineProfile = np.zeros(nEnergyBins)

for i in range(len(inDiskFiles)):
	diskFile = inDiskFiles[i]
	rIn = rInVals[i]
	rOut = rOutVals[i]
	correction = solidAngCorrect[i]

	#Unpacking data from disk transform data
	diskData = np.load(diskFile, allow_pickle=True)
	x = diskData[0]
	y = diskData[1]
	gRatio = diskData[2]
	time = diskData[3]
	radius = diskData[4]
	theta = diskData[5]
	phi = diskData[6]
	scaleHeight = diskData[7]
	projectedRadius = diskData[8]

	#Creating index array for disk data within range between rIn and rOut
	iRcut = np.where(np.logical_and(projectedRadius >= rIn,projectedRadius < rOut))

	#Creating arrays with radius cut from iRcut
	specRadius = projectedRadius[iRcut]
	specEnergy = gRatio[iRcut]

	lineProfile = lineProfile + calculateLineProfileContribution(lpFlux,lpRadii,specEnergy,specRadius)


lineProfile = lineProfile*deltaE


writeDataToTextFile(outLineFile,lineProfile)
