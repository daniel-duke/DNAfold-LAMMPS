import armament as ars
import utils
import argparse
import matplotlib.pyplot as plt
import numpy as np
import sys

## Description
# this script plots the chord diagram for a caDNAno design


################################################################################
### Parameters

def main():

	### get arguments
	parser = argparse.ArgumentParser()
	parser.add_argument('--cadFile',		type=str, required=True,	help='name of caDNAno file')
	parser.add_argument('--rstapFile',		type=str, default=None,		help='if reserving staples, name of reserved staples file')
	parser.add_argument('--linearScaf',		action='store_true',		help='whether to add backbone bond between scaffold ends')
	parser.add_argument('--scaf-shift',		type=int, default=0,		help='if linear scaffold, bead shift for cut location (3\' end chasing 5\' end)')
	parser.add_argument('--saveFig',		action='store_true',		help='whether to save pdf of figures')
	
	### set arguments
	args = parser.parse_args()
	cadFile = args.cadFile
	rstapFile = args.rstapFile
	linearScaf = args.linearScaf
	scaf_shift = args.scaf_shift
	saveFig = args.saveFig


################################################################################
### Heart

	### get reserved staples
	reserved_strands = []
	if rstapFile is not None:
		reserved_strands = readRstap(rstapFile)

	### get bead connectivity
	strands, complements = utils.buildDNAfoldModel(cadFile)[:2]
	strands = np.array(strands)+1

	### create figures folder
	if saveFig: ars.createSafeFold("analysis/figures")

	### plot chord diagram
	plotChords(strands, complements, linearScaf, scaf_shift, reserved_strands)
	if saveFig: plt.savefig("analysis/figures/chord.pdf")

	### display
	if not saveFig: plt.show()


################################################################################
### Plotters

def plotChords(strands, complements, linearScaf=False, scaf_shift=0, reserved_strands=[]):
	nbead = len(strands)
	scaffold_indices = np.where(strands == 1)[0]
	n_scaf = len(scaffold_indices)

	### scaffold positions
	theta = np.linspace(0, 2*np.pi, n_scaf, endpoint=False)
	x = np.cos(np.pi/2 - np.pi/n_scaf - theta)
	y = np.sin(np.pi/2 - np.pi/n_scaf - theta)

	### shifted scaffold positions
	x_shifted = np.roll(x, -scaf_shift)
	y_shifted = np.roll(y, -scaf_shift)

	### set things up
	ars.magicPlot(size=(6,6))
	plt.figure("Chord")
	plt.axis('off')
	plt.tight_layout()

	### plot scaffold bonds (shifted)
	ars.plotLine(x_shifted, y_shifted, "Chord", color='black', zorder=3)
	X = [ x_shifted[0], x_shifted[n_scaf - 1] ]
	Y = [ y_shifted[0], y_shifted[n_scaf - 1] ]
	if not linearScaf:
		ars.plotLine(X, Y, "Chord", color='black', zorder=3)
	else:
		ars.plotPoints(X, Y, "Chord", S=4, color='black', zorder=4)

	### plot staple connections
	for i in range(nbead - 1):
		if strands[i] == strands[i+1] and strands[i] != 1:
			scaf1 = complements[i]
			scaf2 = complements[i+1]
			if scaf1 in scaffold_indices and scaf2 in scaffold_indices:
				color = 'red' if strands[i] in reserved_strands else 'grey'
				alpha = 0.8 if strands[i] in reserved_strands else 0.6
				idx1 = np.where(scaffold_indices == scaf1)[0][0]
				idx2 = np.where(scaffold_indices == scaf2)[0][0]
				X = [ x[idx1], x[idx2] ]
				Y = [ y[idx1], y[idx2] ]
				ars.plotLine(X, Y, "Chord", color=color, alpha=alpha, linewidth=1)

	### reserved strands
	for i in range(nbead):
		if strands[i] in reserved_strands:
			scaf = complements[i]
			if scaf in scaffold_indices:
				idx = np.where(scaffold_indices == scaf)[0][0]
				ars.plotPoints(x[idx], y[idx], "Chord", S=4, color='red', zorder=4)


################################################################################
### File Handlers

### read staple file
def readRstap(rstapFile):

	### read reserved staples file
	ars.checkFileExist(rstapFile, "reserved staples")
	with open(rstapFile, 'r') as f:
		reserved_strands = [ int(line.strip()) for line in f ]

	### return strand indices of reserved staples
	return reserved_strands


### run the script
if __name__ == "__main__":
	main()
	print()

