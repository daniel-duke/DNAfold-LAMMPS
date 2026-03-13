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
	
	### set arguments
	args = parser.parse_args()
	cadFile = args.cadFile
	rstapFile = args.rstapFile
	linearScaf = args.linearScaf
	scaf_shift = args.scaf_shift

	### test rstap
	### make the style MINE!!!


################################################################################
### Heart

	### get reserved staples
	reserved_strands = []
	if rstapFile is not None:
		reserved_strands = readRstap(rstapFile)

	### get bead connectivity
	strands, complements = utils.buildDNAfoldModel(cadFile)[:2]
	strands = np.array(strands)+1

	### plot chord diagram
	plotChords(strands, complements, linearScaf, scaf_shift, reserved_strands)

	### display
	plt.show()


################################################################################
### Plotters

def plotChords(strands, complements, linearScaf=False, scaf_shift=0, reserved_strands=[]):
	nbead = len(strands)
	scaffold_indices = np.where(strands == 1)[0]
	n_scaf = len(scaffold_indices)

	### scaffold postions
	theta = np.linspace(0, 2*np.pi, n_scaf, endpoint=False)
	x = np.cos(np.pi/2 - np.pi/n_scaf - theta)
	y = np.sin(np.pi/2 - np.pi/n_scaf - theta)

	### initialize plot
	ars.magicPlot(figsize=(6,6))
	ars.plotLine(x, y, figLabel="Chord", color='k', zorder=3)
	plt.axis('off')

	### 
	if linearScaf:
		for end_idx in [scaf_shift, n_scaf - 1 + scaf_shift]:
			ars.plotPoints(x[end_idx%n_scaf], y[end_idx%n_scaf], figLabel="Chord", S=4, color='k', zorder=4)

	# staple backbone connections
	for i in range(nbead - 1):
		if strands[i] == strands[i+1] and strands[i] != 1:
			scaf1 = complements[i]
			scaf2 = complements[i+1]
			if scaf1 in scaffold_indices and scaf2 in scaffold_indices:
				color = "red" if strands[i] in reserved_strands else "grey"
				alpha = 0.8 if strands[i] in reserved_strands else 0.6
				ars.plotLine( [ x[scaffold_indices == scaf1][0],
							x[scaffold_indices == scaf2][0] ],
						  [ y[scaffold_indices == scaf1][0],
							y[scaffold_indices == scaf2][0]],
							color=color, alpha=alpha, linewidth=1)

	# reserved-strand beads in red
	for i in range(nbead):
		if strands[i] in reserved_strands:
			scaf = complements[i]
			if scaf in scaffold_indices:
				idx = np.where(scaffold_indices == scaf)[0][0]
				#plt.scatter(x[idx], y[idx], color="red", s=40, zorder=4)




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

