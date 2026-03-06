import armament as ars
import utils
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pickle
import sys

## Description
# this script reads a DNAfold trajectory, calculates the mean structure of
  # either the entire simulations or a selection of time at the end of the
  # simulation, and saves the result to a geometry file.
# this script will only work if "backend_basics.py" has already been run for
  # the given simulation (requires a populated "analysis" folder).
# this script has two main use cases: 1) for a start bound simulation, using
  # all the steps in the trajectory to get a reference structure for later
  # RMSD calculations, and 2) for a folding simulation, using the last several
  # time steps to get a solid visual of the final structure.


################################################################################
### Parameters

def main():

	### get arguments
	parser = argparse.ArgumentParser()
	parser.add_argument('--copiesFile',		type=str, default=None,		help='name of copies file (first column - simulation folder names)')	
	parser.add_argument('--simFold',		type=str, default=None,		help='name of simulation folder, defaults to current folder')
	parser.add_argument('--tail',			type=float, default=None,	help='time (in seconds) at end of simulation to use for calculating mean (defaults to all)')

	### set arguments
	args = parser.parse_args()
	copiesFile = args.copiesFile
	simFold = args.simFold
	tail = args.tail


################################################################################
### Heart

	### get simulation folders
	simFolds, nsim = utils.getSimFolds(copiesFile, simFold)

	### get pickled data
	connFile = simFolds[0] + "analysis/connectivity_vars.pkl"
	strands, bonds_backbone, n_scaf = readConn(connFile)
	colors = np.minimum(2,strands)

	### get minimum number of steps
	nstep_allSim = np.zeros(nsim,dtype=int)
	for i in range(nsim):
		datFile = simFolds[i] + "analysis/trajectory_centered.dat"
		nstep_allSim[i] = ars.getNstep(datFile)
	nstep_use = min(nstep_allSim)

	### calculate step range
	nstep_tail = 0
	if tail is not None:
		datFile = simFolds[0] + "analysis/trajectory_centered.dat"
		dstep = ars.getDstep(datFile)
		nstep_tail = nstep_use - (int(tail/utils.getTimeStep(dstep))+1)
		nstep_tail = max([0,nstep_tail])

	### loop through simulation
	for i in range(nsim):

		### calculations
		datFile = simFolds[i] + "analysis/trajectory_centered.dat"; print()
		points, _, dbox, dstep = ars.readAtomDump(datFile, nstep_skip=nstep_tail, nstep_max=nstep_use, getDstep=True)

		### calculations
		r_mean = utils.calcMeanStructure(points, n_scaf)

		### write geometry
		outGeoFile = simFolds[i] + "analysis/geometry_mean.in"
		ars.writeGeo(outGeoFile, dbox, r_mean, strands, colors, bonds_backbone)


################################################################################
### File Handlers

### get connectivity variables
def readConn(connFile):
	ars.checkFileExist(connFile, "connectivity")
	with open(connFile, 'rb') as f:
		params = pickle.load(f)
	strands = params['strands']
	bonds_backbone = params['bonds_backbone']
	n_scaf = params['n_scaf']
	return strands, bonds_backbone, n_scaf


### run the script
if __name__ == "__main__":
	main()
	print()

