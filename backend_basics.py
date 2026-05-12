import armament as ars
import utils
import argparse
import multiprocessing
from multiprocessing import Pool
import numpy as np
import pickle
import sys

## Description
# this script reads the geometry and trajectory of one or more simulations
  # and performs various useful analyses, namely trajectory centering and 
  # hybridization status calculation.
# all identity and connectivity information (strands, bonds, complements), comes
  # from the geometry file, whereas all dimensional information (positions, dbox)
  # comes from the trajectory file
# both atom indexing and strand indexing start at 1 (not 0), which may seem
  # like a poor choice given this python code, but it makes printing geometries
  # and atom dumps much easier.
# by default, this script analyzes all steps from each simulation (instead of 
  # limiting the analyzed steps by shortest simulation); since the goal of this
  # script is to prepare simulations for analysis instead of performing final
  # analysis, this is best practice in most cases. 


################################################################################
### Parameters

def main():

	### get arguments
	parser = argparse.ArgumentParser()
	parser.add_argument('--copiesFile',		type=str, default=None,		help='name of copies file (first column - simulation folder names)')	
	parser.add_argument('--simFold',		type=str, default=None,		help='name of simulation folder, used if no copies file, defaults to current folder')
	parser.add_argument('--geoFileName',	type=str, default=None,		help='name of geometry file (default to geometry.in)')
	parser.add_argument('--datFileName',	type=str, default=None,		help='name of trajectory file (default to trajectory.dat)')
	parser.add_argument('--bondsFileName',	type=str, default=None,		help='name of bond dump file (default to dump_bonds.dat)')
	parser.add_argument('--hybFileName',	type=str, default=None,		help='name of trajectory file (default to hyb_params.txt)')
	parser.add_argument('--nstep-skip',		type=float, default=0,		help='number of recorded initial steps to skip')
	parser.add_argument('--coarse-time',	type=int, default=1,		help='coarse factor for time steps')
	parser.add_argument('--nstep-max',		type=float, default=None,	help='max number of steps to extract, excluding first step (defualt to all)')
	parser.add_argument('--scaf-shift',		type=int, default=0,		help='if linear scaffold, bead shift for cut location (only stored, not used for calculation)')

	### set arguments
	args = parser.parse_args()
	copiesFile = args.copiesFile
	simFold = args.simFold
	geoFileName = args.geoFileName
	datFileName = args.datFileName
	bondsFileName = args.bondsFileName
	hybFileName = args.hybFileName
	nstep_skip = int(args.nstep_skip)
	coarse_time = args.coarse_time
	nstep_max = args.nstep_max
	scaf_shift = args.scaf_shift

	### set file names
	if geoFileName is None:
		geoFileName = "geometry.in"
	if datFileName is None:
		datFileName = "trajectory.dat"
	if bondsFileName is None:
		bondsFileName = "dump_bonds.dat"
	if hybFileName is None:
		hybFileName = "hyb_params.txt"

	### interpret input
	nstep_max = 'all' if nstep_max is None else int(nstep_max)+1


################################################################################
### Heart

	### get simulation folders
	simFolds, nsim = utils.getSimFolds(copiesFile, simFold)

	### read geometry
	geoFile = simFolds[0] + geoFileName
	strands, sizes, bonds_backbone, n_scaf, nbead, circularScaf = processGeo(geoFile)

	### read hybridization parameters
	hybFile = simFolds[0] + hybFileName
	complements, btypes_hyb = readHybParams(hybFile, nbead)

	### scaffold cut warning
	if circularScaf and scaf_shift != 0:
		print("Flag: Detected circular scaffold, setting scaffold cut location to 0.")
		scaf_shift = 0
	if not circularScaf and scaf_shift == 0:
		print("Flag: Detected linear scaffold, but using default scaffold cut location (make sure this is correct).")

	### copies analysis
	if copiesFile is not None:

		### create copies analysis folder
		outFold = "analysis/"
		ars.createSafeFold(outFold)

		### write backend parameters
		outBackFile = outFold + "backend_parameters.txt"
		writeBackend(outBackFile, nstep_skip, coarse_time, nstep_max, scaf_shift)

	### loop over simulations
	for i in range(nsim):

		### create individual analysis folder
		outFold = simFolds[i] + "analysis/"
		ars.createSafeFold(outFold)

		### write connectivity vars
		outConnFile = outFold + "connectivity_vars.pkl"
		writeConn(outConnFile, strands, sizes, bonds_backbone, complements, n_scaf, nbead, circularScaf, scaf_shift)

	### assemble data params
	params = []
	for i in range(nsim):
		params.append(( simFolds[i], datFileName, bondsFileName,
						strands, sizes, bonds_backbone, complements, btypes_hyb,
						n_scaf, nstep_skip, nstep_max, coarse_time ))

	### run in parallel if multiple simulations
	if nsim == 1:
		submain(*params[0])
	else:
		ncpu = min([nsim,multiprocessing.cpu_count()-1])
		with Pool(ncpu) as pool:
			pool.starmap(submain,params)


### body of main function
def submain(simFold, datFileName, bondsFileName, strands, sizes, bonds_backbone, complements, btypes_hyb, n_scaf, nstep_skip, nstep_max, coarse_time):

	### output files
	outDatFile = simFold + "analysis/trajectory_centered.dat"
	outGeoFile = simFold + "analysis/geometry_vis.in"
	outHybFile = simFold + "analysis/hyb_status.dat"

	### read trajectory
	datFile = simFold + datFileName
	points, _, dbox, steps_per_frame  = ars.readAtomDump(datFile, nstep_skip, coarse_time, nstep_max=nstep_max, getStepsPerFrame=True)

	### center trajectory
	points_centered = ars.centerPointsMolecule(points, strands, dbox, center=1, unwrap=True)

	### define colors
	colors = np.minimum(2,strands)

	### write geometry and trajectory
	ars.writeGeo(outGeoFile, dbox, points_centered[0], strands, colors, bonds_backbone)
	ars.writeAtomDump(outDatFile, dbox, points_centered, strands, steps_per_frame, setColor=False)

	### read bonds dump
	bondsFile = simFold + bondsFileName
	bonds = ars.readDump(bondsFile, nstep_skip, coarse_time, nstep_max=nstep_max)

	### hybridization analysis
	hyb_status = calcHybStatus(bonds, dbox, n_scaf, sizes, complements, btypes_hyb)
	writeHybStatus(outHybFile, hyb_status, steps_per_frame)


################################################################################
### File Handlers

### extract information from geometry file
def processGeo(geoFile):

	### read file
	_, molecules, types, bonds, _, extras = ars.readGeo(geoFile, extraLabel="Extras")

	### bead numbers and trimming
	n_scaf = sum(types==1)
	nbead = len(types)
	strands = np.asarray(molecules[:nbead],dtype=int)
	sizes = np.asarray(extras[:,0],dtype=int)

	### get backbone bonds
	bonds_backbone = bonds[(bonds[:,0] == 1) | (bonds[:,0] == 2)]
	bonds_backbone = np.asarray(bonds_backbone,dtype=int)

	### determine if scaffold is circular
	circularScaf = True if np.sum(bonds_backbone[:,1]<=n_scaf)==n_scaf else False

	### return results
	return strands, sizes, bonds_backbone, n_scaf, nbead, circularScaf


### read complements from hybridization parameters file
def readHybParams(hybFile, nbead):
	complements = [[] for _ in range(nbead)]
	btypes_hyb = []

	### read file
	with open(hybFile, 'r') as f:
		for line in f:
			line = line.strip()

			### skip empty or comment lines
			if not line or line.startswith("#"):
				continue

			### identify types sections
			if line.upper() == "TYPES":
				inSection = "types"
				continue

			### identify pairs section
			if line.upper() == "TEMPS":
				inSection = "temps"
				continue

			### identify pairs section
			if line.upper() == "PAIRS":
				inSection = "pairs"
				continue

			### parse types line
			if inSection == "types":
				values = line.split()
				if len(values) < 2:
					continue

				### extract values
				btype = int(values[0])
				energy = float(values[1])
				btypes_hyb.append([btype,energy])

			### parse pairs line
			if inSection == "pairs":
				values = line.split()
				if len(values) < 3:
					continue

				### extract values
				i = int(values[0])
				j = int(values[1])
				comp = int(values[2])

				### record pair
				if comp != 0:
					complements[i-1].append(j)
					complements[j-1].append(i)

	### numpify bond types array
	btypes_hyb = np.array(btypes_hyb)

	### result
	return complements, btypes_hyb


### write backend parameters file
def writeBackend(outBackFile, nstep_skip, coarse_time, nstep_max, scaf_shift):
	with open(outBackFile, 'w') as f:
		f.write(f"nstep_skip    {nstep_skip}\n")
		f.write(f"coarse_time   {coarse_time}\n")
		f.write(f"nstep_max     {nstep_max}\n")
		f.write(f"scaf_shift    {scaf_shift}\n")


### write connectivity vars pickle file
def writeConn(outConnFile, strands, sizes, bonds_backbone, complements, n_scaf, nbead, circularScaf, scaf_shift):
	params = {}
	params['strands'] = strands
	params['sizes'] = sizes
	params['bonds_backbone'] = bonds_backbone
	params['complements'] = complements
	params['n_scaf'] = n_scaf
	params['nbead'] = nbead
	params['circularScaf'] = circularScaf
	params['scaf_shift'] = scaf_shift
	with open(outConnFile, 'wb') as f:
		pickle.dump(params, f)


### write lammps-style atom dump
def writeAtomDump(outDatFile, dbox, points, col2s, steps_per_frame):
	nstep = points.shape[0]
	npoint = points.shape[1]
	len_npoint = len(str(npoint))
	len_ncol2 = len(str(max(col2s)))
	len_dbox = len(str(int(dbox/2)))
	with open(outDatFile, 'w') as f:
		for i in range(nstep):
			f.write(f"ITEM: TIMESTEP\n{i*steps_per_frame}\n")
			f.write(f"ITEM: NUMBER OF ATOMS\n{npoint}\n")
			f.write(f"ITEM: BOX BOUNDS pp pp pp\n")
			f.write(f"-{dbox/2:{len_dbox+3}.2f} {dbox/2:{len_dbox+3}.2f} xlo xhi\n")
			f.write(f"-{dbox/2:{len_dbox+3}.2f} {dbox/2:{len_dbox+3}.2f} ylo yhi\n")
			f.write(f"-{dbox/2:{len_dbox+3}.2f} {dbox/2:{len_dbox+3}.2f} zlo zhi\n")
			f.write("ITEM: ATOMS id mol xs ys zs\n")
			for j in range(npoint):
				f.write(f"{j+1:<{len_npoint}} " + \
						f"{col2s[j]:<{len_ncol2}}  " + \
						f"{points[i,j,0]/dbox+1/2:11.8f} " + \
						f"{points[i,j,1]/dbox+1/2:11.8f} " + \
						f"{points[i,j,2]/dbox+1/2:11.8f}\n")


### write hybridization status file
def writeHybStatus(outHybFile, hyb_status, steps_per_frame):
	nstep = hyb_status.shape[0]
	nbead = hyb_status.shape[1]
	with open(outHybFile, 'w') as f:
		for i in range(nstep):
			f.write(f"TIMESTEP {i*steps_per_frame}\n")
			for j in range(nbead):
				f.write(f"{j+1} {int(hyb_status[i,j,0])} {int(hyb_status[i,j,1])} {hyb_status[i,j,2]:0.2f}\n")


################################################################################
### Calculation Managers

### analyze trajectory to get hybridiazation status of each bead at every time step
def calcHybStatus(bonds, dbox, n_scaf, sizes, complements, btypes_hyb):
	nstep = len(bonds)
	nbead = len(sizes)

	### initialize: complement hyb, total hyb, energy
	hyb_status = np.zeros((nstep,nbead,3))

	### calculation loop
	for i in range(nstep):
		nbond = len(bonds[i])
		for j in range(nbond):
			btype = bonds[i][j,1]
			if btype in btypes_hyb[:,0]:
				atom1 = int(bonds[i][j,2])
				atom2 = int(bonds[i][j,3])
				for bi in range(len(btypes_hyb)):
					if btype == btypes_hyb[bi,0]:
						energy = btypes_hyb[bi,1]
				min_size = min([sizes[atom1-1],sizes[atom2-1]])
				if atom1 in complements[atom2-1]:
					hyb_status[i,atom1-1,0] += min_size
					hyb_status[i,atom2-1,0] += min_size
				else:
					hyb_status[i,atom1-1,1] += min_size
					hyb_status[i,atom2-1,1] += min_size
				hyb_status[i,atom1-1,2] += energy
				hyb_status[i,atom2-1,2] += energy

	### result
	return hyb_status


### run the script
if __name__ == "__main__":
	main()
	print()

