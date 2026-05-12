import armament as ars
import utils
import argparse
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pickle
import sys
import os

## Description
# this script reads a DNAfold trajectory (or a batch of trajectories) and
  # calculates the crystallinity of the scaffold throughout the simulation.
# other product quality measurements (RMSD and ACN) can also be calculated.
# this script will only work if "backend_basics.py" has already been run for
  # the given simulation (requires a populated "analysis" folder).


################################################################################
### Parameters

def main():

	### get arguments
	parser = argparse.ArgumentParser()
	parser.add_argument('--copiesFile',		type=str, default=None,		help='name of copies file (first column - simulation folder names)')
	parser.add_argument('--simFold',		type=str, default=None,		help='name of simulation folder, used if no copies file, defaults to current folder')
	parser.add_argument('--clusterFile',	type=str, default=None,		help='name of cluster file, only used for crystallinity')	
	parser.add_argument('--time-skip',		type=float, default=0,		help='if not loading results, initial time (in seconds) to skip')
	parser.add_argument('--coarse-time',	type=int, default=1,		help='if not loading results, coarse factor for time steps')
	parser.add_argument('--time-span',		type=float, default=None,	help='if not loading results, duration of time (in seconds) to analyze')
	parser.add_argument('--RMSD',			action='store_true',		help='whether to calculate RMSD')
	parser.add_argument('--cadFile',		type=str, default=None,		help='if using cadnano positions, name of caDNAno file')
	parser.add_argument('--oxFiles',		type=str, nargs=2,			help='if using oxdna positions, name of topology and configuration files')
	parser.add_argument('--geoFile',		type=str, default=None,		help='if using lammps positions, name of geometry file')
	parser.add_argument('--ACN',			action='store_true',		help='whether to calculate ACN')		
	parser.add_argument('--tail',			type=float, default=0,		help='time (in seconds) at end of simulation to use for calculating mean structure for ACN (defaults to last step)')
	parser.add_argument('--loadResults',	action='store_true',		help='whether to load the results from a pickle file')
	parser.add_argument('--nstep-max',		type=float, default=0,		help='max number of extracted steps to use, excluding initial frame (0 for all)')
	parser.add_argument('--cmap-type',		type=str, default='rank',	help='if multiple simulations, how to assign colors to simulations (rank, value)')
	parser.add_argument('--crys-clim', 		type=float, nargs=2,		help='if using value colormap, min/max crystallinity of colormap')
	parser.add_argument('--rmsd-clim',		type=float, nargs=2,		help='if using value colormap, minimum RMSD of colormap')
	parser.add_argument('--mov-avg-win',	type=float, default=None,	help='window size (in seconds) for moving average')
	parser.add_argument('--gauss-sigma',	type=float, default=None,	help='smoothing scale (in seconds) for gaussian kernel')
	parser.add_argument('--saveFig',		action='store_true',		help='whether to save pdf of figures')

	### set arguments
	args = parser.parse_args()
	copiesFile = args.copiesFile
	simFold = args.simFold
	clusterFile = args.clusterFile
	time_skip = args.time_skip
	coarse_time = args.coarse_time
	time_span = args.time_span
	doRMSD = args.doRMSD
	cadFile = args.cadFile
	oxFiles = args.oxFiles
	geoFile = args.geoFile
	doACN = args.doACN
	tail = args.tail
	loadResults = args.loadResults
	nstep_max = int(args.nstep_max)
	cmap_type = args.cmap_type
	crys_clim = args.crys_clim
	rmsd_clim = args.rmsd_clim
	mov_avg_win = args.mov_avg_win
	gauss_sigma = args.gauss_sigma
	saveFig = args.saveFig
	paramFlag = False

	### set long defaults
	if crys_clim is None:
		crys_clim = [0.4,0.8]

	### check for conflicting directives
	if copiesFile is not None and clusterFile is not None:
		print("Flag: Both copies and cluster file provided, so ignoring cluster file.")
		clusterFile = None
		paramFlag = True
	if doRMSD and clusterFile is not None:
		print("Flag: Skipping RMSD calculation, clusters not supported yet.")
		doRMSD = False
		paramFlag = True
	if doACN and clusterFile is not None:
		print("Flag: Skipping ACN calculation, clusters not supported yet.")
		doACN = False
		paramFlag = True

	### check for poor choices
	if doACN and tail == 0 and not loadResults:
		print("Flag: Using default tail (last step only), which may not be ideal.")
		paramFlag = True
	if mov_avg_win is None and gauss_sigma is None:
		print("Flag: No smoothing applied, data might look bumpy.")
		paramFlag = True

	### check position source for RMSD
	if doRMSD and not loadResults:
		source_r = utils.getPositionSource(cadFile, oxFiles, geoFile)

	### check for parameters required for RMSD value colormap
	if cmap_type == 'value' and doRMSD:
		if rmsd_clim is None:
			print("Flag: Missing min/max for RMSD value colormap, using rank colormap.")
			cmap_type = 'rank'
			paramFlag = True


################################################################################
### Heart

	### get simulation folders
	simFolds, nsim = utils.getSimFolds(copiesFile, simFold)

	### results file
	resFile = "analysis/crystallinity_results.pkl"
	if copiesFile is None:
		resFile = simFolds[0] + resFile

	### read data and calculate results
	if not loadResults:

		### get pickled data
		connFile = simFolds[0] + "analysis/connectivity_vars.pkl"
		n_scaf, scaf_shift = readConn(connFile)

		### check steps per frame consistency
		steps_per_frame = utils.checkStepsPerFrameSame(simFolds, "analysis/trajectory_centered.dat")

		### get ideal positions
		if doRMSD:
			if source_r == 'cadnano':
				r_ideal = utils.initPositionsCaDNAno(cadFile, scaf_shift, r12_helix=2.72)[0][:n_scaf]
			elif source_r == 'oxdna':
				r_ideal = utils.initPositionsOxDNA(cadFile, oxFiles[0], oxFiles[1], scaf_shift)[0][:n_scaf]
			elif source_r == 'lammps':
				r_ideal = ars.readGeo(geoFile)[0][:n_scaf]

		### get number of steps to skip
		nstep_skip = int(time_skip/utils.getTimeStep(steps_per_frame))

		### get minimum number of steps
		nstep_allSim = np.zeros(nsim,dtype=int)
		for i in range(nsim):
			datFile = simFolds[i] + "analysis/trajectory_centered.dat"
			nstep_allSim[i] = ars.getNstep(datFile, nstep_skip, coarse_time)
		nstep_min = int(min(nstep_allSim))

		### determine number of steps to use
		if time_span is None:
			nstep_use = nstep_min
		else:
			nstep_span = int(time_span/(utils.getTimeStep(steps_per_frame)*coarse_time))+1
			if nstep_span <= nstep_min:
				nstep_use = nstep_span
			else:
				print("Error: Time span is longer than simulation time.\n")
				sys.exit()

		### whole scaffold analysis
		if clusterFile is None:

			### loop through simulations
			Crys_allSim = np.zeros((nsim,nstep_use))
			RMSD_allSim = np.zeros((nsim,nstep_use))
			ACN_allSim = np.zeros(nsim)
			for i in range(nsim):

				### calculations
				datFile = simFolds[i] + "analysis/trajectory_centered.dat"; print()
				points, _, dbox = ars.readAtomDump(datFile, nstep_skip, coarse_time, bdis=list(range(1,n_scaf+1)), nstep_max=nstep_use)
				Crys_allSim[i] = utils.calcCrystallinity(points, dbox)
				if doRMSD:
					RMSD_allSim[i] = utils.calcRMSD(points, r_ideal)
				if doACN:
					nstep_skip = max([0, nstep_use - (int(tail_acn/utils.getTimeStep(steps_per_frame))+1) ])
					r_mean = utils.calcMeanStructure(points[nstep_skip:nstep_use])
					ACN_allSim[i] = calcACN(r_mean)

		### clustered scaffold analysis
		else:

			### read clusters
			bdis = ars.readCluster(clusterFile)
			ncluster = len(bdis)

			### read trajectory
			datFile = simFolds[0] + "analysis/trajectory_centered.dat"; print()
			points, _, dbox, molecules = ars.readAtomDump(datFile, nstep_skip, coarse_time, bdis=bdis, nstep_max=nstep_use)
			points = ars.sortPointsByMolecule(points, molecules)

			### loop through clusters
			Crys_allSim = np.zeros((ncluster,nstep_use))
			RMSD_allSim = np.zeros((ncluster,nstep_use))
			ACN_allSim = np.zeros(ncluster)
			for i in range(ncluster):

				### calculate crystallinity
				Crys_allSim[i] = utils.calcCrystallinity(points[i], dbox)

		### store results
		with open(resFile, 'wb') as f:
			pickle.dump([Crys_allSim, RMSD_allSim, ACN_allSim, steps_per_frame], f)

	### load results
	else:
		cucumber = ars.unpickle(resFile, [2,2,1,0])
		[Crys_allSim, RMSD_allSim, ACN_allSim, steps_per_frame] = cucumber

		### trim steps
		nstep_pkl = Crys_allSim.shape[1]
		nstep_use = nstep_pkl if nstep_max == 0 else min([nstep_pkl,nstep_max+1])
		Crys_allSim = Crys_allSim[:,:nstep_use]
		RMSD_allSim = RMSD_allSim[:,:nstep_use]
		nsim = Crys_allSim.shape[0]


################################################################################
### Results

	### print simulation length
	print(f"\nSimulation length: {nstep_use*utils.getTimeStep(steps_per_frame):.2f} seconds")

	### smooth with moving average
	if mov_avg_win is not None:
		mov_avg_stride = int(mov_avg_win/utils.getTimeStep(steps_per_frame))+1
		for i in range(nsim):
			Crys_allSim[i] = ars.movAvgFilter(Crys_allSim[i], mov_avg_stride)
			RMSD_allSim[i] = ars.movAvgFilter(RMSD_allSim[i], mov_avg_stride)

	### smooth with gaussian kernel
	if gauss_sigma is not None:
		gauss_sigma = int(gauss_sigma/utils.getTimeStep(steps_per_frame))+1
		for i in range(nsim):
			Crys_allSim[i] = ars.gaussFilter(Crys_allSim[i], gauss_sigma)
			RMSD_allSim[i] = ars.gaussFilter(RMSD_allSim[i], gauss_sigma)

	### report best simulations
	if copiesFile is not None:
		copyNames = utils.readCopies(copiesFile)[0]
		sorted_results = sorted(zip(Crys_allSim[:,-1], RMSD_allSim[:,-1], ACN_allSim, copyNames), reverse=True)
		print("\nProduct qualities:")
		for Crys, RMSD, ACN, copyName in sorted_results:
			report = f"{copyName}: {Crys:0.4f}"
			if doRMSD: report += f", {RMSD:0.4f}"
			if doACN: report += f", {ACN:0.4f}"
			print(report)

	### create figures folder
	if saveFig: ars.createSafeFold("analysis/figures")

	### that little something something
	ars.magicPlot()

	### plot RMSD
	if doRMSD:
		plotRMSD(RMSD_allSim, steps_per_frame, cmap_type, rmsd_clim)
		if saveFig: plt.savefig("analysis/figures/RMSD.pdf")
		if nsim > 1:
			plotRMSDvCrys(RMSD_allSim, Crys_allSim)
			if saveFig: plt.savefig("analysis/figures/RMSDvCrys.pdf")

	### plot ACN
	if doACN and nsim > 1:
		plotACNvCrys(ACN_allSim, Crys_allSim)
		if saveFig: plt.savefig("analysis/figures/ACNvCrys.pdf")

	### plot crystallinity
	plotCrystallinity(Crys_allSim, steps_per_frame, cmap_type, crys_clim)
	if saveFig: plt.savefig("analysis/figures/crystallinity.pdf")

	### display
	if not saveFig: plt.show()

	### parameter warning
	if paramFlag:
		print("\n!!! Warning !!!")
		print("At least one flag was raised when setting parameters.")


################################################################################
### Plotters

### plot Landau-De Gennes crystallinity parameter
def plotCrystallinity(Crys_allSim, steps_per_frame, cmap_type, clim):
	nsim = Crys_allSim.shape[0]
	nstep = Crys_allSim.shape[1]
	plotMedian = True
	plotSEM = False

	### calculations
	time = utils.getTime(nstep, steps_per_frame)
	avg = np.median(Crys_allSim, axis=0)
	sem = np.apply_along_axis(ars.calcSEM, 0, Crys_allSim)
	Crys_allSim = Crys_allSim[Crys_allSim[:,-1].argsort()]

	### configure colormap
	if nsim > 1:
		cmap = cm.coolwarm_r
		if cmap_type == 'rank':
			colors = cmap(ars.clipNorm(np.arange(nsim),0,nsim-1))
		elif cmap_type == 'value':
			colors = cmap(ars.clipNorm(Crys_allSim[:,-1],clim[0],clim[1]))
		else:
			print("Error: Unrecognized colormap type.\n")
			sys.exit()

		### soften colors
		colors = [ ars.soften(c,0.8) for c in colors ]

	### configure plot
	ars.initFig("Crys", "Time [$s$]", "Crystallinity", Ylim=[0,0.8])
	plt.grid(axis='y', linestyle='--')

	### plot the data
	if nsim == 1:
		plt.plot(time, avg, color='k')
	else:
		for i in range(nsim):
			plt.plot(time, Crys_allSim[i], color=colors[i], linewidth=2)
			plt.plot(time[-1], Crys_allSim[i,-1], 'o', color=colors[i])
		if plotSEM:
			plt.fill_between(time, avg-sem, avg+sem, color='0.85', edgecolor='none', zorder=2)
		if plotMedian:
			plt.plot(time, avg, color='k', linewidth=4)
			plt.plot(time[-1], avg[-1], 'o', color='k')


### plot root-mean-square displacement
def plotRMSD(RMSD_allSim, steps_per_frame, cmap_type, clim):
	nsim = RMSD_allSim.shape[0]
	nstep = RMSD_allSim.shape[1]
	plotMedian = True
	plotSEM = False

	### calculations
	time = utils.getTime(nstep, steps_per_frame)
	avg = np.median(RMSD_allSim, axis=0)
	sem = np.apply_along_axis(ars.calcSEM, 0, RMSD_allSim)
	RMSD_allSim = RMSD_allSim[RMSD_allSim[:,-1].argsort()[::-1]]

	### configure colormap
	if nsim > 1:
		cmap = cm.coolwarm_r
		if cmap_type == 'rank':
			colors = cmap(ars.clipNorm(np.arange(nsim),0,nsim-1))
		elif cmap_type == 'value':
			colors = cmap.reversed()
			colors = colors(ars.clipNorm(RMSD_allSim[:,-1],clim[0],clim[1]))
		else:
			print("Error: Unrecognized colormap type.\n")
			sys.exit()

		### soften colors
		colors = [ ars.soften(c,0.8) for c in colors ]

	### configure plot
	ars.initFig("RMSD", "Time [$s$]", "RMSD")
	plt.grid(axis='y', linestyle='--')

	### plot the data
	if nsim == 1:
		plt.plot(time, avg, color='k')
	else:
		for i in range(nsim):
			plt.plot(time, RMSD_allSim[i], color=colors[i], linewidth=2)
			plt.plot(time[-1], RMSD_allSim[i,-1], 'o', color=colors[i])
		if plotSEM:
			plt.fill_between(time, avg-sem, avg+sem, color='0.85', edgecolor='none', zorder=2)
		if plotMedian:
			plt.plot(time, avg, color='k', linewidth=4)
			plt.plot(time[-1], avg[-1], 'o', color='k')


### plot average crossing number against crystallinity
def plotACNvCrys(ACN_allSim, Crys_allSim):
	plt.figure("ACN vs Crys")
	plt.scatter(Crys_allSim[:,-1], ACN_allSim, color='k')
	plt.xlabel("Final Crystallinity")
	plt.ylabel("Average Crossing Number")


### plot RMSD against crystallinity
def plotRMSDvCrys(RMSD_allSim, Crys_allSim):
	plt.figure("RMSD vs Crys")
	plt.scatter(Crys_allSim[:,-1], RMSD_allSim[:,-1], color='k')
	plt.xlabel("Final Crystallinity")
	plt.ylabel("RMSD")


################################################################################
### File Handlers

### get connectivity variables
def readConn(connFile):
	ars.checkFileExist(connFile, "connectivity")
	with open(connFile, 'rb') as f:
		params = pickle.load(f)
	n_scaf = params['n_scaf']
	circularScaf = params['circularScaf']
	scaf_shift = 0 if circularScaf else params['scaf_shift']
	return n_scaf, scaf_shift


################################################################################
### Average Crossing Number

### used to calculate ACN
def generateRandomProjection():
	vec = np.random.randn(3)
	vec /= np.linalg.norm(vec)
	if np.allclose(vec, [0, 0, 1]):
		tmp = np.array([0, 1, 0])
	else:
		tmp = np.array([0, 0, 1])
	right = np.cross(tmp, vec)
	right /= np.linalg.norm(right)
	up = np.cross(vec, right)
	return np.stack([right, up])


### used to calculate ACN
def segmentsIntersect(a1, a2, b1, b2):
	def orientation(p, q, r):
		return np.sign((q[0] - p[0]) * (r[1] - p[1]) -
					   (q[1] - p[1]) * (r[0] - p[0]))

	o1 = orientation(a1, a2, b1)
	o2 = orientation(a1, a2, b2)
	o3 = orientation(b1, b2, a1)
	o4 = orientation(b1, b2, a2)
	return (o1 != o2) and (o3 != o4)


### used to calculate ACN
def countCrossings(proj_chain):
	n = len(proj_chain)
	crossings = 0
	for i in range(n):
		p1, p2 = proj_chain[i], proj_chain[(i + 1) % n]
		for j in range(i + 2, n):
			if abs(i - j) == 1 or (i == 0 and j == n - 1):
				continue
			q1, q2 = proj_chain[j], proj_chain[(j + 1) % n]
			if segmentsIntersect(p1, p2, q1, q2):
				crossings += 1
	return crossings


### calculate average crossing number
def calcACN(chain, num_projections=100):
	print("Estimating ACN...")
	total_crossings = 0
	for i in range(num_projections):
		proj_matrix = generateRandomProjection()
		proj_chain = chain @ proj_matrix.T
		total_crossings += countCrossings(proj_chain)
	return total_crossings / num_projections


### run the script
if __name__ == "__main__":
	main()
	print()

