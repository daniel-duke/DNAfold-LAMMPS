import armament as ars
import utils
import utilsLocal
import parameters
import numpy as np
import argparse
import copy
import json
import sys
import os

## Description
# this script takes a caDNAno json file, creates the interaction and geometry
  # arrays necessary for the dnafold model, and writes the geometry and input
  # files necessary to simulate the system in lammps.
# all indexing starts at 0, then is increased by 1 when written to lammps files.
# the strand indexing for a reserved staples file starts at 1, but since the
  # first strand is always the scaffold, the indexing effectively starts at 2.
# in addition to the packages listed above, the nupack package is required if
  # including misbinding with either energy function or position optimization.
# required arguments from input file: cadFile, nstep, dbox

## To Do
# add cpu thermo output
# distinguish comm cutoff from pair cutoff
# change bead mass to attograms, adjust time step accordingly
# multiple staple copies


################################################################################
### Parameters

def main():

	### where to get files
	useDanielFiles = True

	### special code to make Daniel happy
	if useDanielFiles:

		### design
		desID = "2HBx4"				# design identification, used to find caDNAno file, also to determine output folder
		rstapTag = None				# tag for reserved staples file (None for not reserving staples)
		confTag = None				# if starting bound, tag for oxDNA configuration file (None for caDNAno positions)
		rseed = 1					# random seed, used for initializing staple positions and LAMMPS thermostat
		rseed_seq = 1				# random seed for sequence (None to match general random seed)

		### output
		simType = "experiment"		# prepended to desID to get name of output folder within standard location
		simTag = ""					# appended to desID to get name of output folder
		simIndex = 1				# index of first simulation folder, increases by 1 for each additional simulation
		nsim = 3					# number of simulations, starting with given random seed and incrementing by 1 for each simulation

		### parameters
		nstep_relax		= 1E6		# steps		- number of relaxation steps (relax to init temperature)
		nstep_fold		= 4E6		# steps		- number of folding steps (init to final temperature)
		nstep_hold		= 0			# steps		- number of folding steps (stay at final temperature)
		dump_every		= 1E5		# steps		- number of steps between positions dumps
		dbox			= 40		# nm		- periodic boundary diameter
		T_init			= 25		# C			- initial temperature
		T_final			= 25		# C			- final temperature
		ncopy_stap		= 1 		# int		- number of copies for each staple
		circularScaf	= True		# bool		- whether the scaffold is circular
		scaf_shift		= 0			# int		- if linear scaffold, bead shift for cut location (3' end chasing 5' end)
		forceBind		= False		# bool		- whether to force hybridization (not applied if >1 staple copies)
		startBound		= False		# bool		- whether to start at caDNAno positions
		seqDepHyb		= True		# bool		- whether to use sequence dependent hybridization energies
		misbinding		= False		# bool		- whether to include misbinding (only scaf-stap currently)
		nlevel_U		= 6			# int		- number of hybridization energy levels (bond types)
		npoint_T		= 1			# int		- number of points for hybridization energy vs temperature line (for each bead pair)

		### get input files
		cadFile = utilsLocal.getCadFile(desID)
		rstapFile = utilsLocal.getRstapFile(desID, rstapTag) if rstapTag is not None else None
		oxFiles = utilsLocal.getOxFiles(desID, confTag) if confTag is not None else None

		### set parameters
		cadFile, rstapFile, oxFiles, p = readInput(None, cadFile, rstapFile, oxFiles, nstep_relax, nstep_fold, nstep_hold, dump_every, dbox, T_init, T_final, ncopy_stap, circularScaf, scaf_shift, forceBind, startBound, seqDepHyb, misbinding, nlevel_U, npoint_T)

		### set random seeds
		rseeds = np.arange(rseed,rseed+nsim)
		rseeds_seq = [rseed_seq]*nsim if rseed_seq is not None else rseeds

		### set output folder
		outFold = utilsLocal.getSimHomeFold(desID, simTag, simType)
		ars.createSafeFold(outFold)

		### set simulation folders
		outSimFolds = utilsLocal.writeCopies(outFold, simIndex, rseeds, rseeds_seq)

		### copy design files to output folder
		outCadFile = outFold + desID + ".json"
		os.system(f"cp \"{cadFile}\" \"{outCadFile}\"")
		if p.reserveStap:
			outRstapFile = outFold + "rstap_" + desID + rstapTag + ".txt"
			os.system(f"cp \"{rstapFile}\" \"{outRstapFile}\"")

	### regular code for the general populace
	if not useDanielFiles:

		### get arguments
		parser = argparse.ArgumentParser()
		parser.add_argument('--inFile',		type=str, required=True,	help='name of input file, which contains file names and parameters')
		parser.add_argument('--copiesFile',	type=str, default=None,		help='name of copies file (first column - simulation folder names; second (optional) columns - random seeds); third (optional) column - sequence random seeds)')
		parser.add_argument('--simFold',	type=str, default=None,		help='name of simulation folder, only used if no copies file, defaults to current folder')
		parser.add_argument('--rseed',		type=int, default=None,		help='random seed for initializing staple positions and LAMMPS thermostat, only used if copies file does not contain random seeds')
		parser.add_argument('--rseed_seq',	type=int, default=None,		help='random seed for sequence, used only if copies file does not contain sequence random seeds')

		### set arguments
		args = parser.parse_args()
		inFile = args.inFile
		copiesFile = args.copiesFile
		simFold = args.simFold
		rseed = args.rseed
		rseed_seq = args.rseed_seq

		### set parameters
		cadFile, rstapFile, oxFiles, p = readInput(inFile)

		### set random seeds
		rseeds, rseeds_seq = utils.getRseeds(copiesFile, rseed, rseed_seq)

		### set output folder
		outFold = "./"

		### set simulation folders
		outSimFolds, nsim = utils.getSimFolds(copiesFile, simFold)
		

################################################################################
### Heart

	### read caDNAno file and build DNAfold model
	strands, backbone_neighbors, complements, is_half_bead, is_crossover, p = buildDNAfoldModel(cadFile, p)
	complements, is_half_bead, is_crossover = shiftScaffold(complements, is_half_bead, is_crossover, p)

	### read reserved staples file
	is_reserved_strand = readRstap(rstapFile, p)

	### record parameters
	paramsFile = outFold + "parameters.txt"
	p.record(paramsFile, rseeds, rseeds_seq)

	### loop over simulations
	for i in range(nsim):

		### set random seeds
		p.rseed = rseeds[i]
		p.rng = np.random.default_rng(p.rseed)
		p.rng_seq = np.random.default_rng(rseeds_seq[i])

		### create simulation folder
		outSimFold = outSimFolds[i]; print()
		ars.createSafeFold(outSimFold)

		### write geometry files
		r, nhyb, nangle = composeGeo(outSimFold, strands, backbone_neighbors, complements, is_half_bead, is_crossover, is_reserved_strand, cadFile, oxFiles, p)
		composeGeoVis(outSimFold, strands, backbone_neighbors, r, p)

		### write lammps input file
		writeInput(outSimFold, strands, complements, is_half_bead, nhyb, nangle, p)

	### reminder of any flags
	if p.paramFlag:
		print("\n!!! Warning !!!")
		print("At least one flag was raised when setting parameters.")


################################################################################
### File Handlers

### read input file
def readInput(inFile=None, cadFile=None, rstapFile=None, oxFiles=None, nstep_relax=1E6, nstep_fold=None, nstep_hold=0, dump_every=1E4, dbox=None, T_init=25, T_final=25, ncopy_stap=1, circularScaf=True, scaf_shift=0, forceBind=False, startBound=False, seqDepHyb=False, misbinding=False, nlevel_U=1, npoint_T=1):

	### set oxDNA files
	topFile = oxFiles[0] if oxFiles is not None else None
	confFile = oxFiles[1] if oxFiles is not None else None

	### list keys that can have 'None' as their final value
	allow_none_default = {'rstapFile','topFile','confFile'}

	### define parameters with their default values
	param_defaults = {
		'cadFile':			cadFile,		# str			- name of caDNAno file (required)
		'rstapFile':		rstapFile,		# str			- name of reserved staples file
		'topFile':			topFile,		# str			- name of topology file
		'confFile':			confFile,		# str			- name of configuration file
		'nstep_relax': 		nstep_relax,	# steps			- number of relaxation steps (relax to init temperature)
		'nstep_fold': 		nstep_fold,		# steps			- number of folding steps (init to final temperature)
		'nstep_hold': 		nstep_hold,		# steps			- number of holding steps (stay at final temperature)
		'dump_every': 		dump_every,		# steps			- number of steps between positions dumps
		'dt': 				0.01,			# ns			- integration time step
		'dbox': 			dbox,			# nm			- periodic boundary diameter (required)
		'T_relax':			200,			# C				- relaxation temperature (if starting bound, automatically set to initial temperature)
		'T_init':			T_init,			# C				- initial temperature (begining of folding stage)
		'T_final':			T_final,		# C 			- final temperature (end of folding stage)
		'ncopy_stap': 		ncopy_stap,		# int			- number of copies for each staple
		'circularScaf':		circularScaf,	# bool			- whether the scaffold is circular
		'scaf_shift':		scaf_shift,		# int			- if linear scaffold, bead shift for cut location (3' end chasing 5' end)
		'forceBind': 		forceBind,		# bool			- whether to force hybridization (not applied if >1 staple copies)
		'startBound': 		startBound,		# bool			- whether to start at caDNAno (or oxDNA, if files provided) positions
		'seqDepHyb': 		seqDepHyb,		# bool			- whether to use sequence dependent hybridization energies
		'misbinding':		misbinding,		# bool			- whether to include misbinding (only scaf-stap currently)
		'nlevel_U':			nlevel_U,		# int			- number of temperatures at which to define hybridization energy
		'npoint_T':			npoint_T,		# int			- number of hybridization energy levels
		'debug': 			True,			# bool			- whether to include debugging output
		'nnt_bead':			8,				# int			- number of nucleotides per bead
		'sigma':			2.14,			# nm			- WCA distance parameter
		'epsilon':			4.0,			# kcal/mol		- WCA energy parameter
		'r12_eq':			2.72,			# nm			- equilibrium bead separation
		'k_x': 				120.0,			# kcal/mol/nm2	- backbone spring constant (standard definition)
		'dsLp': 			50.0,			# nm			- persistence length of dsDNA
		'r12_cut_hyb':		2.0,			# nm			- hybridization potential cutoff radius
		'U_hyb':			10.0,			# kcal/mol		- default depth of hybridization potential
		'U_hyb_max':		14.0,			# kcal/mol		- strongest magnitude of hybridization energy allowed
		'U_hyb_min':		4.0,			# kcal/mol		- weakest magnitude of hybridization energy to consider
		'U_mis_min':		6.0,			# kcal/mol		- weakest magnitude of hybridization energy to consider
		'salt':				1.0,			# M				- salt concentration (only affects hybridization energy calculation)
	}

	### define types for each parameter
	param_types = {
		'cadFile':			str,
		'rstapFile':		str,
		'topFile':			str,
		'confFile':			str,
		'nstep_relax':		lambda x: int(float(x)),
		'nstep_fold':		lambda x: int(float(x)),
		'nstep_hold':		lambda x: int(float(x)),
		'dump_every':		lambda x: int(float(x)),
		'dt':				float,
		'dbox':				float,
		'T_relax':			float,
		'T_init':			float,
		'T_final':			float,
		'ncopy_stap':		int,
		'circularScaf':		lambda x: x.lower() == 'true',
		'scaf_shift':		int,
		'forceBind':		lambda x: x.lower() == 'true',
		'startBound':		lambda x: x.lower() == 'true',
		'seqDepHyb':		lambda x: x.lower() == 'true',
		'misbinding':		lambda x: x.lower() == 'true',
		'nlevel_U':			int,
		'npoint_T':			int,
		'debug':			lambda x: x.lower() == 'true',
		'nnt_bead':			int,
		'sigma':			float,
		'epsilon':			float,
		'r12_eq':			float,
		'k_x':				float,
		'dsLp':				float,
		'r12_cut_hyb':		float,
		'U_hyb':			float,
		'U_hyb_max':		float,
		'U_hyb_min':		float,
		'U_mis_min':		float,
		'salt':				float,
	}

	### store parsed parameters
	params = {}

	### read parameters from file
	if inFile is not None:
		ars.checkFileExist(inFile,'input')
		with open(inFile, 'r') as f:
			for line in f:
				line = line.strip()
				if not line or line.startswith('#'):
					continue
				if '=' not in line:
					print(f"Error: Invalid line in input file: {line}\n")
					sys.exit()
				key, value = map(str.strip, line.split('=', 1))
				if key not in param_defaults:
					print(f"Error: Unknown parameter: {key}\n")
					sys.exit()
				try:
					params[key] = param_types[key](value)
				except:
					print(f"Error: Cannot parse value for '{key}': {value}\n")
					sys.exit()

	### apply defaults and check for required values
	for key, default in param_defaults.items():
		if key not in params:
			if default is None:
				if key not in allow_none_default:
					print(f"Error: Missing required parameter: {key}\n")
					sys.exit()
			params[key] = default

	### get caDNAno file
	cadFile = params['cadFile']
	del params['cadFile']
	ars.checkFileExist(cadFile,"caDNAno")

	### get reserved staples file
	rstapFile = params['rstapFile']
	del params['rstapFile']
	if rstapFile is not None:
		ars.checkFileExist(rstapFile,"reserved staples")
	params['reserveStap'] = False if rstapFile is None else True

	### get topology file
	topFile = params['topFile']
	del params['topFile']
	if topFile is not None and not startBound:
		print("Flag: oxDNA topology file given but not used.")

	### get conformation file
	confFile = params['confFile']
	del params['confFile']
	if confFile is not None and not startBound:
		print("Flag: oxDNA configuration file given but not used.")

	### set oxDNA files
	if topFile is not None and confFile is not None:
		oxFiles = [topFile, confFile]
	elif topFile is not None:
		print("Flag: oxDNA topology file given without configuration file, not using.")
	elif confFile is not None:
		print("Flag: oxDNA configuration file given without topology file, not using.")

	### edit default if starting bound
	if params['startBound'] == True:
		params['T_relax'] = params['T_init']

	### convert into parameters class and return
	p = parameters.parameters(params)
	return cadFile, rstapFile, oxFiles, p


### read reserved staples file
def readRstap(rstapFile, p):
	is_reserved_strand = np.zeros(p.nstrand, dtype=bool)

	### skip if not reserving staples
	if not p.reserveStap:
		return is_reserved_strand

	### read staples
	ars.checkFileExist(rstapFile,"reserved staples")
	with open(rstapFile, 'r') as f:
		reserved_strands = [ int(line.strip())-1 for line in f ]
	for si in range(len(reserved_strands)):
		is_reserved_strand[reserved_strands[si]] = True

	### return strand reservations status
	return is_reserved_strand


### write lammps geometry file, for simulation
def composeGeo(outSimFold, strands, backbone_neighbors, complements, is_half_bead, is_crossover, is_reserved_strand, cadFile, oxFiles, p):
	print("Writing simulation geometry file...")

	### initailize positions
	if p.startBound:
		stap_offset = 0.01
		if oxFiles is not None:
			r = utils.initPositionsOxDNA(cadFile, oxFiles[0], oxFiles[1])[0]
		else:
			r = utils.initPositionsCaDNAno(cadFile, r12_helix=p.r12_eq)[0]
		for bi in range(p.n_scaf,p.nbead):
			r[bi] += stap_offset*ars.randUnitVec(rng=p.rng)
		if p.reserveStap:
			r = randomStapPositions(r, strands, is_reserved_strand, p)
	else:
		r = initPositions(strands, p)

	### initialize
	molecules = np.ones(p.nbead,dtype=int)
	types = np.ones(p.nbead,dtype=int)
	size = 2*np.ones(p.nbead,dtype=float)
	hyb_status = np.zeros(p.nbead,dtype=int)
	bonds = np.zeros((0,3),dtype=int)
	angles = np.zeros((0,4),dtype=int)

	### pad identity arrays for staple copies
	for ci in range(p.ncopy_stap-1):
		is_crossover = np.hstack((is_crossover,is_crossover[p.n_scaf:p.n_ori]))
		is_half_bead = np.hstack((is_half_bead,is_half_bead[p.n_scaf:p.n_ori]))

	### half bead adjustments
	size[is_half_bead>0] = 1

	### adjustments for staples
	for ci in range(p.ncopy_stap):
		for obi in range(p.n_scaf,p.n_ori):
			rbi = obi + ci*p.n_stap
			molecules[rbi] = strands[obi] + ci*(p.nstrand-1) + 1
			types[rbi] = 2
			if is_reserved_strand[strands[obi]] and not (p.startBound or p.forceBind):
				types[rbi] = 3
				r[rbi] = [0,0,0]

	### scaffold backbone bonds
	for bi in range(p.n_scaf-1):
		bonds = np.append(bonds,[[1,bi+1,bi+2]],axis=0)

	### scaffold end-to-end bond
	if p.circularScaf:
		bonds = np.append(bonds,[[1,p.n_scaf,1]],axis=0)

	### staple backbone bonds
	for ci in range(p.ncopy_stap):
		for obi in range(p.n_scaf,p.n_ori):
			if backbone_neighbors[obi][1] != -1:
				if is_reserved_strand[strands[obi]] and not (p.startBound or p.forceBind):
					type = 2
				else:
					type = 1
				atom1 = obi + ci*p.n_stap + 1
				atom2 = backbone_neighbors[obi][1] + ci*p.n_stap + 1
				bonds = np.append(bonds,[[type,atom1,atom2]],axis=0)

	### hybridization bonds
	nhyb = 0
	for bi in range(p.n_scaf):
		for comp in complements[bi]:
			nhyb += 1
			if not is_reserved_strand[strands[comp]] and (p.forceBind or p.startBound):
				type = 3
				atom1 = bi + 1
				atom2 = comp + 1
				bonds = np.append(bonds,[[type,atom1,atom2]],axis=0)
				min_size = min([size[bi],size[comp]])
				hyb_status[bi] += min_size
				hyb_status[comp] += min_size

	### half bonds
	for bi in range(p.n_ori):
		if len(complements[bi]) == 2 and hyb_status[bi] == 2:
			type = p.nlevel_U + 3
			atom1 = complements[bi][0] + 1
			atom2 = complements[bi][1] + 1
			bonds = np.append(bonds,[[type,atom1,atom2]],axis=0)

	### angles
	nangle = 0
	for bi in range(p.n_scaf):
		bi_5p = backbone_neighbors[bi][0]
		bi_3p = backbone_neighbors[bi][1]
		if bi_5p != -1 and bi_3p != -1:
			if len(complements[bi_5p]) and len(complements[bi]) and len(complements[bi_3p]):
				nangle += 1
				if p.startBound or p.forceBind:
					if (not any([ is_reserved_strand[strands[comp]] for comp in complements[bi_5p] ]) and
						not any([ is_reserved_strand[strands[comp]] for comp in complements[bi] ]) and
						not any([ is_reserved_strand[strands[comp]] for comp in complements[bi_5p] ]) ):
						type = is_crossover[bi] + 1
						atom1 = bi_5p +  1
						atom2 = bi + 1
						atom3 = bi_3p + 1
						angles = np.append(angles,[[type,atom1,atom2,atom3]],axis=0)

	### compile extras
	extras = np.column_stack((size,hyb_status,is_crossover))

	### write geometry file
	outGeoFile = outSimFold + "geometry.in"
	ars.writeGeo(outGeoFile, p.dbox, r, molecules, types, bonds, angles, natomType=3, nbondType=3+p.nlevel_U, nangleType=2, extras=extras, x_precision=4, e_precision=0)

	### return positions
	return r, nhyb, nangle


### write lammps geometry file, for visualization
def composeGeoVis(outSimFold, strands, backbone_neighbors, r, p):

	### initialize
	molecules = np.ones(p.nbead,dtype=int)
	types = np.ones(p.nbead,dtype=int)
	bonds = np.zeros((0,3),dtype=int)

	### compile atom information
	for ci in range(p.ncopy_stap):
		for obi in range(p.n_scaf,p.n_ori):
			rbi = obi + ci*p.n_stap
			molecules[rbi] = strands[obi] + ci*(p.nstrand-1) + 1
			types[rbi] = 2

	### scaffold backbone bonds
	for bi in range(p.n_scaf-1):
		bonds = np.append(bonds,[[1,bi+1,bi+2]],axis=0)

	### scaffold end-to-end bond
	if p.circularScaf:
		bonds = np.append(bonds,[[1,p.n_scaf,1]],axis=0)

	### staple backbone bonds
	for ci in range(p.ncopy_stap):
		for obi in range(p.n_scaf,p.n_ori):
			if backbone_neighbors[obi][1] != -1:
				type = 1
				atom1 = obi + ci*p.n_stap + 1
				atom2 = backbone_neighbors[obi][1] + ci*p.n_stap + 1
				bonds = np.append(bonds,[[type,atom1,atom2]],axis=0)

	### write file
	outGeoFile = outSimFold + "geometry_vis.in"
	ars.writeGeo(outGeoFile, p.dbox, r, molecules, types, bonds)


### write input file for lammps
def writeInput(outSimFold, strands, complements, is_half_bead, nhyb, nangle, p):
	print("Writing input file...")

	### computational parameters
	verlet_skin				= 2		# nm			- width of neighbor list skin (force cut to neigh cut)
	neigh_every				= 10	# steps			- how often to consider updating neighbor list
	bond_res 				= 0.1	# nm			- distance between tabular bond interpolation points
	react_every_bondPre		= 1E2	# steps			- how often to check for new pre bonds
	react_every_bondHalf	= 1E2	# steps			- how often to check for new half bonds
	react_every_bondHyb		= 1E2	# steps			- how often to check for new hybridization bonds
	react_every_angleAct	= 1E2	# steps			- how often to check for new angles
	react_every_angleLp		= 1E2	# steps			- how often to update angle stiffness
	r12_cut_react_bondHyb	= 2		# nm			- cutoff radius for hybridization bonds
	r12_cut_react_bondPre	= 4		# nm			- cutoff radius for pre bonds
	dtheta_cut_react		= 30	# deg			- maximum angle deviation from equilibrium
	k_theta_crossover		= 38	# kcal/mol/rad2	- bending constant for crossovers
	comm_cut				= 7		# nm			- communication cutoff
	U_barrier_comm			= 10	# kcal/mol		- energy barrier to exceeding communication cutoff
	F_forceBind				= 0		# kcal/mol/nm	- force to apply for forced binding

	### calculated parameters
	r12_cut_WCA = p.sigma*(2**(1/6))	# nm		- pairwise interaction force cutoff
	gamma_t = 6*np.pi*0.8472*1.28		# ag/ns		- translational gamma
	btype_dummy_hyb = 3 + p.nlevel_U	# int		- hybridization dummy bond type

	### check neighbor list cutoff
	if r12_cut_WCA + verlet_skin < r12_cut_react_bondPre:
		print("Flag: Pre bond reaction cutoff exceeds neighbor list cutoff.")

	### adjust comm_cut for forced binding
	if p.forceBind:
		comm_cut = int(np.sqrt(3)*p.dbox+1)

	### calculate hybridization levels
	if p.nlevel_U > 1:
		U_hyb_levels = np.linspace(p.U_hyb_min, p.U_hyb_max, p.nlevel_U)
	else:
		U_hyb_levels = [ p.U_hyb ]

	### write hybridization parameters file
	writeHybParams(outSimFold, strands, complements, is_half_bead, U_hyb_levels, p)

	### write hybridization bond table
	names_hybBond, npoint_hybBond = writeHybBonds(outSimFold, U_hyb_levels, F_forceBind, comm_cut, U_barrier_comm, bond_res, p)

	### write persistence length parmaeters file
	writeLpParams(outSimFold, p)

	### open file
	outLammpsFile = outSimFold + "lammps.in"
	with open(outLammpsFile, 'w') as f:

		### header
		f.write(
			"\n#------ Begin Input ------#\n"
			"# Written by dnafold_lmp.py\n")

		### initialize environment
		f.write(
			"\n## Environment\n"
			"units           nano\n"
			"dimension       3\n"
			"boundary        p p p\n"
			"atom_style      molecular\n")

		### read geometry data
		f.write(
			"\n## Geometry\n"
			"fix extras      all property/atom i_size i_hyb_status i_is_crossover ghost yes\n"
			"read_data       geometry.in fix extras NULL Extras &\n"
			"                extra/bond/per/atom 10 &\n"
			"                extra/angle/per/atom 10 &\n"
			"                extra/special/per/atom 100\n")

		### neighbor list
		f.write(
			"\n## Parameters\n"
		   f"neighbor        {verlet_skin:0.2f} bin\n"
		   f"neigh_modify    every {int(neigh_every)}\n"
		   f"pair_style      hybrid zero 0.0 lj/cut {r12_cut_WCA:0.2f}\n"
			"pair_modify     pair lj/cut shift yes\n"
		   f"pair_coeff      * * lj/cut {p.epsilon*6.96:0.2f} {p.sigma:0.2f} {r12_cut_WCA:0.2f}\n"
		   f"pair_coeff      * 3 zero\n"
			"special_bonds   lj 0.0 1.0 1.0\n"
		   f"comm_modify     cutoff {comm_cut}\n")

		### basic bonded interactions
		f.write(
		   f"bond_style      hybrid zero harmonic table linear {npoint_hybBond}\n"
		   f"bond_coeff      1 harmonic {p.k_x*6.96/2:0.2f} {p.r12_eq:0.2f}\n"
		   f"bond_coeff      2 zero\n")

		### misbinding bonds
		for i in range(p.nlevel_U): f.write(
		   f"bond_coeff      {i+3} table hyb_bonds.txt {names_hybBond[i]}\n")

		### dummy bond (for reserved staples)
		f.write(
		   f"bond_coeff      {btype_dummy_hyb} zero\n")

		### angled interactions
		f.write(
		   f"angle_style     harmonic\n"
			"angle_coeff     1 0 180\n"
		   f"angle_coeff     2 {k_theta_crossover:0.2f} 90\n")

		### group atoms
		f.write(
			"group           scaf type 1\n"
			"group           stap type 2\n"
		   f"group           mobile type 1 2\n"
		   f"thermo          {int(p.dump_every*10)}\n")

		### temperature
		if p.T_final == p.T_init: f.write(
		   f"variable        T equal {p.T_init+273.15}\n")
		else: f.write(
		   f"variable        T equal ramp({p.T_init+273.15},{p.T_final+273.15})\n")

		### relax without reactions
		if p.nstep_relax > 0 and not p.startBound: f.write(
			"\n## Relaxation\n"
		   f"fix             tstat mobile langevin {p.T_relax+273.15} {p.T_init+273.15} {1/gamma_t:0.4f} {p.rseed}\n"
			"fix             move mobile nve/limit 0.1\n"
		   f"timestep        {p.dt}\n"
		   f"run             {int(p.nstep_relax)}\n"
		    "unfix           move\n"
			"reset_timestep  0\n")

		### reactions
		if not p.forceBind: f.write(
			"\n## Reactions\n"
		   f"fix             dna1 all dnafold/bond/pre {int(react_every_bondPre)} {r12_cut_react_bondPre:.2f} {btype_dummy_hyb} hyb_params.txt v_T\n"
		   f"fix             dna2 all dnafold/bond/half {int(react_every_bondHalf)} {r12_cut_react_bondPre:.2f} {btype_dummy_hyb}\n"
		   f"fix             dna3 all dnafold/bond/hyb {int(react_every_bondHyb)} {r12_cut_react_bondHyb:.2f} {btype_dummy_hyb} hyb_params.txt v_T\n"
		   f"fix             dna4 scaf dnafold/angle/hyb {int(react_every_angleAct)} {dtheta_cut_react}\n"
		   f"fix             dna5 scaf dnafold/angle/lp {int(react_every_angleLp)} {p.r12_eq:0.2f} lp_params.txt v_T\n")
	
		### relax with reactions
		if p.nstep_relax > 0 and p.startBound: f.write(
			"\n## Relaxation\n"
		   f"fix             tstat mobile langevin {p.T_relax+273.15} {p.T_init+273.15} {1/gamma_t:0.4f} {p.rseed}\n"
			"fix             move mobile nve/limit 0.1\n"
		   f"timestep        {p.dt}\n"
		   f"run             {int(p.nstep_relax)}\n"
		    "unfix           move\n"
			"reset_timestep  0\n")

		### binding updates
		f.write(
			"\n## Updates\n"
			"compute         bond_energies all bond/local engpot\n"
			"compute         angle_energies all angle/local eng\n"
		   f"fix             bond_hist all ave/histo {int(p.dump_every)} 1 {int(p.dump_every)} {-U_hyb_levels[-1]*6.96:.2f} -1E-6 1 c_bond_energies mode vector\n"
		   f"fix             angle_hist all ave/histo {int(p.dump_every)} 1 {int(p.dump_every)} 1E-6 1E6 1 c_angle_energies mode vector\n"
			"variable        hyb_count equal f_bond_hist[1]\n"
			"variable        angle_count equal f_angle_hist[1]\n"
			"variable        var_step equal step\n"
		   f"fix             print_hyb all print {int(p.dump_every)} &\n"
			"                \"Timestep ${var_step}  |  ${hyb_count}/"
						   f"{nhyb}" + " hybridizations  |  ${angle_count}/"
						   f"{nangle}" + " angles activated\"\n")

		### debug output
		if p.debug:
			f.write(
			"\n## Debugging\n"
			"compute         A1 all angle/local theta eng\n"
			"compute         A2 all property/local atype aatom1 aatom2 aatom3\n"
		   f"dump            A all local {int(p.dump_every)} dump_angles.dat index c_A1[*] c_A2[*]\n"
		   f"dump            H all custom {int(p.dump_every)} dump_hyb_status.dat id i_size i_hyb_status\n"
			"dump_modify     H sort id append yes\n"
			"bond_write      3 1000 0.01 5 dump_bond.txt hybL1\n")

		### output
		f.write(
			"\n## Output\n"
		   f"dump            T all custom {int(p.dump_every)} trajectory.dat id mol xs ys zs\n"
			"dump_modify     T sort id append yes\n"
			"compute         B1 all property/local btype batom1 batom2\n"
			"compute         B2 all bond/local dist engpot\n"
		   f"dump            B all local {int(p.dump_every)} dump_bonds.dat index c_B1[*] c_B2[*]\n"
			"dump_modify     B append yes sort 5\n"
		   f"restart         {int(p.dump_every/2)} restart_binary1.out restart_binary2.out\n")

		### fold stage
		f.write(
			"\n## Fold\n"
		   f"fix             tstat mobile langevin {p.T_init+273.15} {p.T_final+273.15} {1/gamma_t:0.4f} {p.rseed}\n"
			"fix             move mobile nve\n"
		   f"timestep        {p.dt}\n"
		   f"run             {int(p.nstep_fold)}\n"
			"write_data      restart_geometry.out\n")

		### hold stage
		if p.nstep_hold > 0: f.write(
			"\n## Hold\n"
		   f"fix             tstat mobile langevin {p.T_final+273.15} {p.T_final+273.15} {1/gamma_t:0.4f} {p.rseed}\n"
		   f"run             {int(p.nstep_hold)}\n"
			"write_data      restart_geometry.out\n")


### write table for hybridization bond
def writeHybBonds(outSimFold, U_hyb_levels, F_forceBind, comm_cut, U_barrier_comm, bond_res, p):
	npoint = int(comm_cut/bond_res+1)
	len_nlevel = len(str(p.nlevel_U))
	names = [None]*p.nlevel_U

	### write file
	bondFile = outSimFold + "hyb_bonds.txt"
	with open(bondFile, 'w') as f:

		### loop over bonds
		for i in range(p.nlevel_U):
			names[i] = f"hybL{i+1:{len_nlevel}.0f}"

			### header
			f.write(f"hybL{i+1:{len_nlevel}.0f}\n")
			f.write(f"N {npoint}\n")
			f.write("\n# r U(r) F(r)\n")
			
			### loop over points
			for j in range(npoint):
				r12 = j * bond_res
				if r12 < p.r12_cut_hyb:
					U = (U_hyb_levels[i]*6.96)*(r12/p.r12_cut_hyb-1)
					F = -(U_hyb_levels[i]*6.96)/p.r12_cut_hyb
				elif p.forceBind:
					U = 6.96*F_forceBind*(r12-p.r12_cut_hyb)
					F = -6.96*F_forceBind
				elif r12 > comm_cut - 1:
					U = 6.96*U_barrier_comm*(r12-(comm_cut-1))**2
					F = -6.96*U_barrier_comm*(r12-(comm_cut-1))*2
				else:
					U = 0
					F = 0

				### write point to file
				f.write(f"{j+1} {r12:.4f} {U:.4f} {F:.4f}\n")
			f.write("\n")

	### result
	return names, npoint


### write hybridization parameters file
def writeHybParams(outSimFold, strands, complements, is_half_bead, U_hyb_levels, p):
	hybFile = outSimFold + "hyb_params.txt"

	### set sequences
	seqs = getSequences(complements, is_half_bead, p)

	### calculate hybridization energies
	T_min = min([p.T_init,p.T_final])
	T_max = max([p.T_init,p.T_final])
	Ts = np.linspace(T_min,T_max,p.npoint_T)
	U_all = np.zeros((p.nbead,p.nbead,p.npoint_T))
	for ti in range(p.npoint_T):
		U_all[:,:,ti] = calcInteractions(seqs, strands, complements, is_half_bead, Ts[ti], p)

	### count digits
	len_natom = len(str(p.nbead))
	len_btype = len(str(p.nlevel_U+2))
	len_U = len(str(int(np.max(U_all))))

	### write file
	with open(hybFile, 'w') as f:

		### bond types header
		f.write("TYPES\n")
		if p.debug:
			f.write("# type U[kcal/mol]\n")

		### bond types
		for i in range(p.nlevel_U):
			f.write(f"{int(i+3):<{len_btype}} {U_hyb_levels[i]:.2f}\n")

		### temperature precision
		precision = 2
		if all([np.mod(round(T*10**precision),precision)==0 for T in Ts]):
			precision = 0

		### temperature header
		f.write("\nTEMPS\n")
		if p.debug:
			if p.npoint_T == 1:
				f.write("# T[C]\n")
			elif p.npoint_T == 2:
				f.write("# T1[C] T2[C]\n")
			else:
				f.write("# T1[C] T2[C] ...\n")

		### temperatures
		f.write(" ".join(f"{T:.{precision}f}" for T in Ts) + "\n")

		### pairs header
		f.write("\nPAIRS\n")
		if p.debug:
			f.write("# ID1 ID2 comp ")
			if p.npoint_T == 1:
				f.write("U_{T1}[kcal/mol]\n")
			elif p.npoint_T == 2:
				f.write("U_{T1,T2}[kcal/mol]\n")
			else:
				f.write("U_{T1,T2,...}[kcal/mol]\n")

		### paris
		for i in range(p.nbead):
			for j in range(p.nbead):
				if U_all[i,j,0] > 0:
					f.write(f"{int(i+1):<{len_natom}} {int(j+1):<{len_natom}} ")
					f.write(f"{int(j in complements[i])} ")
					for ti in range(p.npoint_T):
						f.write(f"{U_all[i,j,ti]:>{len_U}.2f} ")
					f.write("\n")


### write persistence length parameters file
def writeLpParams(outSimFold, p):
	LpFile = outSimFold + "lp_params.txt"

	### write file
	with open(LpFile, 'w') as f:
		if p.debug:
			f.write("# T[C] Lp[nm]\n")
		f.write("5  53.4\n")
		f.write("25 48.1\n")
		f.write("42 44.1\n")
		f.write("60 36.0\n")


################################################################################
### Position Initialization

### calculate the positions of a swirl, given set parameters
def staticSwirl(nbead, amplitude, nperiod, radius, r12_eq, nsubstep):
	r = np.zeros((nbead,3))
	nsubstep = 20
	w = 0; z = 0
	for bi in range(nbead):
		for i in range(nsubstep):
			v = amplitude*nperiod/radius*np.cos(w*nperiod/radius)
			w += r12_eq/nsubstep/np.sqrt(1+v**2)
		r[bi,0] = radius*np.cos(w/radius)
		r[bi,1] = radius*np.sin(w/radius)
		r[bi,2] = amplitude*np.sin(nperiod*w/radius)
		mismatch = np.linalg.norm(r[0]-r[bi]) - r12_eq
		if bi > 1 and mismatch < 0:
			if bi < nbead/nperiod:
				print("Error: Too dense to initiate swirl, try again with larger box.\n")
				sys.exit()
			mismatch += r12_eq*(bi-nbead+1)
			return r, mismatch
	return r, mismatch


### initialize the positions of a swirl, adjusting the parameters to ensure end-to-end connectivity
def initPositionsSwirl(nbead, dbox, r12_eq, box_frac, nsubstep, max_iteration, tolerance):
	r = np.zeros((nbead,3))
	l = r12_eq*nbead
	if l/np.pi < box_frac*dbox:
		radius = l/np.pi/2
		for bi in range(nbead):
			r[bi,0] = radius*np.cos(bi/nbead*2*np.pi)
			r[bi,1] = radius*np.sin(bi/nbead*2*np.pi)
			r[bi,2] = 0
		print("Initialized scaffold as circle.")
		points = np.zeros((1,nbead,3))
		points[0] = r
	else:
		radius = box_frac*dbox/2
		pf = l/(np.pi*box_frac*dbox)
		nperiod = np.ceil((pf-0.4)/0.6)
		amplitude = (l/np.pi-0.4*box_frac*dbox)/(0.6*2*nperiod)
		r, mismatch = staticSwirl(nbead, amplitude, nperiod, radius, r12_eq, nsubstep)
		points = np.zeros((max_iteration,nbead,3))
		points[0] = r
		iteration = 0
		while abs(mismatch) > tolerance:
			if iteration == max_iteration:
				break
			else:
				iteration += 1
				amplitude += -mismatch/(np.pi*0.6*2*nperiod)
				r, mismatch = staticSwirl(nbead, amplitude, nperiod, radius, r12_eq, nsubstep)
				points[iteration] = r
		points = points[:iteration+1]
		if iteration < max_iteration:
			print(f"Swirl converged after {iteration} iteration.")
		else:
			print("Flag: Swirl did not converge.")
	return r, points


### initialize positions, keeping strands together
def initPositions(strands, p):
	print("Initializing positions...")

	### parameters
	max_nfail_strand = 20
	max_nfail_bead = 20

	### initializations
	nbead_placed = p.n_scaf
	nbead_locked = p.n_scaf
	nstrand_locked = 1
	r = np.zeros((p.nbead,3))

	### scaffold positions
	r[:p.n_scaf] = initPositionsSwirl(p.n_scaf, p.dbox, p.r12_eq, 0.8, 100, 100, p.r12_eq/4)[0]

	### loop over beads
	nfail_strand = 0
	while nbead_placed < p.nbead:
		rbi = nbead_placed
		obi = rbi2obi(rbi, p)

		### attempt to place bead
		nfail_bead = 0
		while True:

			### position linked to previous bead
			if strands[obi] == strands[obi-1]:
				r_propose = ars.applyPBC(r[rbi-1] + p.r12_eq*ars.randUnitVec(p.rng), p.dbox)

			### random position for new strand
			else:
				r_propose = ars.randPos(p.dbox, p.rng)

			### evaluate position, break loop if no overlap
			if not ars.checkOverlap(r_propose,r[:rbi],p.sigma,p.dbox):
				break

			### if loop not broken update bead fail count
			nfail_bead += 1

			### break bead loop if too much failure
			if nfail_bead == max_nfail_bead:
				break

		### set position if all went well
		if nfail_bead < max_nfail_bead:
			r[rbi] = r_propose
			nbead_placed += 1

			### update locked strands if end of strand
			if obi+1 == p.n_ori or strands[obi] < strands[obi+1]:

				### debug output
				if p.debug and nfail_strand:
					print(f"Failed {nfail_strand} times when placing strand {nstrand_locked}.")

				### updates
				nbead_locked += sum(strands==strands[obi])
				nstrand_locked += 1
				nfail_strand = 0

		### reset strand if too much failure
		else:
			nfail_strand += 1
			nbead_placed = nbead_locked

			### give up if too many strand failures
			if nfail_strand == max_nfail_strand:
				print("Error: Could not place beads, try again with larger box.\n")
				sys.exit()

	### return positions
	return r


### initialize positions of given staples, keeping strands together
def randomStapPositions(r, strands, is_reserved_strand, p):
	print("Randomizing reserved staple positions...")

	### parameters
	max_nfail_strand = 20
	max_nfail_bead = 20

	### initializations
	nbead_placed = p.n_scaf
	nbead_locked = p.n_scaf
	nstrand_locked = 1

	### loop over beads
	nfail_strand = 0
	while nbead_placed < p.nbead:
		rbi = nbead_placed
		obi = rbi2obi(rbi, p)
		nfail_bead = 0

		### set to current position for regular beads
		if not is_reserved_strand[strands[obi]]:
			r_propose = r[rbi]

		### placement loop for reserved beads
		else:
			while True:

				### position linked to previous bead
				if strands[obi] == strands[obi-1]:
					r_propose = ars.applyPBC(r[rbi-1] + p.r12_eq*ars.randUnitVec(p.rng), p.dbox)

				### random position for new strand
				else:
					r_propose = ars.randPos(p.dbox, p.rng)

				### evaluate position, break loop if no overlap
				if not ars.checkOverlap(r_propose,r[:rbi],p.sigma,p.dbox):
					break

				### if loop not broken update bead fail count
				nfail_bead += 1

				### break bead loop if too much failure
				if nfail_bead == max_nfail_bead:
					break

		### set position if all went well
		if nfail_bead < max_nfail_bead:
			r[rbi] = r_propose
			nbead_placed += 1

			### update locked strands if end of strand
			if obi+1 == p.n_ori or strands[obi] < strands[obi+1]:

				### debug output
				if p.debug:
					print(f"Placed staple {nstrand_locked} after {nfail_strand} failures.")

				### updates
				nbead_locked += sum(strands==strands[obi])
				nstrand_locked += 1
				nfail_strand = 0

		### reset strand if too much failure
		else:
			nfail_strand += 1
			nbead_placed = nbead_locked

			### give up if too many strand failures
			if nfail_strand == max_nfail_strand:
				print("Error: Could not place beads, try again with larger box.\n")
				sys.exit()

	### return positions
	return r


################################################################################
### Sequence

### generate random sequence
def getSequences(complements, is_half_bead, p):
	useM13 = True
	m13file = "m13mp18.txt"
	bases = list('ATCG')
	seqs = [None]*p.nbead

	### get scaffold sequence length
	nnt_scaf = int(p.nnt_bead*sum(is_half_bead==0) + (p.nnt_bead//2)*sum(is_half_bead>0))

	### check sequence source
	if useM13 and nnt_scaf > 7249:
		print("Warning: Scaffold longer than m13 sequence, using random sequence instead.")
		useM13 = False

	### selecting scaffold from viral sequence
	if useM13:
		ars.checkFileExist(m13file, "m13")
		with open(m13file) as f:
			m13seq = f.readlines()[0]
		ni = p.rng_seq.integers(len(m13seq)-nnt_scaf+1)
		for bi in range(p.n_scaf):
			nnt = p.nnt_bead//2 if is_half_bead[bi] else p.nnt_bead
			seqs[bi] = m13seq[ni:ni+nnt]
			ni += nnt

	### selecting each scaffold base randomly
	else:
		for bi in range(p.n_scaf):
			nnt = p.nnt_bead//2 if is_half_bead[bi] else p.nnt_bead
			seqs[bi] = ''.join(p.rng_seq.choice(bases, nnt))

	### staples
	for bi in range(p.n_scaf,p.nbead):

		### 0 complements
		if len(complements[bi]) == 0:
			nnt = p.nnt_bead//2 if is_half_bead[bi] else p.nnt_bead
			seqs[bi] = ''.join(p.rng_seq.choice(bases, nnt))

		### 1 complement
		elif len(complements[bi]) == 1:
			bi_comp = complements[bi][0]

			### both half or both whole
			if is_half_bead[bi] == is_half_bead[bi_comp]:
				seqs[bi] = getComplement(seqs[bi_comp])

			### staple half
			elif is_half_bead[bi] == 1:
				seqs[bi] = getComplement(seqs[bi_comp][4:])
			elif is_half_bead[bi] == 2:
				seqs[bi] = getComplement(seqs[bi_comp][:4])

			### scaffold half
			else:
				seq_rand = ''.join(p.rng_seq.choice(bases, p.nnt_bead//2))
				seq_comp = getComplement(seqs[bi_comp])
				if is_half_bead[bi_comp] == 1:
					seqs[bi] = seq_rand + seq_comp
				else:
					seqs[bi] = seq_comp + seq_rand

		### 2 complements
		else:
			comp1 = complements[bi][0]
			comp2 = complements[bi][1]
			seq1 = getComplement(seqs[comp1])
			seq2 = getComplement(seqs[comp2])
			if is_half_bead[comp1] == 1:
				seqs[bi] = seq2 + seq1
			else:
				seqs[bi] = seq1 + seq2

	### result
	return seqs


### calcualte and process interaction energies from Santa Lucia parameters
def calcInteractions(seqs, strands, complements, is_half_bead, T, p):
	print("Calculating interaction energies...")

	### determine whether to import scipy
	if p.seqDepHyb or p.npoint_T > 1:
		from scipy.optimize import fsolve

	### sequence dependence, setup nupack
	if p.seqDepHyb:
		from nupack import Model
		from nupack import structure_energy
		from nupack import mfe

		### set nupack model
		modelDNA = Model(material='dna', celsius=T, sodium=p.salt)

	### if no sequence dependence, determine uniform energy
	else:

		### temperature dependent energy
		if p.npoint_T > 1:
			deltaG = getDeltaGtrend(T)
			U_hyb = estimateUhyb(deltaG, p.r12_cut_hyb, T, fsolve)
			U_hyb = max([0,U_hyb])

		### truly uniform energy
		else:
			U_hyb = p.U_hyb

	### initialize
	U_all = np.zeros((p.nbead, p.nbead))

	### calculate lowest temperature
	T_min = min([p.T_init, p.T_final])

	### for misbinding
	if p.seqDepHyb and p.misbinding:
		deltaGs = calcDeltaGmisAll(seqs, strands, modelDNA, mfe, p)

	### loop over scaffold beads
	for i in range(p.n_scaf):

		### sequence dependent energies
		if p.seqDepHyb:

			### any scaffold/staple pair
			if p.misbinding:
				for j in range(p.n_scaf, p.nbead):
					U = estimateUhyb(deltaGs[i,j], p.r12_cut_hyb, T, fsolve)
					if U >= p.U_mis_min:
						U_all[i,j] = U
					elif U >= p.U_hyb_min and j in complements[i] and T == T_min:
						print(f"Warning: Calculated hybridization energy ({U:.2f}) between complements at lowest tempearture is below the minimum energy level ({p.U_hyb_min:.2f}), setting to minimum energy.")
						U_all[i,j] = p.U_hyb_min

			### only complements
			else:
				for j in complements[i]:

					### calc energy
					deltaG = calcDeltaGcomp(i, j, seqs, strands, is_half_bead, modelDNA, structure_energy, p)
					U = estimateUhyb(deltaG, p.r12_cut_hyb, T, fsolve)

					### assign energy
					if U >= p.U_hyb_min:
						U_all[i,j] = U
					elif T == T_min:
						print(f"Warning: Calculated hybridization energy ({U:.2f}) between complements at lowest tempearture is below the minimum energy level ({p.U_hyb_min:.2f}), setting to minimum energy.")
						U_all[i,j] = p.U_hyb_min

		### uniform energies, only complements
		else:
			for j in complements[i]:
				U_all[i,j] = U_hyb

	### result
	return U_all


### estimate hybridizaiton enthalpy from theory free energy
def estimateUhyb(deltaG, r12_cut, T, fsolve):

	### calculate thermal energy
	kT = 0.0138*(T+273.15)/6.96

	### box diameter for 1 mM
	dbox = 11.8

	### adjust free energy for 1 mM
	deltaG_mM = deltaG + 6.91

	### calculate unbound partition function
	R = dbox * (3/(4*np.pi)) ** (1/3)
	Q2 = (4*np.pi/3) * (R**3 - r12_cut**3)

	### function to solve: calculated/target free energy defference
	def func(U):
		U_tilde = U/kT
		a = 2*np.exp(U_tilde) - (U_tilde**2 + 2*U_tilde + 2)
		Q1 = 4*np.pi * r12_cut**3 * a / (U_tilde**3)
		deltaG_mM_calc = -kT * np.log(Q1/Q2)
		return deltaG_mM_calc - deltaG_mM

	### solve
	U_init = 10
	U_opt = fsolve(func, U_init)[0]

	### result
	return U_opt


### calculate binding free energy from Santa Lucia parameters
def calcDeltaGcomp(i, j, seqs, strands, is_half_bead, model, structure_energy, p):
	seq1 = seqs[i]
	seq2 = seqs[j]

	### get core structure
	if is_half_bead[i] == 0 and is_half_bead[j] == 0:
		stct1 = '(((((((('
		stct2 = '))))))))'
	elif is_half_bead[i] == 0 and is_half_bead[j] == 1:
		stct1 = '....(((('
		stct2 = '))))'
	elif is_half_bead[i] == 0 and is_half_bead[j] == 2:
		stct1 = '((((....'
		stct2 = '))))'
	elif is_half_bead[i] == 1 and is_half_bead[j] == 0:
		stct1 = '(((('
		stct2 = '....))))'
	elif is_half_bead[i] == 2 and is_half_bead[j] == 0:
		stct1 = '(((('
		stct2 = '))))....'
	else:
		stct1 = '(((('
		stct2 = '))))'

	### get clamp sequences
	if not is_half_bead[i] == 2 and i-1 > -1 and strands[i-1] == strands[i]:
		if not is_half_bead[i-1]:
			seq1_5p = seqs[i-1][4:]
		else:
			seq1_5p = seqs[i-1]
	else:
		seq1_5p = ''
	if not is_half_bead[i] == 1 and i+1 < p.nbead and strands[i+1] == strands[i]:
		if not is_half_bead[i+1]:
			seq1_3p = seqs[i+1][:4]
		else:
			seq1_3p = seqs[i+1]
	else:
		seq1_3p = ''
	if not is_half_bead[j] == 2 and j-1 > -1 and strands[j-1] == strands[j]:
		if not is_half_bead[j-1]:
			seq2_5p = seqs[j-1][4:]
		else:
			seq2_5p = seqs[j-1]
	else:
		seq2_5p = ''
	if not is_half_bead[j] == 1 and j+1 < p.nbead and strands[j+1] == strands[j]:
		if not is_half_bead[j+1]:
			seq2_3p = seqs[j+1][:4]
		else:
			seq2_3p = seqs[j+1]
	else:
		seq2_3p = ''

	### initialize clamp structures
	stct1_5p = ''
	stct1_3p = ''
	stct2_5p = ''
	stct2_3p = ''

	### add clamps
	if len(seq1_5p):
		if seq2_3p is not None and areComplements(seq1_5p, seq2_3p):
			stct1_5p = '(((('
		else:
			stct1_5p = '....'
	if len(seq1_3p):
		if seq2_5p is not None and areComplements(seq2_5p, seq1_3p):
			stct1_3p = '(((('
		else:
			stct1_3p = '....'
	if len(seq2_5p):
		if seq1_3p is not None and areComplements(seq2_5p, seq1_3p):
			stct2_5p = '))))'
		else:
			stct2_5p = '....'
	if len(seq2_3p):
		if seq1_5p is not None and areComplements(seq1_5p, seq2_3p):
			stct2_3p = '))))'
		else:
			stct2_3p = '....'

	### clamps only
	if areComplements(seq1_5p, seq2_3p) or areComplements(seq2_5p, seq1_3p):
		seq1_go = seq1_5p + seq1_3p
		seq2_go = seq2_5p + seq2_3p
		stct_go = stct1_5p + stct1_3p + '+' + stct2_5p + stct2_3p 
		deltaG_clampsOnly = structure_energy(strands=[seq1_go,seq2_go], model=model, structure=stct_go)
	else:
		deltaG_clampsOnly = 0

	### all
	seq1_go = seq1_5p + seq1 + seq1_3p
	seq2_go = seq2_5p + seq2 + seq2_3p
	stct_go = stct1_5p + stct1 + stct1_3p + '+' + stct2_5p + stct2 + stct2_3p 
	deltaG_all = structure_energy(strands=[seq1_go,seq2_go], model=model, structure=stct_go)

	### calculare core contribution
	deltaG = deltaG_all - deltaG_clampsOnly

	### verify agains core free energy
	structure = stct1 + '+' + stct2
	deltaG_core = structure_energy(strands=[seq1,seq2], model=model, structure=structure)
	if deltaG_core < deltaG:
		print("Warning: Core free energy lower (stronger) than clamped free energy, using core free energy.")
		deltaG = deltaG_core

	### result
	return deltaG


### calculate binding free energy from Santa Lucia parameters
def calcDeltaGmis(seq1, seq2, model, mfe):
	mfe_structures = mfe(strands=[seq1,seq2], model=model)
	if len(mfe_structures) == 0: return 0
	return mfe_structures[0].energy


### get complimentary sequence
def getComplement(seq0):
	comp = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
	return ''.join(comp[b] for b in reversed(seq0))


### check if sequences are complementary
def areComplements(seq1, seq2):
	if len(seq1) == 0 or len(seq1) == 1:
		return False
	return seq2 == getComplement(seq1)


### see "hyb_energy_trend.py"
def getDeltaGtrend(T):
	slope = 0.1384
	intercept = -14.87
	return slope*T + intercept


################################################################################
### Misbinding

def calcDeltaGmisAll(seqs, strands, model, mfe, p):

	deltaGs = np.zeros((p.n_scaf,p.nbead))

	### loop over staples
	bi_start = p.n_scaf
	for si in range(1,p.nstrand):

		### find bead indices of staple
		bi_end = bi_start
		while bi_end < p.nbead and strands[bi_end] == strands[bi_start]:
			bi_end += 1

		### number of beads in staple
		n_staple = bi_end-bi_start

		### interaction matrix
		E = np.zeros((p.n_scaf*2-1,n_staple*2-1))
		for i in range(p.n_scaf):
			for j in range(n_staple):
				E[i*2,j*2] = calcDeltaGmis(seqs[i],seqs[j],model,mfe)
		for i in range(p.n_scaf-1):
			for j in range(n_staple-1):
				seq1 = seqs[i][4:] + seqs[i][:4]
				seq2 = seqs[j][4:] + seqs[j][:4]
				E[i*2+1,j*2+1] = calcDeltaGmis(seq1,seq2,model,mfe)

		### coarsen
		E = coarsen_energy_matrix(E)
		deltaGs[:,bi_start:bi_end] = E
		bi_start = bi_end+1

	### result
	return deltaGs


def coarsen_energy_matrix(E: np.ndarray) -> np.ndarray:
	"""
	Coarsen an NxM interaction energy matrix to ((N+1)//2, (M+1)//2).

	Keeps beads at even indices (0, 2, ..., N-1) on each chain. Each
	coarsened pair (a, b) — representing original position (2a, 2b) — is
	assigned the lowest available energy from original pairs (i, j) with
	|2a-i| <= 1 and |2b-j| <= 1, subject to each original energy being
	used at most once.

	Uses a greedy algorithm: process all original pairs in ascending energy
	order; assign each to the unassigned candidate coarsened pair whose
	private energy E[2a, 2b] is largest (maximising improvement).

	Parameters
	----------
	E : np.ndarray, shape (N, M)
		Pairwise interaction energy matrix. N and M must be odd.

	Returns
	-------
	np.ndarray, shape ((N+1)//2, (M+1)//2)
		Coarsened interaction energy matrix.
	"""
	E = np.asarray(E, dtype=float)
	N, M = E.shape
	if N % 2 == 0 or M % 2 == 0:
		raise ValueError(f"N and M must be odd, got N={N}, M={M}")

	An = (N + 1) // 2
	Am = (M + 1) // 2

	# Sort all pairs by energy ascending
	flat_order = np.argsort(E, axis=None)
	rows_sorted = flat_order // M
	cols_sorted = flat_order % M

	C = np.empty((An, Am))
	assigned = np.zeros((An, Am), dtype=bool)
	filled = 0
	total = An * Am

	for k in range(len(flat_order)):
		if filled == total:
			break

		i = int(rows_sorted[k])
		j = int(cols_sorted[k])

		# Candidate rows for coarsened index a: 2a must be within 1 of i
		if i % 2 == 0:
			a_cands = (i // 2,)
		else:
			a_lo = (i - 1) // 2
			a_hi = (i + 1) // 2
			a_cands = (a_lo, a_hi) if a_hi < An else (a_lo,)

		# Candidate columns for coarsened index b: 2b must be within 1 of j
		if j % 2 == 0:
			b_cands = (j // 2,)
		else:
			b_lo = (j - 1) // 2
			b_hi = (j + 1) // 2
			b_cands = (b_lo, b_hi) if b_hi < Am else (b_lo,)

		# Among unassigned candidates, pick the one with the highest private
		# energy E[2a, 2b] — this maximises the savings from the assignment.
		best_a = best_b = -1
		best_private = -np.inf
		for a in a_cands:
			for b in b_cands:
				if not assigned[a, b]:
					p = E[2 * a, 2 * b]
					if p > best_private:
						best_private = p
						best_a, best_b = a, b

		if best_a >= 0:
			C[best_a, best_b] = E[i, j]
			assigned[best_a, best_b] = True
			filled += 1

	# Any coarsened pair not yet assigned takes its private energy E[2a, 2b].
	# By the ascending-sort invariant, this is already the minimum available.
	if filled < total:
		ua, ub = np.where(~assigned)
		C[ua, ub] = E[2 * ua, 2 * ub]

	return C


################################################################################
### DNAfold

### translate caDNAno design to DNAfold model
def buildDNAfoldModel(cadFile, p):

	### parse the caDNAno file
	scaffold, staples, fiveP_end_scaf, fiveP_ends_stap, loops, nnt_scaf, nnt_stap = parseCaDNAno(cadFile)

	### check loops
	if p.startBound:
		if any([l[2] for l in loops]):
			print("Error: Cannot start bound with loop.\n")
			sys.exit()

	### initial calculations
	print("Building DNAfold model...")

	### initialze interaction and geometry arrays
	strands = []
	complements = []
	vstrands = []
	is_half_bead = []
	is_crossover = []

	### initialize bead index
	bi_curr = 0
	n_loop_curr = 0

	### kick off nucleotide and bead indexing with 5' scaffold end
	ni = find(fiveP_end_scaf[0], fiveP_end_scaf[1], scaffold)
	scaffold[ni].append(bi_curr)
	vstrand = scaffold[ni][0]
	vstrand_prev = vstrand
	bi_prev = bi_curr
	ni_prev = ni

	### create bead
	strands.append(0)
	complements.append([])
	vstrands.append(vstrand)
	is_half_bead.append(0)
	is_crossover.append(False)

	### error for illegal feature
	dir_3p = getDir3pScaf(scaffold[ni][0])
	if not isFeatureLegal(ni, -dir_3p, p.nnt_bead//2):
		print(f"Error: Scaffold 5' end not located at multiple-of-4 position (vstrand {vstrand}).\n")
		sys.exit()

	### identify half bead
	if not isFeatureLegal(ni, -dir_3p, p.nnt_bead):
		is_half_bead[-1] = 2

	### track along scaffold until 3' end eached
	while scaffold[ni][4] != -1:
		ni = find(scaffold[ni][4], scaffold[ni][5], scaffold)
		vstrand = scaffold[ni][0]

		### check for loop
		nnt_loop = loops[ni][2]
		if nnt_loop > 0:

			### error for illegal loop
			if nnt_loop_curr != 0:
				print("Error: Multiple loops found in single bead.\n")
				sys.exit()

			### coarsen loop
			nnt_loop = loops[ni][2]
			n_whole = nnt_loop//p.p.nnt_bead
			n_half = 0 if nnt_loop%p.p.nnt_bead == 0 else 1
			n_loop = n_whole + n_half
			n_loop_curr += n_loop

			### loop beads
			for bi_loop in range(n_loop):
				bi_add = bi_curr + bi_loop + 1
				loops[ni].append(bi_add)

				### create bead
				strands.append(0)
				complements.append([])
				vstrands.append(vstrand)
				is_half_bead.append(0)
				is_crossover.append(False)

				### identify half bead
				if bi_loop == n_whole:
					is_half_bead[bi_add] = 1

		### check for new bead
		dir_3p = getDir3pScaf(scaffold[ni][0])
		if isFeatureLegal(ni, -dir_3p, p.nnt_bead):
			bi_curr += 1 + n_loop_curr
			n_loop_curr = 0
		elif vstrand != vstrand_prev or abs(ni-ni_prev) != 1:
			if isFeatureLegal(ni, -dir_3p, p.nnt_bead//2):
				bi_curr += 1 + n_loop_curr
				n_loop_curr = 0
			else:
				print(f"Error: Scaffold feature not located at multiple-of-4 position (vstrand {vstrand}).\n")
				sys.exit()

		### update scaffold array with bead index for current nucleotide
		scaffold[ni].append(bi_curr)

		### look for new bead
		if bi_curr > bi_prev:

			### create bead
			strands.append(0)
			complements.append([])
			vstrands.append(vstrand)
			is_half_bead.append(0)
			is_crossover.append(False)

			### identify half beads
			dir_3p_prev = getDir3pScaf(scaffold[ni_prev][0])
			if not isFeatureLegal(ni_prev, dir_3p_prev, p.nnt_bead):
				is_half_bead[-2] = 1
			if not isFeatureLegal(ni, -dir_3p, p.nnt_bead):
				is_half_bead[-1] = 2

		### udpate trackers
		ni_prev = ni
		bi_prev = bi_curr
		vstrand_prev = vstrand

	### error message
	dir_3p = getDir3pScaf(scaffold[ni][0])
	if not isFeatureLegal(ni, dir_3p, p.nnt_bead//2):
		print(f"Error: Scaffold 3' end not located at multiple-of-4 position (vstrand {vstrand}).\n")
		sys.exit()

	### identify half bead
	if not isFeatureLegal(ni, dir_3p, p.nnt_bead):
		is_half_bead[-1] = 1

	### count scaffold beads
	bi_curr += n_loop_curr
	p.n_scaf = bi_curr+1

	### loop over staples
	nstap = len(fiveP_ends_stap)
	for sti in range(nstap):

		### initialize bead index
		bi_curr += 1

		### pick up nucleotide and bead indexing with 5' staple end
		ni = find(fiveP_ends_stap[sti][0],fiveP_ends_stap[sti][1], staples)
		staples[ni].append(bi_curr)
		vstrand = staples[ni][0]
		vstrand_prev = vstrand
		bi_prev = bi_curr
		ni_prev = ni

		### create bead
		strands.append(sti+1)
		complements.append([])
		vstrands.append(vstrand)
		is_half_bead.append(0)
		is_crossover.append(False)

		### error message
		dir_3p = getDir3pStap(staples[ni][0])
		if not isFeatureLegal(ni, -dir_3p, p.nnt_bead//2):
			print(f"Error: Staple 5' end not located at multiple-of-4 position (vstrand {vstrand}).\n")
			sys.exit()

		### identify half bead
		if not isFeatureLegal(ni, -dir_3p, p.nnt_bead):
			is_half_bead[-1] = 2

		### identify paired beads
		if scaffold[ni][2] != -1 or scaffold[ni][4] != -1:
			complements[bi_curr].append(scaffold[ni][6])

		### track along staple until 3' end eached
		while staples[ni][4] != -1:
			ni = find(staples[ni][4], staples[ni][5], staples)
			vstrand = staples[ni][0]
			newBead = False

			### check for loop
			nnt_loop = loops[ni][2]
			if nnt_loop > 0:

				### coarsen loop
				nnt_loop = loops[ni][2]
				n_whole = nnt_loop//p.p.nnt_bead
				n_half = 0 if nnt_loop%p.p.nnt_bead == 0 else 1
				n_loop = n_whole + n_half
				n_loop_curr += n_loop

				### store current bead
				complements_store = complements.pop()
				is_half_bead_store = is_half_bead.pop()
				is_crossover_store = is_crossover.pop()

				### loop beads
				for bi_loop in range(n_loop):
					bi_add = bi_curr + bi_loop

					### create bead
					strands.append(vstrand)
					complements.append([])
					vstrands.append(vstrand)
					is_half_bead.append(0)
					is_crossover.append(False)

					### identify half bead
					if n_half and bi_loop == 0:
						is_half_bead[bi_add] = 1

					### identify complement
					if scaffold[ni][2] != -1 and scaffold[ni][4] != -1:
						complements[bi_add].append(loops[ni][2+n_loop-bi_add])

				### add back current bead
				complements.append(complements_store)
				is_half_bead.append(is_half_bead_store)
				is_crossover.append(is_crossover_store)
				bi_curr = bi_add+1

			### check for new bead
			dir_3p = getDir3pStap(staples[ni][0])
			if isFeatureLegal(ni, -dir_3p, p.nnt_bead):
				bi_curr += 1
				newBead = True
			elif vstrand != vstrand_prev or abs(ni-ni_prev) != 1:
				if isFeatureLegal(ni, -dir_3p, p.nnt_bead//2):
					bi_curr += 1
					newBead = True
				else:
					print(f"Error: Staple feature not located at multiple-of-4 position (vstrand {vstrand}).\n")
					sys.exit()

			### look for new bead
			if newBead:

				### create bead
				strands.append(sti+1)
				complements.append([])
				vstrands.append(vstrand)
				is_half_bead.append(0)
				is_crossover.append(False)

				### identify half beads
				dir_3p_prev = getDir3pStap(staples[ni_prev][0])
				if not isFeatureLegal(ni_prev, dir_3p_prev, p.nnt_bead):
					is_half_bead[-2] = 1
				if not isFeatureLegal(ni, -dir_3p, p.nnt_bead):
					is_half_bead[-1] = 2

				### identify paired beads
				if scaffold[ni][2] != -1 or scaffold[ni][4] != -1:
					complements[bi_curr].append(scaffold[ni][6])

			### identify additional paired beads
			if scaffold[ni][2] != -1 or scaffold[ni][4] != -1:
				if scaffold[ni][6] not in complements[bi_curr]:
					complements[bi_curr].append(scaffold[ni][6])

			### update trackers
			ni_prev = ni
			bi_prev = bi_curr
			vstrand_prev = vstrand

		### error message
		dir_3p = getDir3pStap(staples[ni][0])
		if not isFeatureLegal(ni, dir_3p, p.nnt_bead//2):
			print(f"Error: Staple 3' end not located at multiple-of-4 position (vstrand {vstrand}).\n")
			sys.exit()

		### identify half bead
		if not isFeatureLegal(ni, dir_3p, p.nnt_bead):
			is_half_bead[-1] = 1

	### count beads
	p.n_ori = bi_curr+1
	p.n_stap = p.n_ori - p.n_scaf
	p.nbead = p.n_scaf + p.n_stap*p.ncopy_stap
	print("Using " + str(p.n_scaf) + " scaffold beads and " + str(p.n_stap) + " staple beads.")

	### backbone bonds
	backbone_neighbors = -np.ones((p.nbead,2),dtype=int)
	for bi in range(1,p.n_ori):
		if strands[bi] == strands[bi-1]:
			backbone_neighbors[bi][0] = bi-1
			backbone_neighbors[bi-1][1] = bi

	### circular scaffold backbone bond
	if p.circularScaf:
		backbone_neighbors[0][0] = p.n_scaf-1
		backbone_neighbors[p.n_scaf-1][1] = 0

	### add complements to scaffold beads
	for bi in range(p.n_scaf,p.n_ori):
		for comp in complements[bi]:
			complements[comp].append(bi)

	### identify crossovers
	for bi in range(1, p.n_scaf):
		if vstrands[bi] != vstrands[bi-1]:
			if strands[bi] == strands[bi-1]:
				is_crossover[bi] = True
				is_crossover[bi-1] = True

	### end crossover
	if vstrands[0] != vstrands[p.n_scaf-1]:
		is_crossover[0] = True
		is_crossover[p.n_scaf-1] = True

	### strand count
	p.nstrand = max(strands)+1

	### numpify 1D arrays
	strands = np.array(strands,dtype=int)
	is_half_bead = np.array(is_half_bead,dtype=int)
	is_crossover = np.array(is_crossover,dtype=int)

	### return results
	return strands, backbone_neighbors, complements, is_half_bead, is_crossover, p


### extract necessary info from caDNAno file
def parseCaDNAno(cadFile):
	print("Parsing caDNAno file...")
	
	### load caDNAno file
	ars.checkFileExist(cadFile,"caDNAno")
	with open(cadFile, 'r') as f:
		json_string = f.read()
	j = json.loads(json_string)

	### initialize
	scaffold = []
	staples = []
	loops = []
	fiveP_end_scaf = None
	fiveP_ends_stap = []

	### loop over virtual strands
	for el1 in j["vstrands"]:

		### get virtual strand index
		vi = el1["num"]
		
		### loop over the elements of the virtual strand
		for el2_key, el2 in el1.items():
			
			### read scaffold side of virtual strand
			if el2_key == "scaf":
				
				### loop over nucleotides
				for ni_vstrand, neighbors in enumerate(el2):
					
					### store virtual strand index and nucleotide index for current nucleotide and its neighbors
					nt = [vi, int(ni_vstrand)]
					for s in neighbors:
						nt.append(int(s))
					scaffold.append(nt)
					
					### identify 5' end
					if nt[2] == -1 and nt[4] != -1:
						if fiveP_end_scaf is None:
							fiveP_end_scaf = nt
						else:
							print("Error: Multiple scaffolds detected.\n")
							sys.exit()
			
			### read staple side of helix
			elif el2_key == "stap":
				
				### loop over nucleotides
				for ni_vstrand, neighbors in enumerate(el2):
					
					### store virtual strand index and nucleotide index for current nucleotide and its neighbors
					nt = [vi, int(ni_vstrand)]
					for s in neighbors:
						nt.append(int(s))
					staples.append(nt)
					
					### identify 5' end
					if nt[2] == -1 and nt[4] != -1:
						fiveP_ends_stap.append(nt)

			### read loops
			elif el2_key == "loop":

				### loop over nucleotides
				for ni_vstrand, loop in enumerate(el2):
					loops.append([vi, ni_vstrand, loop])
			
	### tally up the nucleotides
	nnt_scaf = sum(1 for s in scaffold if s[2] != -1 or s[4] != -1)
	nnt_stap = sum(1 for s in staples if s[2] != -1 or s[4] != -1)

	### error message
	if fiveP_end_scaf is None:
		print("Error: Scaffold 5' end not found.\n")
		sys.exit()

	### result
	print(f"Found {nnt_scaf} scaffold nucleotides and {nnt_stap} staple nucleotides.")
	return scaffold, staples, fiveP_end_scaf, fiveP_ends_stap, loops, nnt_scaf, nnt_stap


### search for entry in strand/index list that matches given strand/index
def find(strand, index, list):
	for i,item in enumerate(list):
		if item[0] == strand and item[1] == index:
			if item[2] == -1 and item[3] == -1 and item[4] == -1 and item[5] == -1:
				return -1
			return i
	print("Error: Index not found in strand/index list.\n")
	sys.exit()


################################################################################
### Utilify Functions

### get 3p direction for scaffold nucletide
def getDir3pScaf(vstrand):
	return 1 - 2*(vstrand % 2)


### get 3p direction for staple nucleotide
def getDir3pStap(vstrand):
	return 2*(vstrand % 2) - 1


### check if feature at given location is compatible with DNAfold
def isFeatureLegal(ni, dir_feature, nnt_bead):
	return (2*ni+dir_feature+1)%(2*nnt_bead) == 0


### get origami bead index from real bead index
def rbi2obi(rbi, p):
	if rbi < p.n_scaf:
		return rbi
	elif rbi < p.nbead:
		return (rbi-p.n_scaf)%p.n_stap + p.n_scaf
	else:
		print("Error: Origami bead index not defined for the dummy atom.\n")


### adjust for scaffold cut location
def shiftScaffold(complements, is_half_bead, is_crossover, p):

	### initialize
	complements_shifted = copy.deepcopy(complements)
	is_half_bead_shifted = copy.deepcopy(is_half_bead)
	is_crossover_shifted = copy.deepcopy(is_crossover)

	### only for linear scaffolds with nonzero shift
	if not p.circularScaf and p.scaf_shift != 0:

		### adjust complements
		for bi in range(p.n_scaf):
			complements_shifted[bi] = complements[ np.mod(i+p.scaf_shift, p.n_scaf) ]
		for i in range(p.n_scaf,p.n_ori):
			comps = [ np.mod(comp-p.scaf_shift, p.n_scaf) for comp in complements[bi] ]
			complements_shifted[bi] = comps

		### adjust half beads and crossovers
		for bi in range(p.n_scaf):
			is_half_bead_shifted[bi] = is_half_bead[ np.mod(bi+p.scaf_shift, p.n_scaf) ] 
			is_crossover_shifted[bi] = is_crossover[ np.mod(bi+p.scaf_shift, p.n_scaf) ] 

	### result
	return complements_shifted, is_half_bead_shifted, is_crossover_shifted


### run the script
if __name__ == "__main__":
	main()
	print()

