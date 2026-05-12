import armament as ars
from scipy import stats
import numpy as np
import pickle
import json
import sys

## Description
# this script contains various functions useful for running and analyzing
  # DNAfold simulations.


################################################################################
### File Handlers

### get simulation folders
def getSimFolds(copiesFile=None, simFold=None):

	### use copies file by default
	if copiesFile is not None:
		copyNames = readCopies(copiesFile)[0]
		nsim = len(copyNames)

		### set simulation folders
		simFolds = [ copyNames[i] + "/" for i in range(nsim) ]

		### warning if simulation folder also given
		if simFold is not None:
			print("Flag: Both copies file and simulation folder given, using copies file only.")
	
	### use simulation folder otherwise
	else:
		nsim = 1

		### use given folder
		if simFold is not None:
			simFolds = [ simFold + "/" ]

		### use current folder
		else:
			simFolds = [ "./" ]

	### result
	return simFolds, nsim


### get random seeds
def getRseeds(copiesFile=None, rseed=None, rseed_seq=None, getRseedSeq=True):

	### use copies file by default
	if copiesFile is not None:
		rseeds, rseeds_seq = readCopies(copiesFile)[1:]
		nsim = len(rseeds)

		### use random seeds from copies file if fully defined
		if not rseeds.count(None):

			### warning if random seed given
			if rseed is not None:
				print("Flag: Copies file fully defines random seeds, not using given random seed.")

		### set random seeds otherwise
		else:
			print("Flag: At least one random seed missing in copies file, using range starting from given random seed instead.")
			
			### warning if random seed not given
			if rseed is None:
				print("Flag: Random seed not given, setting to 1.")
				rseed = 1

			### set random seeds
			rseeds = list(range(rseed, rseed + nsim))

		### sequence random seed
		if getRseedSeq:

			### use sequence random seeds from copies file if fully defined
			if not rseeds_seq.count(None):

				### warning if sequence random seed given
				if rseed_seq is not None:
					print("Flag: Copies file fully defines sequence random seeds, not using given sequence random seed.")
		
			### set sequence random seeds otherwise
			else:
				print("Flag: At least one sequence random seed missing in copies file, using given sequence random seed instead.")
				
				### warning if sequence random seed not given
				if rseed_seq is None:
					print("Flag: Sequence random seed not given, setting to 1.")
					rseed_seq = 1

				### set sequence random seeds
				rseeds_seq = [rseed_seq]*nsim

	### use given seeds if no copies file
	else:

		### set random seed if not given
		if rseed is None:
			print("Flag: Random seed not given, setting to 1.")
			rseed = 1

		### listify
		rseeds = [ rseed ]

		### set sequence random seed if not given
		if getRseedSeq:
			if rseed_seq is None:
				print("Flag: Sequence random seed not given, setting to 1.")
				rseed_seq = 1

			### listify
			rseeds_seq = [ rseed_seq ]

	### result
	output = [ rseeds ]
	if getRseedSeq: output.append(rseeds_seq)
	if len(output) == 1: output = output[0]
	return output


### read file containing simulation folder names and (optionally) random seeds
def readCopies(copiesFile):
	if "/" in copiesFile:
		print("Error: Copies file must be in current directory.\n")
		sys.exit()
	ars.checkFileExist(copiesFile, "copies")
	with open(copiesFile, 'r') as f:
		content = f.readlines()
	content = ars.cleanFileContent(content)
	nsim = len(content)
	copyNames = [None]*nsim
	rseeds = [None]*nsim
	rseeds_seq = [None]*nsim
	for i in range(nsim):
		line = content[i].split()
		copyNames[i] = line[0]
		if len(line) > 1:
			rseeds[i] = int(line[1])
		if len(line) > 2:
			rseeds_seq[i] = int(line[2])
	return copyNames, rseeds, rseeds_seq


### check position source files
def getPositionSource(cadFile, oxFiles, geoFile):

	### determine potential sources
	cadnano	= (cadFile is not None and oxFiles is None)
	oxdna	= (cadFile is not None and not oxFiles is None)
	lammps	= (geoFile is not None)

	### check number or sources
	if cadnano + oxdna + lammps == 0:
		print("Error: Cannot determine position source - not enough files.\n")
		sys.exit()
	elif cadnano + oxdna + lammps > 1:
		print("Error: Cannot determine position source - too many files.\n")
		sys.exit()

	### result
	if cadnano:
		return 'cadnano'
	elif oxdna:
		return 'oxdna'
	elif lammps:
		return 'lammps'


### read oxdna configuration
def readConf(confFile, nba_total):
	ars.checkFileExist(confFile, "configuration")
	with open(confFile) as f:
		content = f.readlines()
	dbox3 = [ float(i) for i in content[1].split()[2:] ]
	coms = np.zeros((nba_total,3))
	a1s = np.zeros((nba_total,3))
	for j in range(nba_total):
		line = content[j+3].split()
		for k in range(3):
			coms[j,k] = float(line[k])
			a1s[j,k] = float(line[k+3])
	coms -= np.mean(coms,axis=0)
	return coms, a1s, dbox3


### read oxdna topology
def readTop(topFile):
	ars.checkFileExist(topFile, "topology")
	with open(topFile) as f:
		content = f.readlines()
	nba_total = int(content[0].split()[0])
	strands = [int(line.split()[0]) for line in content[1:]]
	return strands, nba_total


### read hybridization status file
def readHybStatus(hybFile, sizes, nstep_skip=0, coarse_time=1, nstep_max='all', **kwargs):

	### added keyword args
	n_read				= 'all'		if 'n_read' not in kwargs else kwargs['n_read']
	includeMis			= False		if 'includeMis' not in kwargs else kwargs['includeMis']
	getStepsPerFrame	= False		if 'getStepsPerFrame' not in kwargs else kwargs['getStepsPerFrame']
	
	### load hyb status file
	print("Loading hybridization status...")
	ars.checkFileExist(hybFile, "hybridization status")
	with open(hybFile, 'r') as f:
		content = f.readlines()
	print("Parsing hybridization status...")

	### extract metadata
	nbead = 0
	while ars.isnumber(content[nbead+1].split()[0]):
		nbead += 1
	if len(content) > nbead+1:
		steps_per_frame = int(content[nbead+1].split()[1]) - int(content[0].split()[1])
	else:
		steps_per_frame = 0
	nstep_recorded = int(len(content)/(nbead+1))
	nstep_trimmed = int((nstep_recorded-nstep_skip-1)/coarse_time)+1
	if nstep_trimmed <= 0:
		print("Error: Cannot read hybridization status - too much initial time cut off.\n")
		sys.exit()

	### interpret input
	if isinstance(nstep_max, str) and nstep_max == 'all':
		nstep_use = nstep_trimmed
	elif ars.isinteger(nstep_max):
		nstep_use = min([nstep_max,nstep_trimmed])
	else:
		print("Error: Cannot read hybridization status - max number of steps must be 'all' or integer.\n")
		sys.exit()
	if isinstance(n_read, str) and n_read == 'all':
		n_read = nbead
	elif n_read > nbead:
		print(f"Error: Cannot read hybridization status - requested more beads than exist in the simulation ({nbead}).\n")
		sys.exit()
	elif not ars.isinteger(n_read):
		print("Error: Cannot read hybridization status - number of beads to read must be 'all' or integer.\n")
		sys.exit()

	### report step counts
	print("{:1.2e} steps in simulation".format(nstep_recorded*steps_per_frame))
	print("{:1.2e} steps in trajectory".format(nstep_recorded))
	print("{:1.2e} steps for analysis".format(nstep_use))

	### read data
	hyb_status = np.zeros((nstep_use,n_read))
	for i in range(nstep_use):
		for j in range(n_read):
			line = content[(nbead+1)*(nstep_skip+i*coarse_time)+1+j].split()
			if int(line[1]) == sizes[j]:
				hyb_status[i,j] = 1
			elif includeMis and int(line[1])+int(line[2]) == sizes[j]:
				hyb_status[i,j] = 1
		if i%1000 == 0 and i != 0:
			print(f"Processed {i} steps...")

	### result
	output = [ hyb_status ]
	if getStepsPerFrame: output.append(steps_per_frame*coarse_time)
	if len(output) == 1: output = output[0]
	return output


### extract steps per frame from hyb status file
def getStepsPerFrameHyb(hybFile, coarse_time=1):
	ars.checkFileExist(hybFile, "hybridization status")
	steps_per_frame = 0
	with open(hybFile, 'r') as f:
		next(f) # skip first timestep
		for line in f:
			if not ars.isnumber(line.split()[0]):
				steps_per_frame = int(line.split()[1])
				break
	return steps_per_frame*coarse_time


### get steps per frame from batch of simulations (throwing error if inconsistent)
def checkStepsPerFrameSame(simFolds, datFileName, coarse_time=1, requireSame=True, isHyb=False):
	nsim = len(simFolds)

	### get reference steps per frame
	datFile = simFolds[0] + datFileName
	if not isHyb: 
		steps_per_frame = ars.getStepsPerFrame(datFile, coarse_time)
	else:
		steps_per_frame = getStepsPerFrameHyb(datFile, coarse_time)

	### check consistency
	for i in range(1, nsim):
		datFile = simFolds[i] + datFileName
		if not isHyb:
			match = (ars.getStepsPerFrame(datFile, coarse_time) == steps_per_frame)
		else:
			match = (getStepsPerFrameHyb(datFile, coarse_time) == steps_per_frame)
		if not match:
			if not requireSame:
				steps_per_frame = 0
			else:
				print("Error: Inconsistent steps per frame.\n")
				sys.exit()

	### result
	return steps_per_frame


### prepare basic DNAfold ovito scene
def setOvitoBasics(pipeline, visCell=False, zoomToCell=False):

	### import ovito
	from ovito import scene
	from ovito.vis import Viewport

	### set cell visibility for zooming
	cell_vis = pipeline.source.data.cell.vis
	cell_vis.enabled = zoomToCell

	### set default particle radius and bond width
	particle_vis = pipeline.source.data.particles.vis
	particle_vis.radius = 1.2
	bonds_vis = pipeline.source.data.particles.bonds.vis
	bonds_vis.width = 2.4

	### first viewport camera
	viewport = scene.viewports[0]
	viewport.type = Viewport.Type.ORTHO
	viewport.camera_dir = (0,0,1)
	viewport.camera_up = (0,-1,0)
	viewport.zoom_all()

	### second viewport camera
	viewport = scene.viewports[1]
	viewport.type = Viewport.Type.ORTHO
	viewport.camera_dir = (-1,0,0)
	viewport.camera_up = (0,-1,0)
	viewport.zoom_all()

	### third viewport camera
	viewport = scene.viewports[2]
	viewport.type = Viewport.Type.PERSPECTIVE
	viewport.camera_dir = (-1,0,0)
	viewport.camera_up = (0,-1,0)
	viewport.zoom_all()

	### fourth viewport camera
	viewport = scene.viewports[3]
	viewport.type = Viewport.Type.PERSPECTIVE
	viewport.camera_dir = (-1,1,1)
	viewport.camera_up = (0,-1,0)
	viewport.zoom_all()

	### set final cell visibility
	cell_vis.enabled = visCell

	### results
	return pipeline


################################################################################
### Calculation Managers

### calculate first hybridization time of each scaffold bead
def calcFirstHybTimes(hyb_status, n_scaf):
	nstep = hyb_status.shape[0]
	first_hyb_times = np.ones(n_scaf)*nstep
	for i in range(nstep):
		for j in range(n_scaf):
			if hyb_status[i,j] == 1 and first_hyb_times[j] == nstep:
				first_hyb_times[j] = i
	return first_hyb_times/nstep


### calcualte crystallinity of a chain
def calcCrystallinity(points, dbox):
	nstep = points.shape[0]
	S = np.zeros(nstep)
	for i in range(nstep):
		dir_vecs = ars.applyPBC( points[i,1:] - points[i,:-1], dbox )
		norms = np.linalg.norm(dir_vecs, axis=1, keepdims=True)
		dir_vecs /= norms
		outer = np.einsum('ki,kj->kij', dir_vecs, dir_vecs)
		Q = 1.5 * outer.mean(axis=0) - 0.5 * np.eye(3)
		eigenvalues = np.linalg.eigvalsh(Q)
		S[i] = eigenvalues.max()
	return S


### aligning structures for RMSD
def kabschAlgorithm(r_real, r_ideal, indices='all', getR=False):

	### notes
	# this version of the Kabsch algorithm matches the wikipedia version, which
	  # retains the row-vector convention throughout the calculations; other version
	  # perform the linera algebra with column-vector notation, and others mix them
	  # and produce incorrect results; but rest assured this one is correct.

	### interpret input
	if isinstance(indices, str) and indices == 'all':
		indices = np.arange(len(r_real))
	elif ars.isinteger(indices):
		indices = np.arange(indices)
	elif not ars.isarray(indices) or not ars.isinteger(indices[0]):
		print("Error: indices must be 'auto', integer, or int array.\n")
		sys.exit()

	### enter both sets of points
	com_real = np.mean(r_real[indices], axis=0)
	r_real_centered = r_real - com_real
	com_ideal = np.mean(r_ideal[indices], axis=0)
	r_ideal_centered = r_ideal - com_ideal

	### covariance and SVD
	H = r_real_centered.T @ r_ideal_centered
	U, S, Vt = np.linalg.svd(H)

	### enforce right-handedness
	if np.linalg.det(U@Vt) < 0:
		U[:,-1] *= -1

	### calculate rotation
	R = U @ Vt

	### rotate positions, add ideal center
	r_real_rot = r_real_centered @ R
	r_real_aligned = r_real_rot + com_ideal

	### results
	output = [ r_real_aligned ]
	if getR: output.append(R)
	if len(output) == 1: output = output[0]
	return output


### calculate mean structure of trajectory
def calcMeanStructure(points, indices='all', max_iter=100, tol=1e-6):

	### interpret input
	if isinstance(indices, str) and indices == 'all':
		indices = np.arange(len(points[0]))
	elif ars.isinteger(indices):
		indices = np.arange(indices)
	elif not ars.isarray(indices) or not ars.isinteger(indices[0]):
		print("Error: indices must be 'auto', integer, or int array.\n")
		sys.exit()

	### initialize reference positions
	r_ref = points[0].copy()

	### iteratively find 
	for _ in range(max_iter):
		points_aligned = np.zeros_like(points)
		
		### loop over frames
		for i, r_frame in enumerate(points):
			R = kabschAlgorithm(r_frame, r_ref, indices=indices, getR=True)[1]
			com_frame = np.mean(r_frame[indices], axis=0)
			com_ref = np.mean(r_ref[indices], axis=0)
			points_aligned[i] = (r_frame - com_frame) @ R + com_ref
		
		### check for convergence
		r_mean = np.mean(points_aligned, axis=0)
		rmsd = np.sqrt(np.mean(np.sum((r_mean[indices] - r_ref[indices]) ** 2, axis=1)))
		if rmsd < tol:
			break
		r_ref = r_mean
	
	### result
	return r_mean


### calculate RMSD between a trajectory of points and an ideal configuration
def calcRMSD(points, r_ideal):
	nstep = points.shape[0]
	RMSD = np.zeros(nstep)
	for i in range(nstep):
		points_aligned = kabschAlgorithm(points[i], r_ideal)
		RMSD[i] = np.sqrt(np.mean(np.sum((points_aligned - r_ideal) ** 2, axis=1)))
	return RMSD


### initialize positions according to caDNAno positions
def initPositionsCaDNAno(cadFile, scaf_shift=0, r12_half=0, r12_eq=2.72, r12_helix=2.4):
	print("Initializing positions from caDNAno...")

	### parse caDNAno file
	strands, _, vstrands, row_index, col_index, dep_index, is_half_bead = buildDNAfoldModel(cadFile)
	strands = np.array(strands)+1
	n_scaf = sum(strands==1)
	n_ori = len(strands)

	### set positions
	row_index = [i - min(row_index) for i in row_index]
	col_index = [i - min(col_index) for i in col_index]
	dep_index = [i - min(dep_index) for i in dep_index]
	row_middle = max(row_index)/2
	col_middle = max(col_index)/2
	dep_middle = max(dep_index)/2
	r = np.zeros((n_ori,3))
	for bi in range(n_ori):
		r[bi,0] = (col_index[bi]-col_middle)*r12_helix
		r[bi,1] = (row_index[bi]-row_middle)*r12_helix
		r[bi,2] = (dep_index[bi]-dep_middle)*r12_eq

		### shift half beads away from bead center
		if r12_half:
			if bi < n_scaf:
				dir_3p = getDir3pScaf(vstrands[bi])
			else:
				dir_3p = getDir3pStap(vstrands[bi])
			if is_half_bead[bi] == 1:
				r[bi,2] -= dir_3p*r12_half*r12_eq/2
			if is_half_bead[bi] == 2:
				r[bi,2] += dir_3p*r12_half*r12_eq/2

	### center about scaffold
	n_scaf = sum(strands==1)
	r -= np.mean(r[:n_scaf], axis=0)

	### shift scaffold
	r[:n_scaf] = np.roll(r[:n_scaf], -scaf_shift, axis=0)

	### results
	return r, strands


### initialize positions according to oxdna configuration file
def initPositionsOxDNA(cadFile, topFile, confFile, scaf_shift=0):
	print("Initializing positions from oxDNA...")

	### parameters
	nnt_bead = 8
	nnt_bead_half = 4

	### parse caDNAno file
	strands, complements, _, _, _, _, is_half_bead = buildDNAfoldModel(cadFile)
	strands = np.array(strands)+1
	n_scaf = sum(strands==1)
	n_ori = len(strands)

	### compute per-bead nucleotide counts
	nnt_per_bead = np.where(is_half_bead > 0, nnt_bead_half, nnt_bead)

	### compute cumulative nucleotide offsets for scaffold
	nnt_offset_scaf = np.zeros(n_scaf+1, dtype=int)
	for bi in range(n_scaf):
		nnt_offset_scaf[bi+1] = nnt_offset_scaf[bi] + nnt_per_bead[bi]

	### analyze topology
	base_strands, nba_total = readTop(topFile)
	base_strand_scaf = stats.mode(base_strands).mode
	nba_scaf = stats.mode(base_strands).count
	for bai in range(nba_total):
		if base_strands[bai] == base_strand_scaf:
			nba_offset = bai
			break

	### read configuration
	coms, a1s, dbox3 = readConf(confFile, nba_total)

	### verify scaffold nucleotide count
	nnt_scaf_expected = sum(nnt_per_bead[:n_scaf])
	if nnt_scaf_expected != nba_scaf:
		print(f"Warning: Scaffold nucleotide count mismatch: DNAfold expects {nnt_scaf_expected}, oxDNA has {nba_scaf}.")

	### get oxDNA scaffold positions
	r = np.zeros((n_ori,3))
	for bi in range(n_scaf):
		nnt_bi = nnt_per_bead[bi]
		bais = [nba_offset+nba_scaf-nnt_offset_scaf[bi]-j-1 for j in range(nnt_bi)]
		r[bi] = np.mean( ars.applyPBC( coms[bais]+0.6*a1s[bais], dbox3 ), axis=0) *0.8518

	### get oxDNA staple positions
	n_stap_ori = n_ori - n_scaf

	### identify unique staple strands and their nucleotide indices from topology
	staple_strand_ids = []
	staple_strand_bais = {}
	for bai in range(nba_total):
		sid = base_strands[bai]
		if sid == base_strand_scaf:
			continue
		if sid not in staple_strand_bais:
			staple_strand_ids.append(sid)
			staple_strand_bais[sid] = []
		staple_strand_bais[sid].append(bai)

	### compute sliding-window COMs for each oxDNA staple strand
	strand_coms = {}
	strand_com_offsets = {}
	for sid in staple_strand_ids:
		bais_strand = staple_strand_bais[sid]
		nnt_strand = len(bais_strand)
		com_list = []
		offset_list = []
		for start in range(0, nnt_strand - nnt_bead + 1, nnt_bead_half):
			bais = bais_strand[start:start+nnt_bead]
			pos = np.mean( ars.applyPBC( coms[bais]+0.6*a1s[bais], dbox3 ), axis=0) *0.8518
			com_list.append(pos)
			offset_list.append(start)
		strand_coms[sid] = np.array(com_list)
		strand_com_offsets[sid] = offset_list

	### precompute DNAfold strand info: bead indices and total nucleotide count
	dnafold_strand_ids = sorted(set(strands[n_scaf:]))
	dnafold_strand_stbis = {}
	dnafold_strand_nnt = {}
	for ds_id in dnafold_strand_ids:
		stbis = [bi for bi in range(n_scaf, n_ori) if strands[bi] == ds_id]
		dnafold_strand_stbis[ds_id] = stbis
		dnafold_strand_nnt[ds_id] = sum(nnt_per_bead[bi] for bi in stbis)

	### precompute oxDNA strand nucleotide counts
	ox_strand_nnt = {sid: len(bais) for sid, bais in staple_strand_bais.items()}

	### collect all scaffold-bead-to-staple-COM matches for strand mapping
	strand_votes = {}
	for scbi in range(n_scaf):
		if is_half_bead[scbi] != 0:
			continue
		if len(complements[scbi]) == 0:
			continue

		### get the DNAfold strands from complements
		for stbi in complements[scbi]:
			ds_id = strands[stbi]

			### find closest staple COM across all oxDNA strands
			best_dist = np.inf
			best_sid = None
			for sid in staple_strand_ids:
				if len(strand_coms[sid]) == 0:
					continue
				dists = np.linalg.norm(strand_coms[sid] - r[scbi], axis=1)
				idx = np.argmin(dists)
				if dists[idx] < best_dist:
					best_dist = dists[idx]
					best_sid = sid

			if best_sid is not None:
				if ds_id not in strand_votes:
					strand_votes[ds_id] = {}
				if best_sid not in strand_votes[ds_id]:
					strand_votes[ds_id][best_sid] = 0
				strand_votes[ds_id][best_sid] += 1

	### resolve strand mapping using majority vote, validated by nucleotide count match
	dnafold_strand_to_ox_sid = {}
	used_ox_sids = set()
	for ds_id in dnafold_strand_ids:
		if ds_id not in strand_votes:
			continue
		expected_nnt = dnafold_strand_nnt[ds_id]

		### sort candidates by vote count (descending)
		candidates = sorted(strand_votes[ds_id].items(), key=lambda x: -x[1])
		for sid, count in candidates:
			if sid in used_ox_sids:
				continue
			if ox_strand_nnt[sid] == expected_nnt:
				dnafold_strand_to_ox_sid[ds_id] = sid
				used_ox_sids.add(sid)
				break

		if ds_id not in dnafold_strand_to_ox_sid:
			print(f"Warning: Could not map DNAfold strand {ds_id} (expected {expected_nnt} nt) to any oxDNA strand.")

	### for each mapped DNAfold strand, assign bead offsets counting backward from end
	stap_assignment = {}
	for ds_id, sid in dnafold_strand_to_ox_sid.items():
		bais_strand = staple_strand_bais[sid]
		nnt_strand = len(bais_strand)
		strand_stbis = dnafold_strand_stbis[ds_id]

		### compute cumulative nt offset for each bead from the 5' end
		nnt_offset_stap = np.zeros(len(strand_stbis)+1, dtype=int)
		for i, bi in enumerate(strand_stbis):
			nnt_offset_stap[i+1] = nnt_offset_stap[i] + nnt_per_bead[bi]

		### assign offsets: count backward from end of oxDNA strand
		for i, bi in enumerate(strand_stbis):
			nnt_bi = nnt_per_bead[bi]
			bais = [nnt_strand - nnt_offset_stap[i] - j - 1 for j in range(nnt_bi)]
			bais_global = [bais_strand[j] for j in bais]
			stap_assignment[bi] = bais_global

	### compute staple bead positions from assignments
	for stbi in range(n_scaf, n_ori):
		if stbi in stap_assignment:
			bais_global = stap_assignment[stbi]
			r[stbi] = np.mean( ars.applyPBC( coms[bais_global]+0.6*a1s[bais_global], dbox3 ), axis=0) *0.8518
		else:
			print(f"Warning: Staple bead {stbi} was not assigned an oxDNA position.")

	### shift scaffold
	r[:n_scaf] = np.roll(r[:n_scaf], -scaf_shift, axis=0)

	### center about scaffold
	r -= np.mean(r[:n_scaf], axis=0)

	### align with principal components of scaffold
	r = ars.alignPCs(r, n_scaf, [1,2,0])

	### flip such that 5p scaffold end is top (min y) left (min x) corner
	if r[0,0] > 0:
		r *= [-1,-1,1]
	if r[0,1] > 0:
		r *= [1,-1,-1]

	### results
	return r, strands


### apply rotations about the coordinate axes
def rotateAxes(points, thetas, extrinsic=False):

	### notes
	# this function maintains the row-vector convention throughout all the
	  # calculations; in practice, this means the 2D transformation matrix is
	  # the transpose of the standard (column-vector) version, and the order
	  # of extrinsic vs intrinsic matrix multiplications is swapped.
	# by default, this code uses intrinsic rotations, simply because they are
	  # easier to visualize.
	# this code uses the x-y'-z'' order of rotations, which does not match any
	  # standard convention, simply because x-axis rotations are the most likely
	  # to be desired and z-axis rotations are the least likely.

	### initialize
	R_total = np.eye(3)
	axes = np.arange(3)

	### loop over axes
	for axis, theta in enumerate(thetas):
		i,j = np.roll(axes,-axis)[1:]
		theta_rad = np.deg2rad(theta)
		R = np.eye(3)

		### rotation matrix
		R[i,i] = np.cos(theta_rad)
		R[i,j] = np.sin(theta_rad)
		R[j,i] = -np.sin(theta_rad)
		R[j,j] = np.cos(theta_rad)

		### add rotation
		if not extrinsic:
			R_total = R @ R_total
		else:
			R_total = R_total @ R

	### result
	return points @ R_total


### simulation time step in seconds
def getTimeStep(steps_per_frame, dt=0.01, scale=5200):
	return steps_per_frame*dt*scale*1E-9


### simulation time array in seconds
def getTime(nstep, steps_per_frame, dt=0.01, scale=5200):
	return np.arange(nstep)*steps_per_frame*dt*scale*1E-9


################################################################################
### DNAfold

### translate caDNAno design to DNAfold model
def buildDNAfoldModel(cadFile):

	### parameters
	nnt_bead = 8
	nnt_bead_half = 4

	### parse the caDNAno file
	scaffold, staples, fiveP_end_scaf, fiveP_ends_stap, nnt_scaf, nnt_stap, vstrand_rows, vstrand_cols = parseCaDNAno(cadFile)

	### initial calculations
	print("Building DNAfold model...")

	### initialize interaction and geometry arrays
	strands = []
	complements = []
	vstrands = []
	row_index = []
	col_index = []
	dep_index = []
	is_half_bead = []

	### initialize bead index
	bi_curr = 0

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
	row_index.append(vstrand_rows[vstrand])
	col_index.append(vstrand_cols[vstrand])
	dep_index.append(scaffold[ni][1] // nnt_bead)
	is_half_bead.append(0)

	### error message
	dir_3p = getDir3pScaf(scaffold[ni][0])
	if not isFeatureLegal(ni, -dir_3p, nnt_bead_half):
		print(f"Error: Scaffold 5' end not located at multiple-of-4 position (vstrand {vstrand}).\n")
		sys.exit()

	### identify half bead
	if not isFeatureLegal(ni, -dir_3p, nnt_bead):
		is_half_bead[-1] = 2

	### track along scaffold until 3' end reached
	while scaffold[ni][4] != -1:
		ni = find(scaffold[ni][4], scaffold[ni][5], scaffold)
		vstrand = scaffold[ni][0]

		### check for new bead
		dir_3p = getDir3pScaf(scaffold[ni][0])
		if isFeatureLegal(ni, -dir_3p, nnt_bead):
			bi_curr += 1
		elif vstrand != vstrand_prev or abs(ni-ni_prev) != 1:
			if isFeatureLegal(ni, -dir_3p, nnt_bead_half):
				bi_curr += 1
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
			row_index.append(vstrand_rows[vstrand])
			col_index.append(vstrand_cols[vstrand])
			dep_index.append(scaffold[ni][1] // nnt_bead)
			is_half_bead.append(0)

			### identify half beads
			dir_3p_prev = getDir3pScaf(scaffold[ni_prev][0])
			if not isFeatureLegal(ni_prev, dir_3p_prev, nnt_bead):
				is_half_bead[-2] = 1
			if not isFeatureLegal(ni, -dir_3p, nnt_bead):
				is_half_bead[-1] = 2

		### update trackers
		ni_prev = ni
		bi_prev = bi_curr
		vstrand_prev = vstrand

	### error message
	dir_3p = getDir3pScaf(scaffold[ni][0])
	if not isFeatureLegal(ni, dir_3p, nnt_bead_half):
		print(f"Error: Scaffold 3' end not located at multiple-of-4 position (vstrand {vstrand}).\n")
		sys.exit()

	### identify half bead
	if not isFeatureLegal(ni, dir_3p, nnt_bead):
		is_half_bead[-1] = 1

	### count scaffold beads
	n_scaf = bi_curr + 1

	### loop over staples
	nstap = len(fiveP_ends_stap)
	for sti in range(nstap):

		### initialize bead index
		bi_curr += 1

		### pick up nucleotide and bead indexing with 5' staple end
		ni = find(fiveP_ends_stap[sti][0], fiveP_ends_stap[sti][1], staples)
		staples[ni].append(bi_curr)
		strands.append(sti+1)
		vstrand = staples[ni][0]
		vstrand_prev = vstrand
		bi_prev = bi_curr
		ni_prev = ni

		### create bead
		complements.append([])
		vstrands.append(vstrand)
		row_index.append(vstrand_rows[vstrand])
		col_index.append(vstrand_cols[vstrand])
		dep_index.append(staples[ni][1] // nnt_bead)
		is_half_bead.append(0)

		### error message
		dir_3p = getDir3pStap(staples[ni][0])
		if not isFeatureLegal(ni, -dir_3p, nnt_bead_half):
			print(f"Error: Staple 5' end not located at multiple-of-4 position (vstrand {vstrand}).\n")
			sys.exit()

		### identify half bead
		if not isFeatureLegal(ni, -dir_3p, nnt_bead):
			is_half_bead[-1] = 2

		### identify paired beads
		if scaffold[ni][2] != -1 or scaffold[ni][4] != -1:
			complements[bi_curr].append(scaffold[ni][6])

		### track along staple until 3' end reached
		while staples[ni][4] != -1:
			ni = find(staples[ni][4], staples[ni][5], staples)
			vstrand = staples[ni][0]

			### check for new bead
			dir_3p = getDir3pStap(staples[ni][0])
			if isFeatureLegal(ni, -dir_3p, nnt_bead):
				bi_curr += 1
			elif vstrand != vstrand_prev or abs(ni-ni_prev) != 1:
				if isFeatureLegal(ni, -dir_3p, nnt_bead_half):
					bi_curr += 1
				else:
					print(f"Error: Staple feature not located at multiple-of-4 position (vstrand {vstrand}).\n")
					sys.exit()

			### update staple array with bead index
			staples[ni].append(bi_curr)

			### look for new bead
			if bi_curr > bi_prev:
				strands.append(sti+1)

				### create bead
				complements.append([])
				vstrands.append(vstrand)
				row_index.append(vstrand_rows[vstrand])
				col_index.append(vstrand_cols[vstrand])
				dep_index.append(staples[ni][1] // nnt_bead)
				is_half_bead.append(0)

				### identify half beads
				if not isFeatureLegal(ni, -dir_3p, nnt_bead):
					is_half_bead[-1] = 2
				dir_3p_prev = getDir3pStap(staples[ni_prev][0])
				if not isFeatureLegal(ni_prev, dir_3p_prev, nnt_bead):
					is_half_bead[-2] = 1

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
		if not isFeatureLegal(ni, dir_3p, nnt_bead_half):
			print(f"Error: Staple 3' end not located at multiple-of-4 position (vstrand {vstrand}).\n")
			sys.exit()

		### identify half bead
		if not isFeatureLegal(ni, dir_3p, nnt_bead):
			is_half_bead[-1] = 1

	### count beads
	n_ori = bi_curr + 1
	n_stap = n_ori - n_scaf
	print("Using " + str(n_scaf) + " scaffold beads and " + str(n_stap) + " staple beads.")

	### add complements to scaffold beads (reciprocal assignment)
	for bi in range(n_scaf, n_ori):
		for comp in complements[bi]:
			complements[comp].append(bi)

	### convert to numpy
	is_half_bead = np.array(is_half_bead, dtype=int)

	### results
	return strands, complements, vstrands, row_index, col_index, dep_index, is_half_bead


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
	vstrand_rows = {}
	vstrand_cols = {}
	
	### loop over virtual strands
	for el1 in j["vstrands"]:

		### get virtual strand index
		vi = el1["num"]
		
		### loop over the elements of the virtual strand
		for el2_key, el2 in el1.items():

			### read virtual strand row index
			if el2_key == "row":
				vstrand_rows[vi] = el2

			### read virtual strand col index
			elif el2_key == "col":
				vstrand_cols[vi] = el2
			
			### read scaffold side of virtual strand
			elif el2_key == "scaf":
				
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

			### read staple side of virtual strand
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

	### check loops
	if any([l[2] for l in loops]):
		print("Error: backend analysis does not support loops yet.\n")
		sys.exit()

	### results
	print(f"Found {nnt_scaf} scaffold nucleotides and {nnt_stap} staple nucleotides.")
	return scaffold, staples, fiveP_end_scaf, fiveP_ends_stap, nnt_scaf, nnt_stap, vstrand_rows, vstrand_cols


### search for entry in strand/index list that matches given strand/index, return index
def find(strand, index, list):
	for i,item in enumerate(list):
		if item[0] == strand and item[1] == index:
			if item[2] == -1 and item[3] == -1 and item[4] == -1 and item[5] == -1:
				return -1
			return i
	print("Error: Index not found in strand/index list.\n")
	sys.exit()


### get 3p direction for scaffold nucletide
def getDir3pScaf(vstrand):
	return 1 - 2*(vstrand % 2)


### get 3p direction for staple nucleotide
def getDir3pStap(vstrand):
	return 2*(vstrand % 2) - 1


### check if feature at given location is compatible with DNAfold
def isFeatureLegal(ni, dir_feature, nnt_bead):
	return (2*ni+dir_feature+1)%(2*nnt_bead) == 0

