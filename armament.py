import armament as ars
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.special import gammaln
import shutil
import pickle
import os
import sys

### read lammps-style trajectory
def readAtomDump(datFile, nstep_skip=0, coarse_time=1, bdis='all', coarse_points=1, nstep_max='all', **kwargs):
	
	### additional keyword args
	ignorePBC		= False		if 'ignorePBC' not in kwargs else kwargs['ignorePBC']
	getDbox3s		= False		if 'getDbox3s' not in kwargs else kwargs['getDbox3s']
	getUsedEvery	= False		if 'getUsedEvery' not in kwargs else kwargs['getUsedEvery']
	report_every	= 1000		if 'report_every' not in kwargs else kwargs['report_every']
	
	### notes
	# assumes the bdis array stores the atom indices starting from 1.
	# assumes the dump frequency never changes, which it never should.
	# assumes there are five columns (id, col2, xs, ys, zs).
	# unless instructed otherwise, returns only first dimension of box diameter in first timestep.
	# all three dimensions of the box are extracted each timestep and used to get the points.
	# the returned points are centered about the origin, even if of the extracted values are not.

	### load trajectory file
	print("Loading LAMMPS-style trajectory...")
	ars.checkFileExist(datFile, "trajectory")
	with open(datFile, 'r') as f:
		content = f.readlines()
	print("Parsing trajectory...")

	### extract metadata
	nbd_total = int(content[3].split()[0])
	dump_every = 0
	if len(content) > nbd_total+10:
		dump_every = int(content[nbd_total+10].split()[0]) - int(content[1].split()[0])
	nstep_recorded = int(len(content)/(nbd_total+9))
	nstep_trimmed = int((nstep_recorded-nstep_skip-1)/coarse_time)+1
	if nstep_trimmed <= 0:
		print("Error: Cannot read atom dump - too much initial time cut off.\n")
		sys.exit()

	### interpret input
	if isinstance(nstep_max, str) and nstep_max == 'all':
		nstep_used = nstep_trimmed
	elif ars.isinteger(nstep_max):
		nstep_used = min([nstep_max,nstep_trimmed])
	else:
		print("Error: Cannot read atom dump - max number of steps must be 'all' or integer.\n")
		sys.exit()

	### report step counts
	print("{:1.2e} steps in simulation".format(nstep_recorded*dump_every))
	print("{:1.2e} steps recorded".format(nstep_recorded))
	print("{:1.2e} steps used".format(nstep_used))

	### interpret input
	if isinstance(bdis, str) and bdis == 'all':
		bdis = [list(range(1,int(np.ceil(nbd_total/coarse_points))+1))]
	elif ars.isinteger(bdis) and bdis < 0:
		bdis = [list(range(1,int(np.ceil(-bdis/coarse_points))+1))]
	elif ars.isinteger(bdis):
		bdis = [[bdis]]
	elif ars.isarray(bdis) and ars.isinteger(bdis[0]):
		bdis = [bdis[::coare_points]]
	elif ars.isarray(bdis) and ars.isarray(bdis[0]) and ars.isinteger(bdis[0][0]):
		for i in range(len(bdis)):
			bdis[i] = bdis[i][::coarse_points]
	else:
		print("Error: Cannot read atom dump - bead indices must be 'all', integer, 1D int array, or 2D int array.\n")
		sys.exit()

	### count total number of beads to use
	nbd_used = 0
	for i in range(len(bdis)):
		nbd_used += len(bdis[i])

	### extract the data
	points = np.zeros((nstep_used,nbd_used,3))
	col2s = np.zeros(nbd_used, dtype=int)
	groups = np.zeros(nbd_used, dtype=int)
	dbox3s = np.zeros((nstep_used,3))
	for i in range(nstep_used):
		point_count = 0
		for k in range(3):
			line = content[(nbd_total+9)*(nstep_skip+i*coarse_time)+5+k].split()
			dbox3s[i,k] = float(line[1]) - float(line[0])
		for g in range(len(bdis)):
			for j in range(len(bdis[g])):
				bdi = bdis[g][j]
				if bdi > nbd_total:
					print(f"Error: Cannot read atom dump - requested bead index {bdi} exceeds the number of beads in the simulation ({nbd_total}).\n")
					sys.exit()
				line = content[(nbd_total+9)*(nstep_skip+i*coarse_time)+9+bdi-1].split()
				if i == 0:
					col2s[point_count] = int(line[1])
					groups[point_count] = g + 1
				points[i,point_count] = (np.array(line[2:5],dtype=float)-1/2)*dbox3s[i]
				point_count += 1
		if not ignorePBC:
			points[i] = ars.applyPBC(points[i], dbox3s[i])
		if (i+1)%report_every == 0:
			print(f"processed {i+1} steps...")

	### results
	output = [ points, col2s ]
	output.append(dbox3s[0,0])
	if getDbox3s: output[-1] = dbox3s
	if len(bdis) > 1: output.append(groups)
	if getUsedEvery: output.append(dump_every*coarse_time)
	return output


### extract number of steps from lammps-style trajectory
def getNstep(datFile, nstep_skip=0, coarse_time=1):

	### load trajectory file
	ars.checkFileExist(datFile, "trajectory")
	with open(datFile, 'r') as f:
		content = f.readlines()

	### extract dump frequency
	nbd_total = int(content[3].split()[0])
	nstep_recorded = int(len(content)/(nbd_total+9))
	nstep_trimmed = int((nstep_recorded-nstep_skip-1)/coarse_time)+1
	return nstep_trimmed


### read lammps-style geometry
def readGeo(geoFile, **kwargs):

	### keyword arguments
	extraLabel	= None	if 'extraLabel' not in kwargs else kwargs['extraLabel']
	getDbox		= None	if 'getDbox' not in kwargs else kwargs['getDbox']
	getDbox3	= None	if 'getDbox3' not in kwargs else kwargs['getDbox3']

	### notes
	# all indices are stored directly as they appear in the geometry file; in
	  # other words, the molecule indices, type indices, and atom indices in 
	  # the bonds all start from 1.

	### load geometry file
	ars.checkFileExist(geoFile, "geometry")
	with open(geoFile, 'r') as f:
		content = f.readlines()

	### get atom and bond counts
	natom = -1
	nbond = -1
	nangle = -1
	for i in range(len(content)):
		if len(content[i].split()) == 2:
			if content[i].split()[1] == 'atoms':
				natom = int(content[i].split()[0])
			if content[i].split()[1] == 'bonds':
				nbond = int(content[i].split()[0])
			if content[i].split()[1] == 'angles':
				nangle = int(content[i].split()[0])
		if natom != -1 and nbond != -1 and nangle != -1:
			break
		if i == len(content)-1:
			if natom == -1:
				natom = 0
			if nbond == -1:
				nbond = 0
			if nangle == -1:
				nangle = 0

	### get box diameter
	if getDbox or getDbox3:
		dbox3 = np.zeros(3)
		for i in range(len(content)):
			line = content[i].split()
			if len(line) == 4 and line[2] == 'xlo':
				dbox3[0] = float(line[1]) - float(line[0])
			if len(line) == 4 and line[2] == 'ylo':
				dbox3[1] = float(line[1]) - float(line[0])
			if len(line) == 4 and line[2] == 'zlo':
				dbox3[2] = float(line[1]) - float(line[0])
			if all(dbox3>0):
				break

	### get atom information
	r = np.zeros((natom,3))
	ids = np.zeros(natom, dtype=int)
	molecules = np.zeros(natom, dtype=int)
	types = np.zeros(natom, dtype=int)
	charges = np.zeros(natom)
	readCharge = False
	if natom:
		for i in range(len(content)):
			if len(content[i].split()) > 0 and content[i].split()[0] == 'Atoms':
				line_index = i+2
				break	
		for i in range(natom):
			line = content[line_index].split()
			line_index += 1

			### identification
			ai = int(line[0])-1
			molecules[ai] = line[1]
			types[ai] = line[2]

			### assume molecular atom style
			if len(line) == 6 or len(line) == 9:
				r[ai] = line[3:6]

			### assume full atom style
			elif len(line) == 7 or len(line) == 10:
				if i == 0:
					readCharge = True
				charges[ai] = line[3]
				r[ai] = line[4:7]

			### throw error
			else:
				print("Error: Cannot read geometry - unable to surmise atom style.\n")
				sys.exit()

	### get bond information
	bonds = np.zeros((nbond,3), dtype=int)
	if nbond:
		for i in range(len(content)):
			if len(content[i].split()) > 0 and content[i].split()[0] == 'Bonds':
				line_index = i+2
				break
		for i in range(nbond):
			bonds[i,0] = content[line_index].split()[1]
			bonds[i,1] = content[line_index].split()[2]
			bonds[i,2] = content[line_index].split()[3]
			line_index += 1

	### get angle information
	angles = np.zeros((nangle,4), dtype=int)
	if nangle:
		for i in range(len(content)):
			if len(content[i].split()) > 0 and content[i].split()[0] == 'Angles':
				line_index = i+2
				break
		for i in range(nangle):
			angles[i,0] = content[line_index].split()[1]
			angles[i,1] = content[line_index].split()[2]
			angles[i,2] = content[line_index].split()[3]
			angles[i,3] = content[line_index].split()[4]
			line_index += 1


	### get bond information
	if extraLabel is not None:
		line_index = -1
		for i in range(len(content)):
			if len(content[i].split()) > 0 and content[i].split()[0] == extraLabel:
				line_index = i+2
				break

		### check if extras were found
		if line_index == -1:
			print("Error: extra label not found.\n")
			sys.exit()

		nextra = len(content[line_index].split())-1
		extras = np.zeros((natom,nextra))
		for i in range(natom):
			line = content[line_index].split()
			line_index += 1

			ai = int(line[0])-1
			for j in range(nextra):
				extras[ai,j] = line[j+1]

	### results
	output = [ r, molecules, types ]
	if readCharge: output.append(charges)
	output.append(bonds)
	output.append(angles)
	if extraLabel is not None: output.append(extras)
	if getDbox: output.append(dbox3[0])
	if getDbox3: output.append(dbox3)
	return output


### read cluster file
def readCluster(clusterFile):
	ars.checkFileExist(clusterFile, "cluster")
	with open(clusterFile, 'r') as f:
		content = f.readlines()
	content = ars.cleanFileContent(content)
	ncluster = int(len(content)/2)
	clusters = [None]*ncluster
	for c in range(ncluster):
		indices = content[1+c*2].split()
		clusters[c] = [None]*len(indices)
		for i in range(len(indices)):
			clusters[c][i] = int(indices[i])
	return clusters


### remove blank lines and comments from file content
def cleanFileContent(content):
	cleaned = []

	### loop over lines
	for line in content:

		### remove leading and trailing whitespaces
		stripped = line.strip()

		### remove blank lines and whole-line comments
		if not stripped or stripped.startswith("#"):
			continue

		### remove in-line comments
		if "#" in stripped:
			stripped = stripped.split("#", 1)[0].strip()

		### add meaty line to cleaned content
		if stripped:
			cleaned.append(stripped)

	### result
	return cleaned


### write lammps-style geometry
def writeGeo(geoFile, dbox3, r, molecules='auto', types='auto', bonds=None, angles=None, **kwargs):

	### additional keyword args
	natomType	= 'auto'	if 'natomType' not in kwargs else kwargs['natomType']
	nbondType	= 'auto'	if 'nbondType' not in kwargs else kwargs['nbondType']
	nangleType	= 'auto'	if 'nangleType' not in kwargs else kwargs['nangleType']
	masses		= 'auto'	if 'masses' not in kwargs else kwargs['masses']
	charges		= None		if 'charges' not in kwargs else kwargs['charges']
	extras		= None		if 'extras' not in kwargs else kwargs['extras']
	x_precision	= 2			if 'x_precision' not in kwargs else kwargs['x_precision']
	q_precision	= 4			if 'q_precision' not in kwargs else kwargs['q_precision']
	e_precision	= 4			if 'e_precision' not in kwargs else kwargs['e_precision']

	### notes
	# by convention, molecule/type/bond/angle indexing starts at 1, however, there is
	  # nothing in this function that requires this to be the case (it will print the
	  # values it is given).
	# bonds: nbond x 3 (bond type, atom 1, atom2) numpy array
	# angles: nangle x 4 (angle type, atom 1, atom2, atom 3) numpy array

	### count atoms
	natom = len(r)

	### interpret input
	if ars.isnumber(dbox3):
		dbox3 = np.ones(3)*dbox3
	elif not ars.isarray(dbox3) or len(dbox3) != 3:
		print("Flag: Not writing geometry file - dbox3 must be number or 3-element array.")
		return
	if isinstance(molecules, str) and molecules == 'auto':
		molecules = np.zeros(natom, dtype=int)
	if isinstance(types, str) and types == 'auto':
		types = np.ones(natom, dtype=int)
	if bonds is None:
		bonds = np.zeros((0,3), dtype=int)
	if angles is None:
		angles = np.zeros((0,4), dtype=int)

	### inerpret charges
	if charges is None:
		includeCharge = False
	elif isinstance(charges, str) and charges == 'auto':
		includeCharge = True
		charges = np.zeros(natom, dtype=int)
		len_charge = 1
	elif ars.isarray(charges) and len(charges) == natom:
		includeCharge = True
		len_charge = len(str(int(max(charges))))
	else:
		print("Flag: Not writing geometry file - charges must be 'auto' or natom-element array.")
		return

	### inerpret extras
	if extras is None:
		includeExtra = False
	elif ars.isarray(extras) and len(extras) == natom:
		includeExtra = True
		extras = np.array(extras)
		if len(extras.shape) == 1:
			extras = extras.reshape(-1,1)
		nextra = extras.shape[1]
		len_extra = [None]*nextra
		for i in range(nextra):
			len_extra[i] = len(str(int(max(extras[:,i]))))
	else:
		print("Flag: Not writing geometry file - if given, extras must array with natom elements in the first dimension.")
		return

	### count objects
	nmolecule = int(max(molecules))
	nbond = len(bonds)
	nangle = len(angles)

	### interpret input
	if isinstance(natomType, str) and natomType == 'auto':
		natomType = int(max(types))
	elif not ars.isinteger(natomType):
		print("Flag: Not writing geometry file - natomType must be 'auto' or integer.")
		return
	if isinstance(nbondType, str) and nbondType == 'auto':
		if nbond > 0:
			nbondType = int(max(bonds[:,0]))
		else:
			nbondType = 0
	elif not ars.isinteger(nbondType):
		print("Flag: Not writing geometry file - nbondType must be 'auto' or integer.")
		return
	if isinstance(nangleType, str) and nangleType == 'auto':
		if nangle > 0:
			nangleType = int(max(angles[:,0]))
		else:
			nangleType = 0
	elif not ars.isinteger(nangleType):
		print("Flag: Not writing geometry file - nangleType must be 'auto' or integer.")
		return

	### interpret masses
	if isinstance(masses, str) and masses == 'auto':
		masses = np.ones(natomType, dtype=int)
	elif not ars.isarray(masses) or len(masses) != natomType:
		print("Flag: Not writing geometry file - masses must be 'auto' or natomType-element array.")
		return

	### count digits
	len_natom = len(str(natom))
	len_nbond = len(str(nbond))
	len_nangle = len(str(nangle))
	len_nobject = max([len_natom,len_nbond,len_nangle])
	len_nmolecule = len(str(nmolecule))
	len_natomType = len(str(natomType))
	len_nbondType = len(str(nbondType))
	len_nangleType = len(str(nangleType))
	len_nobjectType = max([len_natomType,len_nbondType,len_nangleType])
	len_dbox3 = len(str(int(max(dbox3)/2)))

	### write to file
	with open(geoFile, 'w') as f:

		f.write("## Number of Objects\n")
		f.write(f"\t{natom:<{len_nobject}} atoms\n")
		if nbond:
			f.write(f"\t{nbond:<{len_nobject}} bonds\n")
		if nangle:
			f.write(f"\t{nangle:<{len_nobject}} angles\n")

		f.write("\n## Number of Object Types\n")
		f.write(f"\t{natomType:<{len_nobjectType}} atom types\n")
		if nbondType:
			f.write(f"\t{nbondType:<{len_nobjectType}} bond types\n")
		if nangleType:
			f.write(f"\t{nangleType:<{len_nobjectType}} angle types\n")

		f.write("\n## Simulation Box\n")
		f.write(f"\t{-dbox3[0]/2:>{len_dbox3+x_precision+2}.{x_precision}f} {dbox3[0]/2:>{len_dbox3+x_precision+1}.{x_precision}f} xlo xhi\n")
		f.write(f"\t{-dbox3[1]/2:>{len_dbox3+x_precision+2}.{x_precision}f} {dbox3[1]/2:>{len_dbox3+x_precision+1}.{x_precision}f} ylo yhi\n")
		f.write(f"\t{-dbox3[2]/2:>{len_dbox3+x_precision+2}.{x_precision}f} {dbox3[2]/2:>{len_dbox3+x_precision+1}.{x_precision}f} zlo zhi\n")

		f.write("\nMasses\n\n")
		for i in range(natomType):
			f.write(f"\t{i+1:<{len_natomType}} {masses[i]}\n")

		f.write("\nAtoms\n\n")
		for i in range(natom):
			f.write(f"\t{i+1:<{len_natom}}" + \
					f" {int(molecules[i]):<{len_nmolecule}}" + \
					f" {int(types[i]):<{len_natomType}}")
			if includeCharge:
				f.write(f" {charges[i]:>{len_charge+q_precision+1}.{q_precision}f}") 
			f.write(f"  {r[i,0]:>{len_dbox3+x_precision+2}.{x_precision}f}" + \
					 f" {r[i,1]:>{len_dbox3+x_precision+2}.{x_precision}f}" + \
					 f" {r[i,2]:>{len_dbox3+x_precision+2}.{x_precision}f}\n")

		if nbond:
			f.write("\nBonds\n\n")
			for i in range(nbond):
				f.write(f"\t{i+1:<{len_nbond}} " + \
						f"{int(bonds[i,0]):<{len_nbondType}}  " + \
						f"{int(bonds[i,1]):<{len_natom}} " + \
						f"{int(bonds[i,2]):<{len_natom}}\n")

		if nangle:
			f.write("\nAngles\n\n")
			for i in range(nangle):
				f.write(f"\t{i+1:<{len_nangle}} " + \
						f"{int(angles[i,0]):<{len_nangleType}}  " + \
						f"{int(angles[i,1]):<{len_natom}} " + \
						f"{int(angles[i,2]):<{len_natom}} " + \
						f"{int(angles[i,3]):<{len_natom}}\n")

		if includeExtra:
			f.write("\nExtras\n\n")
			for i in range(natom):
				f.write(f"\t{i+1:<{len_natom}}")
				for j in range(nextra):
					f.write(f" {extras[i][j]:>{len_extra[j]+e_precision+2}.{e_precision}f}")
				f.write("\n")


### load array of variables from pickle file
def unpickle(pklFile, dims=None, hushExtraFlag=False):

	### read file
	ars.checkFileExist(pklFile, "pickle")
	with open(pklFile, 'rb') as f:
		cucumber = pickle.load(f)

	### check and trim content
	if dims is not None:
		nvar = len(dims)

		### make into array if single value
		if not ars.isarray(cucumber):
			cucumber = [ cucumber ]

		### make sure pickle array is long enough
		if len(cucumber) < len(dims):
			print("Error: pickle array contained fewer elements than expected.\n")
			sys.exit()

		### trim pickle array if too long
		elif len(cucumber) > len(sims):
			if not hushExtraFlag:
				print("Flag: pickle array contained more elements than expected, ignoring some elements of the pickle array.")
			cucumber = cucumber[:len(dims)]

		### check variables
		for i in range(nvar):

			### unknown dimension
			if dims[i] == None:
				continue

			### single value expected
			elif dims[i] == 0:
				if not ars.isnumber(cucumber[i]):
					print(f"Error: element {i} of the pickle array does not match the expected data type (number).\n")
					sys.exit()

			### if not single value, must be array
			elif not ars.isarray(cucumber[i]):
				print(f"Error: element {i} of the pickle array does not match the expected data type (array).\n")
				sys.exit()

			### if numpy array, must have correct shape
			elif isinstance(cucumber[i], np.ndarray):
				if len(cucumber[i].shape) != dims[i]:
					print(f"Error: element {i} of the pickle array does not have the expected shape ({dims[i]}).\n")
					sys.exit()

	### result
	return cucumber


### set pretty matplotlib defaults
def magicPlot(pubReady=False):

	### set default magic settings
	params = {
		'figure.figsize'	: '8,6',
		'font.family'		: 'Times',
		'text.usetex'		: True,
		'errorbar.capsize'	: 3,
		'lines.markersize'	: 6,
		'legend.fontsize'	: 14,
		'xtick.labelsize'	: 14,
		'ytick.labelsize'	: 14,
		'axes.labelsize'	: 14,
		'axes.titlesize'	: 16
	}
	plt.rcParams.update(params)

	### set default magic settings
	paramsPub = {
		'figure.figsize'	: '8,6',
		'font.family'		: 'Times',
		'text.usetex'		: True,
		'errorbar.capsize'	: 3,
		'lines.markersize'	: 6,
		'legend.fontsize'	: 20,
		'xtick.labelsize'	: 20,
		'ytick.labelsize'	: 20,
		'axes.labelsize'	: 20,
		'axes.titlesize'	: 24
	}

	if not pubReady:
		plt.rcParams.update(params)
	else:
		plt.rcParams.update(paramsPub)


### plot a nice histogram
def plotHist(A, Alabel=None, title=None, figLabel="Hist", nbin='auto', Alim_bin='auto', Alim_plot='auto', Ylabel='auto', useDensity=False, rng=np.random, **kwargs):

	### to do
	# add error bars for bins (both sqrt(n) option and bootstrap option)

	### additional keyword args
	weights			= None		if 'weights' not in kwargs else kwargs['weights']
	plotBins		= True		if 'plotBins' not in kwargs else kwargs['plotBins']
	plotLine		= False		if 'plotLine' not in kwargs else kwargs['plotLine']
	plotGauss		= False		if 'plotGauss' not in kwargs else kwargs['plotGauss']
	plotGaussErr	= False		if 'plotGaussErr' not in kwargs else kwargs['plotGaussErr']
	color			= None		if 'color' not in kwargs else kwargs['color']
	alpha			= 0.6		if 'alpha' not in kwargs else kwargs['alpha']
	label			= None		if 'label' not in kwargs else kwargs['label']
	plotAvg			= False		if 'plotAvg' not in kwargs else kwargs['plotAvg']
	plotMed			= False		if 'plotMed' not in kwargs else kwargs['plotMed']
	plotStd			= False		if 'plotStd' not in kwargs else kwargs['plotStd']
	avg_label		= 'auto'	if 'avg_label' not in kwargs else kwargs['avg_label']
	avg_color		= 'red'		if 'avg_color' not in kwargs else kwargs['avg_color']
	med_label		= 'auto'	if 'med_label' not in kwargs else kwargs['med_label']
	med_color		= 'red'		if 'med_color' not in kwargs else kwargs['med_color']
	std_label		= 'auto'	if 'std_label' not in kwargs else kwargs['std_label']
	std_color		= 'red'		if 'std_color' not in kwargs else kwargs['std_color']

	### ensure valid plot type combination
	if not plotBins and not plotLine and not plotGauss:
		print("Flag: Skipping histogram plot - at least one plot type (bins, line, gauss) must be true.")
		return
	if plotLine and plotGauss:
		print("Flag: Skipping histogram plot - cannot plot both line and gauss.")
		return

	### interpret binning input
	if isinstance(nbin, str) and nbin == 'auto':
		nbin = ars.optbins(A, 50)
	elif not ars.isinteger(nbin):
		print("Flag: Skipping histogram plot - number of histogram bins must be either 'auto' or integer.")
		return
	if isinstance(Alim_bin, str) and Alim_bin == 'auto':
		Alim_bin = [ min(A), max(A) ]
		if Alim_bin[0] == Alim_bin[1]:
			print("Flag: Skipping hitogram plot - all values are the same.")
			return
	elif not ars.isarray(Alim_bin) or len(Alim_bin) != 2:
		print("Flag: Skipping histogram plot - variable limits must be either 'auto' or 2-element array.")
		return
	if isinstance(Alim_plot, str) and Alim_plot == 'auto':
		dAbin = (Alim_bin[1]-Alim_bin[0])/nbin
		Alim_plot = [ Alim_bin[0]-dAbin/2, Alim_bin[1]+dAbin/2 ]
	elif not ars.isarray(Alim_plot) or len(Alim_plot) != 2:
		if Alim_plot is not None:
			print("Flag: Skipping histogram plot - variable limits must be None, 'auto', or 2-element array.")
			return

	### interpret line labels
	if avg_label == 'auto':
		avg_label = f"$\\mu$"
	elif avg_label is not None:
		avg_label = "$\\mu_{\\textrm{" + f"{avg_label}" + "}}$"
	if med_label == 'auto':
		med_label = f"$M$"
	elif med_label is not None:
		med_label = "$M_{\\textrm{" + f"{med_label}" + "}}$"
	if std_label == 'auto':
		std_label = f"$\\sigma$"
	elif std_label is not None:
		std_label = "$\\sigma_{\\textrm{" + f"{std_label}" + "}}$"

	### calculate statistics
	if plotAvg or plotStd:
		avg = np.mean(A)
	if plotMed:
		med = np.median(A)
	if plotStd:
		std = np.std(A)

	### plot histogram bins
	plt.figure(figLabel)
	if plotBins:
		patches = plt.hist(A, nbin, weights=weights, range=Alim_bin, density=useDensity, color=color, alpha=alpha)[2]
		if not plotLine and not plotGauss:
			plt.hist(A, nbin, weights=weights, range=Alim_bin, density=useDensity, facecolor='none', edgecolor='black')
		if label is not None:
			patches[0].set_label(label)
		color = patches[0].get_facecolor()

	### plot histogram as line
	if plotLine:
		heights, edges = np.histogram(A, nbin, weights=weights, range=Alim_bin, density=useDensity)
		edges = edges[:len(edges)-1] + 1/2*(edges[1]-edges[0])
		curve = plt.plot(edges, heights, color=color, linewidth=2, alpha=1)[0]
		if not plotBins:
			color = curve.get_color()
			if label is not None:
				curve.set_label(label)

	### plot histogram as gaussian kernel-density estimate
	if plotGauss:
		npoint_gauss = 100
		X = np.linspace(Alim_bin[0], Alim_bin[1], npoint_gauss)
		Y = gaussian_kde(A, weights=weights)(X)
		if not useDensity:
			dA_bin = (Alim_bin[1]-Alim_bin[0])/nbin
			Y *= len(A)*dA_bin
		curve = plt.plot(X, Y, color=color, linewidth=2, alpha=1)[0]
		if not plotBins:
			color_data = curve.get_color()
			if label is not None:
				curve.set_label(label)

		### plot gaussian KDE fit error
		if plotGaussErr:
			nbootstrap = 100
			boot = np.zeros((nbootstrap, npoint_gauss))
			if weights is None:
				weights = np.ones(len(A))
			probs = weights / np.sum(weights)
			for b in range(nbootstrap):
				idxs = rng.choice(len(A), size=len(A), replace=True, p=probs)
				boot[b] = gaussian_kde(A[idxs], weights=weights[idxs])(X)
			Y_lower = np.percentile(boot, 5, axis=0)
			Y_upper = np.percentile(boot, 95, axis=0)
			if not useDensity:
				dA_bin = (Alim_bin[1]-Alim_bin[0])/nbin
				Y_lower *= len(A)*dA_bin
				Y_upper *= len(A)*dA_bin
			plt.fill_between(X, Y_lower, Y_upper, color=color, alpha=0.2, linewidth=0)

	### plot average line
	if plotAvg:
		line = plt.axvline(avg, linestyle='--', linewidth=2, alpha=1)
		if avg_color == 'match':
			line.set_color(color)
		else:
			line.set_color(avg_color)
		if avg_label is not None:
			line.set_label(f"{avg_label} = {avg:0.2f}")

	### plot median line
	if plotMed:
		line = plt.axvline(med, linestyle='-.', linewidth=2, alpha=1)
		if med_color == 'match':
			line.set_color(color)
		else:
			line.set_color(med_color)
		if med_label is not None:
			line.set_label(f"{med_label} = {med:0.2f}")

	### plot standard deviation lines
	if plotStd:
		line = plt.axvline(avg+std, linestyle=':', linewidth=2, alpha=1)
		if std_color == 'match':
			line.set_color(color)
		else:
			line.set_color(std_color)
		line = plt.axvline(avg-std, linestyle=':', linewidth=2, alpha=1)
		if std_color == 'match':
			line.set_color(color)
		else:
			line.set_color(std_color)
		if std_label is not None:
			line.set_label(f"{std_label} = {std:0.2f}")

	### formatting
	plt.ylim(bottom=0, auto=True)
	if Alim_plot is not None:
		plt.xlim(Alim_plot)
	if Alabel is not None:
		plt.xlabel(Alabel)
	if Ylabel == 'auto':
		if useDensity:
			plt.ylabel("Density")
		else:
			plt.ylabel("Count")
	elif Ylabel is not None:
		plt.ylabel(Ylabel)
	if title is not None:
		plt.title(title)
	if label or (plotAvg and avg_label is not None) or (plotMed and med_label is not None) or (plotStd and std_label is not None):
		plt.legend()


### shift trajectory, placing the given point at the center, optionally unwrapping molecules at boundary
def centerPointsMolecule(points, molecules, dbox3s, center=1, unwrap=True, report_every=100):

	### notes
	# as the notation suggests, the indices contained in molecules must start at 1.
	# particles located perfectly at the origin are assumed to be dummy, and are thus
	  # not included in the center of mass calculation.

	### get counts
	nstep = points.shape[0]
	npoint = points.shape[1]
	nmolecule = int(max(molecules))

	### interpret input
	if ars.isnumber(dbox3s):
		dbox3s = np.ones(nstep)*dbox3s
	if ars.isarray(dbox3s) and ars.isnumber(dbox3s[0]) and len(dbox3s) == 3:
		dbox3s = np.ones((nstep,3))*dbox3s
	elif not ars.isarray(dbox3s) or len(dbox3s) != nstep or not (ars.isnumber(dbox3s[0]) or (ars.isarray(dbox3s[0]) and len(dbox3s[0]) != 3)):
		print("Error: Cannot center points - dbox3s must be number, nstep-element array, or nstep x 3 array.\n")
		sys.exit()

	### sort points by molecule
	points_moleculed = ars.sortPointsByMolecule(points, molecules)

	### initialize
	molecule_coms = np.zeros((nmolecule,3))
	points_centered = np.zeros((nstep,npoint,3))

	### loop over steps
	print("Centering trajectory...")
	for i in range(nstep):

		### calculate molecule coms
		for j in range(nmolecule):
			if ars.checkAllDummy(points_moleculed[j][i]):
				molecule_coms[j] = np.zeros(3)
			elif ars.checkAnyDummy(points_moleculed[j][i]):
				print("Error: Molecule contains mixed dummy and activated beads.\n")
				sys.exit()
			molecule_coms[j] = ars.calcCOM(points_moleculed[j][i], dbox3s[i])

		### set centering point
		if center == 'none':
			com = np.zeros(3)
		elif center == 'com' or center == 'com_points' or center == 'com_beads' or center == 'com_bases':
			com = ars.calcCOMnoDummy(points[i], dbox3s[i])
		elif center == 'com_molecules' or center == 'com_clusters':
			com = ars.calcCOMnoDummy(molecule_coms, dbox3s[i])
		elif ars.isinteger(center) and center <= nmolecule:
			com = molecule_coms[center-1]
		else:
			print("Error: Cannot center points - center must be either 'none', 'com', 'com_molecules', or integer <= nmolecule.\n")
			sys.exit()

		### center the points
		for j in range(npoint):
			if not all(molecule_coms[molecules[j]-1]==0):
				points_centered[i,j] = ars.applyPBC(points[i,j]-com, dbox3s[i])

		### unwrap molecules at boundary
		if unwrap:
			molecule_coms_centered = np.zeros((nmolecule,3))
			for j in range(nmolecule):
				if not all(molecule_coms[j]==0):
					molecule_coms_centered[j] = ars.applyPBC(molecule_coms[j]-com, dbox3s[i])
			for j in range(npoint):
				ref = molecule_coms_centered[molecules[j]-1]
				points_centered[i,j] = ref + ars.applyPBC(points_centered[i,j]-ref, dbox3s[i])

		### progress update
		if report_every and (i+1)%report_every == 0:
			print(f"centered {i+1} steps...")

	### result
	return points_centered


### calculate center of mass, excluding dummy particle
def calcCOMnoDummy(r, dbox3):
	if ars.checkAllDummy(r):
		return np.zeros(3)
	mask_noDummy = ~np.all(r==0, axis=1)
	return ars.calcCOM(r[mask_noDummy], dbox3)


### calculate center of mass, using method from Bai and Breen 2008
def calcCOM(r, dbox3):
	xi_bar = np.mean( np.cos(2*np.pi*(r/dbox3+1/2)), axis=0 )
	zeta_bar = np.mean( np.sin(2*np.pi*(r/dbox3+1/2)), axis=0 )
	theta_bar = np.arctan2(-zeta_bar, -xi_bar) + np.pi
	r_ref = dbox3*(theta_bar/(2*np.pi)-1/2)
	com = r_ref + np.mean( ars.applyPBC(r-r_ref, dbox3), axis=0 )
	return com


### place each point in the same image as its preceeding neighbor
def unwrapChain(r, dbox3):
	npoint = r.shape[0]
	r_unwrapped = np.zeros((npoint,3))
	r_unwrapped[0] = r[0]
	for j in range(1,npoint):
		ref = r_unwrapped[j-1]
		r_unwrapped[j] = ref + ars.applyPBC( r[j]-ref, dbox3 )
	return r_unwrapped


### align the principal components of the given points with coordinate axes
def alignPCs(r, indices='all', axis_rank=[0,1,2], getPCs=False):

	### notes
	# indices gives the points from which to center, calculate PCs, and rotate.
	# axis rank gives the PC that each axis gets (in default, x-axis gets largest PC).
	# as is standard, the positions array contains points in the first dimension and
	  # coordinates in the second; in covariance terminology, this translates to 
	  # observations in rows and variables in columns.

	### interpret input
	if isinstance(indices, str) and indices == 'all':
		indices = np.arange(len(r))
	elif ars.isinteger(indices):
		indices = np.arange(indices)
	elif not ars.isarray(indices) or not ars.isinteger(indices[0]):
		print("Error: indices must be 'auto', integer, or int array.\n")
		sys.exit()

	### center about the given points
	com = np.mean(r[indices], axis=0)
	r_centered = r - com

	### get principal components
	cov = np.cov(r_centered[indices], rowvar=False)				
	eigenvalues, eigenvectors = np.linalg.eigh(cov)
	PCs_decreasing = eigenvectors[:,np.argsort(eigenvalues)[::-1]]
	PCs_axisRanked = PCs_decreasing[:,axis_rank]

	### enforce right-handedness
	if np.linalg.det(PCs_axisRanked) < 0:
		PCs_axisRanked[:, -1] *= -1

	### rotate positions, add back center
	r_rot = r_centered @ PCs_axisRanked
	r_aligned = r_rot + com

	### results
	output = [ r_aligned ]
	if getPCs: output.append(PCs_axisRanked)
	if len(output) == 1: output = output[0]
	return output


### calculate optimum number of histogram bins
def optbins(A, maxM):
	N = len(A)
	logp = np.zeros(maxM)
	for M in range(1, maxM+1):
		n = np.histogram(A,bins=M)[0]
		part1 = N*np.log(M) + gammaln(M/2) - gammaln(N+M/2)
		part2 = -M*gammaln(1/2) + np.sum(gammaln(n+1/2))
		logp[M-1] = part1 + part2
	optM = np.argmax(logp) + 1
	return optM


### calculate sem assuming independent measurements
def calcSEM(A):
	return np.std(A) / np.sqrt(len(A))


### check for overlap between a bead and a list of beads
def checkOverlap(r0, r_other, sigma, dbox3):
	return np.any(np.linalg.norm(ars.applyPBC(r_other-r0, dbox3),axis=1) < sigma)


### calculate moving average of an array
def movingAvg(A, stride=1):
	if stride < 1:
		print("Flag: Skipping moving average, stride must be positive integer.")
	avg = np.convolve(A, np.ones(stride)/stride, mode='valid')
	pad_left = (stride - 1) // 2
	pad_right = stride // 2
	return np.pad(avg, (pad_left,pad_right), mode='edge')


### divide vector by magnitude
def unitVector(vector):
	return vector / np.linalg.norm(vector)


### apply periodic boundary condition
def applyPBC(r, dbox):

	### notes
	# handles single values, single points, or arrays of points
	# dbox can be single value or ndim-element array
	# arrays must be numpy arrays

	return r - dbox*np.round(r/dbox)


### unit vector with random orientaiton and given number of dimensions
def randUnitVec(rng=np.random, ndim=3):
	return ars.unitVector(rng.normal(size=ndim))


### vector randomly placed within box
def randPos(dbox3, rng=np.random):
	if ars.isnumber(dbox3):
		dbox3 = np.ones(3)*dbox3
	x = np.zeros(3)
	for i in range(3):
		x[i] = rng.uniform(-dbox3[i]/2, dbox3[i]/2)
	return x


### get common nice colors
def getColor(color):
	if color == 'teal':
		return np.array([0,145,147])
	elif color == 'orchid':
		return np.array([122,129,255])
	elif color == 'silver':
		return np.array([214,241,241])
	elif color == 'purple':
		return np.array([68,1,84])
	elif color == 'grey':
		return np.array([153,153,153])
	else:
		print("Error: Unknown color.\n")
		sys.exit()


### sort points into molecules
def sortPointsByMolecule(points, molecules):
	nstep = points.shape[0]
	npoint = points.shape[1]
	nmolecule = int(max(molecules))
	points_moleculed = [None]*nmolecule
	for m in range(nmolecule):
		points_moleculed[m] = np.zeros((nstep,sum(molecules==m+1),3))
	for i in range(nstep):
		n_molecule_count = np.zeros(nmolecule, dtype=int)
		for j in range(npoint):
			points_moleculed[molecules[j]-1][i,n_molecule_count[molecules[j]-1]] = points[i,j]
			n_molecule_count[molecules[j]-1] += 1
	return points_moleculed


### determine if position array contains any dummy beads
def checkAnyDummy(r):
	return np.any(np.all(r==0, axis=1))


### determine if position array contains any dummy beads
def checkAllDummy(r):
	return np.all(r==0)


### determine if file exists
def checkFileExist(file, name="the", required=True):
	if os.path.isfile(file):
		return True
	else:
		if required:
			print(f"Error: Could not find {name} file:")
			print(file + "\n")
			sys.exit()
		else:
			print(f"Flag: Could not find {name} file.")
			return False


### creates new folder, only if it doesn't already exist
def createSafeFold(newFold):
	os.makedirs(newFold, exist_ok=True)


### creates new empty folder
def createEmptyFold(newFold):
	if os.path.exists(newFold):
		shutil.rmtree(newFold)
	os.makedirs(newFold)


### render sequential array compactly
def compressSeqArr(A):
	if all(A[i]+1 == A[i+1] for i in range(len(A)-1)):
		return f"[ {A[0]} ... {A[-1]} ]"
	else:
		return str(A)


### test if variable is numeric (both float and integer count)
def isnumber(x):
	try:
		value = float(x)
		return True
	except:
		return False


### test if variable is an integer (both python int and numpy int count)
def isinteger(x):
	if isinstance(x, int):
		return True
	elif isinstance(x, np.int64):
		return True
	else:
		return False


### check if variable is an array (both list and numpy array count)
def isarray(x):
	if isinstance(x, list):
		return True
	elif isinstance(x, np.ndarray):
		return True
	else:
		return False


