import armament as ars
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from scipy.stats import gaussian_kde
from scipy.stats import norm
from scipy.stats import lognorm
from scipy.special import gammaln
from scipy.ndimage import gaussian_filter1d
import pickle
import os
import sys

### read lammps-style trajectory
def readAtomDump(datFile, nstep_skip=0, coarse_time=1, bdis='all', coarse_points=1, nstep_max='all', **kwargs):
	
	### additional keyword args
	ignorePBC			= False		if 'ignorePBC' not in kwargs else kwargs['ignorePBC']
	getDbox3s			= False		if 'getDbox3s' not in kwargs else kwargs['getDbox3s']
	getStepsPerFrame	= False		if 'getStepsPerFrame' not in kwargs else kwargs['getStepsPerFrame']
	report_every		= 1000		if 'report_every' not in kwargs else kwargs['report_every']
	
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
	if len(content) > nbd_total+10:
		steps_per_frame = int(content[nbd_total+10].split()[0]) - int(content[1].split()[0])
	else:
		steps_per_frame = 0
	nstep_recorded = int(len(content)/(nbd_total+9))
	nstep_trimmed = int((nstep_recorded-nstep_skip-1)/coarse_time)+1
	if nstep_trimmed <= 0:
		print("Error: Cannot read atom dump - too much initial time cut off.\n")
		sys.exit()

	### interpret input
	if isinstance(nstep_max, str) and nstep_max == 'all':
		nstep_use = nstep_trimmed
	elif ars.isinteger(nstep_max):
		nstep_use = min([nstep_max,nstep_trimmed])
	else:
		print("Error: Cannot read atom dump - max number of steps must be 'all' or integer.\n")
		sys.exit()

	### report step counts
	print("{:1.2e} steps in simulation".format((nstep_recorded-1)*steps_per_frame))
	print("{:1.2e} steps in trajectory".format(nstep_recorded))
	print("{:1.2e} steps for analysis".format(nstep_use))

	### interpret input
	if isinstance(bdis, str) and bdis == 'all':
		bdis = [list(range(1,int(np.ceil(nbd_total/coarse_points))+1))]
	elif ars.isinteger(bdis) and bdis < 0:
		bdis = [list(range(1,int(np.ceil(-bdis/coarse_points))+1))]
	elif ars.isinteger(bdis):
		bdis = [[bdis]]
	elif ars.isarray(bdis) and ars.isinteger(bdis[0]):
		bdis = [bdis[::coarse_points]]
	elif ars.isarray(bdis) and ars.isarray(bdis[0]) and ars.isinteger(bdis[0][0]):
		for i in range(len(bdis)):
			bdis[i] = bdis[i][::coarse_points]
	else:
		print("Error: Cannot read atom dump - bead indices must be 'all', integer, 1D int array, or 2D int array.\n")
		sys.exit()

	### count total number of beads to use
	nbd_use = 0
	for i in range(len(bdis)):
		nbd_use += len(bdis[i])

	### extract the data
	points = np.zeros((nstep_use,nbd_use,3))
	col2s = np.zeros(nbd_use, dtype=int)
	groups = np.zeros(nbd_use, dtype=int)
	dbox3s = np.zeros((nstep_use,3))
	for i in range(nstep_use):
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
	if getStepsPerFrame: output.append(steps_per_frame*coarse_time)
	return output


### extract number of steps from lammps-style trajectory
def getNstep(datFile, nstep_skip=0, coarse_time=1):
	ars.checkFileExist(datFile, "trajectory")
	with open(datFile, 'r') as f:
		for i, line in enumerate(f):
			if i == 3:
				nbd_total = int(line.split()[0])
				break
		nlines = i + 1 + sum(1 for _ in f)
	nstep_recorded = int(nlines / (nbd_total + 9))
	nstep_trimmed = int((nstep_recorded - nstep_skip - 1) / coarse_time) + 1
	if nstep_trimmed <= 0:
		print("Error: Cannot get number of steps in atom dump - too much initial time cut off.\n")
		sys.exit()
	return nstep_trimmed


### extract effective steps per frame from lammps-style trajectory
def getStepsPerFrame(datFile, coarse_time=1):
	ars.checkFileExist(datFile, "trajectory")
	steps_per_frame = 0
	with open(datFile, 'r') as f:
		for i, line in enumerate(f):
			if i == 1:
				step_initial = int(line.split()[0])
			if i == 3:
				nbd_total = int(line.split()[0])
			if i > 3 and i == nbd_total + 10:
				steps_per_frame = int(line.split()[0]) - step_initial
				break
	return steps_per_frame * coarse_time


### read the given columns from a dump file
def readDump(dumpFile, nstep_skip=0, coarse_time=1, cols='all', nstep_max='all', **kwargs):

	### additional keyword arguments
	isInt = False if 'isInt' not in kwargs else kwargs['isInt']

	### find dump file
	print("Parsing LAMMPS-style dump...")
	ars.checkFileExist(dumpFile, "dump")

	### get metadata
	with open(dumpFile, 'r') as f:
		content = iter(f)
		for line in range(9):
			next(content)
		ncol_dump = len(next(content).split())

	### interpret input
	if cols == 'all':
		cols = np.arange(ncol_dump,dtype=int)
	elif ars.isinteger(cols) and cols < ncol_dump:
		cols = np.asarray([cols])
	elif ars.isarray(cols) and ars.isinteger(cols[0]) and max(cols) < ncol_dump:
		cols = np.asarray(cols)
	else:
		print("Error: Cannot read dump - columns must be 'all', integer, or 1D integer array.")
		sys.exit()
	if isinstance(nstep_max, str) and nstep_max == 'all':
		nstep_max = 0
	elif not ars.isinteger(nstep_max):
		print("Error: Cannot read dump - max number of steps must be 'all' or integer.\n")
		sys.exit()

	### count columns
	ncol = len(cols)

	### initialize
	data = []
	step_count = 0

	### loop over lines
	with open(dumpFile, 'r') as f:
		content = iter(f)
		for line in content:

			### do nothing with first line and skip next 2 lines
			for line in range(2): next(content)

			### count entries for this step
			nentry = int(next(content))

			### skip next 5 lines
			for line in range(5): next(content)

			### determine if skipping step
			if step_count < nstep_skip or (step_count-nstep_skip)%coarse_time != 0:
				for line in range(nentry):
					next(content)

			### if reading step
			else:

				### initialize step data
				dtype = int if isInt else float
				data_step = np.zeros((nentry,ncol), dtype=dtype)

				### read data
				for i in range(nentry):
					line = next(content).split()
					data_step[i] = [line[c] for c in cols]

				### save step data
				data.append(data_step)

				### stop collecting data
				if len(data) == nstep_max:
					break

			### increase step count
			step_count = step_count + 1

	### result
	return data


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


### write lammps-style atom dump
def writeAtomDump(outDatFile, dbox3s, points, col2s='auto', steps_per_frame=1, setColor=True):
	nstep = points.shape[0]
	npoint = points.shape[1]

	### interpret input
	if ars.isnumber(dbox3s):
		dbox3s = np.ones((nstep,3))*dbox3s
	elif ars.isarray(dbox3s) and ars.isnumber(dbox3s[0]) and len(dbox3s) == 3:
		dbox3s = np.ones((nstep,3))*dbox3s
	elif not ars.isarray(dbox3s) or len(dbox3s) != nstep or not ars.isarray(dbox3s[0]) or len(dbox3s[0]) != 3:
		print("Error: Cannot center points - dbox3s must be number, nstep-element array, or nstep x 3 array.\n")
		sys.exit()
	if isinstance(col2s, str) and col2s == 'auto':
		col2s = np.ones(npoint, dtype=int)

	### count digits
	len_npoint = len(str(npoint))
	len_ncol2 = len(str(max(col2s)))

	### write file
	with open(outDatFile,'w') as f:
		for i in range(nstep):
			len_dbox = len(str(int(max(dbox3s[i])/2)))
			f.write(f"ITEM: TIMESTEP\n{i*steps_per_frame}\n")
			f.write(f"ITEM: NUMBER OF ATOMS\n{npoint}\n")
			f.write(f"ITEM: BOX BOUNDS pp pp pp\n")
			f.write(f"-{dbox3s[i,0]/2:<{len_dbox+3}.2f} {dbox3s[i,0]/2:<{len_dbox+3}.2f} xlo xhi\n")
			f.write(f"-{dbox3s[i,1]/2:<{len_dbox+3}.2f} {dbox3s[i,1]/2:<{len_dbox+3}.2f} ylo yhi\n")
			f.write(f"-{dbox3s[i,2]/2:<{len_dbox+3}.2f} {dbox3s[i,2]/2:<{len_dbox+3}.2f} zlo zhi\n")
			if setColor:
				f.write("ITEM: ATOMS id type xs ys zs\n")
			else:
				f.write("ITEM: ATOMS id mol xs ys zs\n")
			for j in range(npoint):
				f.write(f"{j+1:<{len_npoint}} " + \
						f"{col2s[j]:<{len_ncol2}} " + \
						f"{points[i,j,0]/dbox3s[i,0]+1/2:10.8f} " + \
						f"{points[i,j,1]/dbox3s[i,1]+1/2:10.8f} " + \
						f"{points[i,j,2]/dbox3s[i,2]+1/2:10.8f}\n")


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
	
	### count objects
	natom = len(r)
	nbond = len(bonds) if bonds is not None else 0
	nangle = len(angles) if angles is not None else 0

	### interpret required data
	if ars.isnumber(dbox3):
		dbox3 = np.ones(3)*dbox3
	elif not ars.isarray(dbox3) or len(dbox3) != 3:
		print("Flag: Not writing geometry file - dbox3 must be number or 3-element array.")
		return
	if isinstance(molecules, str) and molecules == 'auto':
		molecules = np.zeros(natom, dtype=int)
	if isinstance(types, str) and types == 'auto':
		types = np.ones(natom, dtype=int)

	### inerpret charges
	if charges is None:
		includeCharge = False
	elif isinstance(charges, str) and charges == 'auto':
		includeCharge = True
		charges = np.zeros(natom, dtype=int)
	elif ars.isarray(charges) and len(charges) == natom:
		includeCharge = True
	else:
		print("Flag: Not writing geometry file - charges must be 'auto' or natom-element array.")
		return

	### inerpret extras
	if extras is None:
		includeExtra = False
	elif ars.isarray(extras) and len(extras) == natom:
		includeExtra = True
	else:
		print("Flag: Not writing geometry file - extras must be array with natom elements in the first dimension.")
		return

	### numpify data
	r = np.asarray(r)
	molecules = np.asarray(molecules)
	types = np.asarray(types)
	bonds = np.asarray(bonds)
	angles = np.asarray(angles)
	charges = np.asarray(charges)
	extras = np.asarray(extras)

	### interpret object counts
	if isinstance(natomType, str) and natomType == 'auto':
		natomType = int(max(types))
	elif not ars.isinteger(natomType):
		print("Flag: Not writing geometry file - natomType must be 'auto' or integer.")
		return
	if isinstance(nbondType, str) and nbondType == 'auto':
		nbondType = int(max(bonds[:,0])) if nbond else 0
	elif not ars.isinteger(nbondType):
		print("Flag: Not writing geometry file - nbondType must be 'auto' or integer.")
		return
	if isinstance(nangleType, str) and nangleType == 'auto':
		nangleType = int(max(angles[:,0])) if nangle else 0
	elif not ars.isinteger(nangleType):
		print("Flag: Not writing geometry file - nangleType must be 'auto' or integer.")
		return

	### interpret masses
	if isinstance(masses, str) and masses == 'auto':
		masses = np.ones(natomType, dtype=int)
	elif not ars.isarray(masses) or len(masses) != natomType:
		print("Flag: Not writing geometry file - masses must be 'auto' or natomType-element array.")
		return

	### process extras
	if includeExtra:
		if len(extras.shape) == 1:
			extras = extras.reshape(-1,1)
		nextra = extras.shape[1]
		if ars.isinteger(e_precision):
			e_precision = [e_precision]*nextra
		elif not ars.isarray(e_precision) or len(e_precision) != nextra:
			print("Flag: Not writing geometry file - extra precision must be integer or nextra-element array.")
			return

	### count digits
	len_natom = len(str(natom))
	len_nbond = len(str(nbond))
	len_nangle = len(str(nangle))
	len_nobject = max([len_natom,len_nbond,len_nangle])
	len_nmolecule = len(str(int(max(molecules))))
	len_natomType = len(str(natomType))
	len_nbondType = len(str(nbondType))
	len_nangleType = len(str(nangleType))
	len_nobjectType = max([len_natomType,len_nbondType,len_nangleType])
	len_dbox3 = len(str(int(max(dbox3)/2)))

	### determine space for position data
	len_x = 1+len_dbox3
	if x_precision > 0:
		len_x += 1+x_precision

	### determine space for charge data
	if includeCharge:
		len_q = len(str(int(max(abs(charges)))))
		if min(charges) < 0:
			len_q += 1
		if q_precision > 0:
			len_q += 1+q_precision

	### determine space for extra data
	if includeExtra:
		len_e = [None]*nextra
		for i in range(nextra):
			len_e[i] = len(str(int(max(abs(extras[:,i])))))
			if min(extras[:,i]) < 0:
				len_e[i] += 1
			if e_precision[i] > 0:
				len_e[i] += 1+e_precision[i]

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
		f.write(f"\t{-dbox3[0]/2:>{len_x}.{x_precision}f} {dbox3[0]/2:>{len_x-1}.{x_precision}f} xlo xhi\n")
		f.write(f"\t{-dbox3[1]/2:>{len_x}.{x_precision}f} {dbox3[1]/2:>{len_x-1}.{x_precision}f} ylo yhi\n")
		f.write(f"\t{-dbox3[2]/2:>{len_x}.{x_precision}f} {dbox3[2]/2:>{len_x-1}.{x_precision}f} zlo zhi\n")

		f.write("\nMasses\n\n")
		for i in range(natomType):
			f.write(f"\t{i+1:<{len_natomType}} {masses[i]}\n")

		f.write("\nAtoms\n\n")
		for i in range(natom):
			f.write(f"\t{i+1:<{len_natom}}" + \
					f" {int(molecules[i]):<{len_nmolecule}}" + \
					f" {int(types[i]):<{len_natomType}} ")
			if includeCharge:
				f.write(f"{charges[i]:>{len_q}.{q_precision}f}") 
			f.write(f"{r[i,0]:>{len_x}.{x_precision}f} " + \
					f"{r[i,1]:>{len_x}.{x_precision}f} " + \
					f"{r[i,2]:>{len_x}.{x_precision}f}\n")

		if nbond:
			f.write("\nBonds\n\n")
			for i in range(nbond):
				f.write(f"\t{i+1:<{len_nbond}} " + \
						f"{int(bonds[i,0]):<{len_nbondType}} " + \
						f"{int(bonds[i,1]):<{len_natom}} " + \
						f"{int(bonds[i,2]):<{len_natom}}\n")

		if nangle:
			f.write("\nAngles\n\n")
			for i in range(nangle):
				f.write(f"\t{i+1:<{len_nangle}} " + \
						f"{int(angles[i,0]):<{len_nangleType}} " + \
						f"{int(angles[i,1]):<{len_natom}} " + \
						f"{int(angles[i,2]):<{len_natom}} " + \
						f"{int(angles[i,3]):<{len_natom}}\n")

		if includeExtra:
			f.write("\nExtras\n\n")
			for i in range(natom):
				f.write(f"\t{i+1:<{len_natom}}")
				for j in range(nextra):
					f.write(f" {extras[i][j]:>{len_e[j]}.{e_precision[j]}f}")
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
		elif len(cucumber) > len(dims):
			if not hushExtraFlag:
				print("Flag: pickle array contained more elements than expected, ignoring some elements.")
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
def magicPlot(pubReady=False, useTex=False, **kwargs):

	### additional keyword args
	font		= None		if 'font' not in kwargs else kwargs['font']
	size		= (8,6)		if 'size' not in kwargs else kwargs['size']
	shift_x		= 0			if 'shift_x' not in kwargs else kwargs['shift_x']
	shift_y		= 0			if 'shift_y' not in kwargs else kwargs['shift_y']
	
	### determine font size
	if not pubReady:
		fontsize = 14
	else:
		fontsize = 18

	### determine font
	if font is None:
		if not useTex:
			font = 'Helvetica'
		else:
			font = 'Times'

	### determine whether to set box
	setBox = False
	if size == (8,6):
		setBox = True

	### set default magic settings
	params = {
		'figure.figsize'		: size,
		'font.family'			: font,
		'text.usetex'			: useTex,
		'lines.linewidth'		: 1.5,
		'lines.markersize'		: 6,
		'lines.markeredgecolor'	: 'none',
		'errorbar.capsize'		: 3,
		'legend.fontsize'		: fontsize,
		'xtick.labelsize'		: fontsize,
		'ytick.labelsize'		: fontsize,
		'axes.labelsize'		: fontsize,
		'axes.titlesize'		: fontsize+2,
		'axes.axisbelow'		: True,
		'grid.color'			: (0.5, 0.5, 0.5, 0.3)
	}
	plt.rcParams.update(params)

	if setBox:
		params = {
			'figure.subplot.left'		: (0.125*8+shift_x)/size[0],
			'figure.subplot.right'		: (0.9*8+shift_x)/size[0],
			'figure.subplot.bottom'		: (0.1*6+shift_y)/size[1],
			'figure.subplot.top'		: (0.9*6+shift_y)/size[1]
		}
		plt.rcParams.update(params)


### set up figure
def initFig(figLabel='auto', Xlabel=None, Ylabel=None, Xlim=None, Ylim=None, title=None, ax=None, figLabelAuto="Figure"):

	### initialize figure
	if ax is not None:
		plt.sca(ax)
		if figLabel != 'auto' and figLabel != figLabelAuto:
			print("Warning: Unused figure label input.")
	else:
		if figLabel == 'auto':
			plt.figure(figLabelAuto)
		else:
			plt.figure(figLabel)

	### configure figure
	if Xlim is not None:
		plt.xlim(Xlim)
	if Ylim is not None:
		plt.ylim(Ylim)
	if Xlabel is not None:
		plt.xlabel(Xlabel)
	if Ylabel is not None:
		plt.ylabel(Ylabel)
	if title is not None:
		plt.title(title)


### plot a some nice points
def plotPoints(X, Y, figLabel='auto', Xlabel=None, Ylabel=None, Xlim=None, Ylim=None, title=None, **kwargs):
	
	### additional keyword args
	S				= None		if 'S' not in kwargs else kwargs['S']
	marker			= 'o'		if 'marker' not in kwargs else kwargs['marker']
	color			= 'black'	if 'color' not in kwargs else kwargs['color']
	edgecolor		= None		if 'edgecolor' not in kwargs else kwargs['edgecolor']
	edgewidth		= 0			if 'edgewidth' not in kwargs else kwargs['edgewidth']
	alpha			= None		if 'alpha' not in kwargs else kwargs['alpha']
	zorder			= None		if 'zorder' not in kwargs else kwargs['zorder']
	label			= None		if 'label' not in kwargs else kwargs['label']
	E				= None		if 'E' not in kwargs else kwargs['E']
	errcolor		= None		if 'errcolor' not in kwargs else kwargs['errcolor']
	errcapsize		= None		if 'errcapsize' not in kwargs else kwargs['errcapsize']
	errlinewidth	= None		if 'errlinewidth' not in kwargs else kwargs['errlinewidth']
	ax				= None		if 'ax' not in kwargs else kwargs['ax']

	### numpify data
	X = np.asarray(X, dtype=float)
	Y = np.asarray(Y, dtype=float)

	### adjust markersize for scatter
	if S is not None:
		S = np.asarray(S, dtype=float)
		S = S**2 

	### initialize figure
	ars.initFig(figLabel, Xlabel, Ylabel, Xlim, Ylim, title, ax, "Points")

	### plot points
	plt.scatter(X, Y, S, marker=marker, color=color, edgecolor=edgecolor, linewidths=edgewidth, alpha=alpha, zorder=zorder, label=label)

	### set auto errorbar color
	if isinstance(errcolor, str) and errcolor == 'auto':
		errcolor = color

	### plot errorbars
	if E is not None:
		plt.errorbar(X, Y, E, fmt='none', ecolor=errcolor, capsize=errcapsize, linewidth=errlinewidth, capthick=errlinewidth)


### plot a nice line
def plotLine(X, Y, figLabel='auto', Xlabel=None, Ylabel=None, Xlim=None, Ylim=None, title=None, **kwargs):

	### additional keyword args
	color			= None		if 'color' not in kwargs else kwargs['color']
	linestyle		= '-'		if 'linestyle' not in kwargs else kwargs['linestyle']
	linewidth		= None		if 'linewidth' not in kwargs else kwargs['linewidth']
	marker			= None		if 'marker' not in kwargs else kwargs['marker']
	markersize		= None		if 'markersize' not in kwargs else kwargs['markersize']
	markeredgewidth	= 'auto'	if 'markeredgewidth' not in kwargs else kwargs['markeredgewidth']
	alpha			= None		if 'alpha' not in kwargs else kwargs['alpha']
	zorder			= None		if 'zorder' not in kwargs else kwargs['zorder']
	label			= None		if 'label' not in kwargs else kwargs['label']
	E				= None		if 'E' not in kwargs else kwargs['E']
	errcolor		= 'auto'	if 'errcolor' not in kwargs else kwargs['errcolor']
	errcapsize		= None		if 'errcapsize' not in kwargs else kwargs['errcapsize']
	errlinewidth	= None		if 'errlinewidth' not in kwargs else kwargs['errlinewidth']
	shadeE			= False		if 'shadeE' not in kwargs else kwargs['shadeE']
	ax				= None		if 'ax' not in kwargs else kwargs['ax']

	### numpify data
	X = np.asarray(X, dtype=float)
	Y = np.asarray(Y, dtype=float)
	if E is not None:
		E = np.asarray(E, dtype=float)

	### process marker
	if isinstance(markeredgewidth, str) and markeredgewidth == 'auto':
		markeredgewidth = 0
		markeredgecolor = None
		markerfacecolor = color
	elif ars.isnumber(markeredgewidth):
		markeredgecolor = color
		markerfacecolor = 'white'
	else:
		print("Flag: Skipping line plot - markeredgewidth must be 'auto' or number.")
		return

	### initialize figure
	ars.initFig(figLabel, Xlabel, Ylabel, Xlim, Ylim, title, ax, "Line")

	### plot line
	line = plt.plot(X, Y, color=color, linestyle=linestyle, linewidth=linewidth, marker=marker, markersize=markersize, mew=markeredgewidth, mec=markeredgecolor, mfc=markerfacecolor, alpha=alpha, zorder=zorder,label=label)[0]
	color = to_rgb(line.get_color())

	### set auto errorbar color
	if isinstance(errcolor, str) and errcolor == 'auto':
		errcolor = color

	### plot errorbars
	if E is not None:
		if not shadeE:
			plt.errorbar(X, Y, E, fmt='none', ecolor=errcolor, capsize=errcapsize, elinewidth=errlinewidth, capthick=errlinewidth)
		else:
			plt.fill_between(X, Y-E, Y+E, color=errcolor, alpha=0.2, linewidth=0)


### plot distributions as points, violin, or box plots
def plotDists(As, figLabel='auto', Alabel=None, Alim=None, title=None, **kwargs):

	### additional keyword args
	X				= None		if 'X' not in kwargs else kwargs['X']
	Xlabel			= None		if 'Xlabel' not in kwargs else kwargs['Xlabel']
	Xlim			= None		if 'Xlim' not in kwargs else kwargs['Xlim']
	plotPoints		= 'auto'	if 'plotPoints' not in kwargs else kwargs['plotPoints']
	plotViolin		= False		if 'plotViolin' not in kwargs else kwargs['plotViolin']
	plotBox			= False		if 'plotBox' not in kwargs else kwargs['plotBox']
	boxInViolin		= False		if 'boxInViolin' not in kwargs else kwargs['boxInViolin']
	plotAvgs		= False		if 'plotAvgs' not in kwargs else kwargs['plotAvgs']
	plotMeds		= True		if 'plotMeds' not in kwargs else kwargs['plotMeds']
	color			= None		if 'color' not in kwargs else kwargs['color']
	edgecolor		= 'grey'	if 'edgecolor' not in kwargs else kwargs['edgecolor']
	alpha			= 0.4		if 'alpha' not in kwargs else kwargs['alpha']
	edgealpha		= 1			if 'edgealpha' not in kwargs else kwargs['edgealpha']
	pointalpha		= 0.1		if 'pointalpha' not in kwargs else kwargs['pointalpha']
	flieralpha		= 0.6		if 'flieralpha' not in kwargs else kwargs['flieralpha']
	label			= None		if 'label' not in kwargs else kwargs['label']
	ax				= None		if 'ax' not in kwargs else kwargs['ax']

	### ensure valid input
	if isinstance(plotPoints, str) and plotPoints == 'auto':
		plotPoints = True
		if plotViolin or plotBox:
			plotPoints = False
	if plotPoints + plotViolin + plotBox != 1:
		print("Flag: Skipping distributions plot - exactly one plot type (points, violin, box) should be true.")
		return
	if plotPoints and color is None:
		color = 'purple'

	### transform into list of vectors
	As = [ A for A in As ]
	avgs = [ np.mean(A) for A in As ]
	meds = [ np.median(A) for A in As ]

	### initialize figure
	ars.initFig(figLabel, Xlabel, Alabel, Xlim, Alim, title, ax, "Dists")

	### point plot
	if plotPoints:
		stds = [ np.std(A) for A in As ]
		lens = [ len(A) for A in As ]
		Xs = np.repeat(X, lens)
		ars.plotPoints(Xs, As, color='black', alpha=pointalpha, figLabel=figLabel)
		if plotAvgs:
			ars.plotPoints(X, avgs, S=12, E=stds, errcapsize=6, errlinewidth=2, errcolor=color, figLabel=figLabel)
		if plotMeds:
			ars.plotPoints(X, meds, S=12, figLabel=figLabel)

	### nice plot
	if plotViolin or plotBox:
		w = 0.5
		if X is not None:
			X_sorted = np.sort(X)
			w = min(X_sorted[1:]-X_sorted[:-1])/2

		### violin plot
		if plotViolin:
			vs = plt.violinplot(As, positions=X, widths=w, showextrema=False)
			for vb in vs['bodies']:
				vb.set_alpha(alpha)
				vb.set_edgecolor('none')
			vs = plt.violinplot(As, positions=X, widths=w, showextrema=False)
			for vb in vs['bodies']:
				vb.set_facecolor('none')
				vb.set_alpha(edgealpha)
				vb.set_edgecolor(edgecolor)

			### box inside violin
			if not boxInViolin:
				if plotAvgs:
					ars.plotPoints(X, avgs, color='black', figLabel=figLabel, zorder=3)
				if plotMeds:
					ars.plotPoints(X, meds, color='black', figLabel=figLabel, zorder=3)
			else:
				q1s, q3s = np.transpose([np.percentile(A, [25, 75]) for A in As])
				mins = np.array([a.min() for a in As])
				maxs = np.array([a.max() for a in As])
				ars.plotPoints(X, meds, color='white', S=8, figLabel=figLabel, zorder=3)
				plt.vlines(X, mins, maxs, color=edgecolor, alpha=edgealpha, linewidth=1)
				plt.vlines(X, q1s, q3s, color='black', linewidth=4)

		### box plot
		if plotBox:
			plt.boxplot(As, positions=X, widths=w, patch_artist=True, manage_ticks=False,
				boxprops=dict(facecolor=color, alpha=alpha, edgecolor='none'),
				medianprops=dict(color='none'), whiskerprops=dict(color='none'), capprops=dict(color='none'), flierprops=dict(color='none'))
			plt.boxplot(As, positions=X, widths=w, patch_artist=True, manage_ticks=False,
				medianprops=dict(color='black', linewidth=2),
				boxprops=dict(facecolor='none', edgecolor=edgecolor, alpha=edgealpha),
				whiskerprops=dict(color=edgecolor, alpha=edgealpha, linestyle='--'),
				capprops=dict(color=edgecolor, alpha=edgealpha),
				flierprops=dict(color=edgecolor, alpha=flieralpha))


### plot a nice histogram
def plotHist(A, figLabel='auto', Alabel=None, nbin='auto', Alim_bin='auto', Alim_plot='auto', title=None, **kwargs):

	### additional keyword args
	useDensity		= False		if 'useDensity' not in kwargs else kwargs['useDensity']
	Ylabel			= 'auto'	if 'Ylabel' not in kwargs else kwargs['Ylabel']
	Ylim			= 'auto'	if 'Ylim' not in kwargs else kwargs['Ylim']
	weights			= None		if 'weights' not in kwargs else kwargs['weights']
	assumeIID		= False		if 'assumeIID' not in kwargs else kwargs['assumeIID']
	plotBins		= True		if 'plotBins' not in kwargs else kwargs['plotBins']
	plotSteps		= False		if 'plotSteps' not in kwargs else kwargs['plotSteps']
	plotLine		= False		if 'plotLine' not in kwargs else kwargs['plotLine']
	plotGauss		= False		if 'plotGauss' not in kwargs else kwargs['plotGauss']
	plotNorm		= False		if 'plotNorm' not in kwargs else kwargs['plotNorm']
	plotLogNorm		= False		if 'plotLogNorm' not in kwargs else kwargs['plotLogNorm']
	color			= None		if 'color' not in kwargs else kwargs['color']
	edgecolor		= 'auto'	if 'edgecolor' not in kwargs else kwargs['edgecolor']
	alpha			= 0.6		if 'alpha' not in kwargs else kwargs['alpha']
	edgealpha		= 1			if 'edgealpha' not in kwargs else kwargs['edgealpha']
	label			= None		if 'label' not in kwargs else kwargs['label']
	gauss_label		= 'auto'	if 'gauss_label' not in kwargs else kwargs['gauss_label']
	gauss_color		= 'match'	if 'gauss_color' not in kwargs else kwargs['gauss_color']
	norm_label		= 'auto'	if 'norm_label' not in kwargs else kwargs['norm_label']
	norm_color		= 'match'	if 'norm_color' not in kwargs else kwargs['norm_color']
	logNorm_label	= 'auto'	if 'logNorm_label' not in kwargs else kwargs['logNorm_label']
	logNorm_color	= 'match'	if 'logNorm_color' not in kwargs else kwargs['logNorm_color']
	plotErrSR		= False		if 'plotErrSR' not in kwargs else kwargs['plotErrSR']
	plotErrBS		= False		if 'plotErrBS' not in kwargs else kwargs['plotErrBS']
	plotGaussErr	= False		if 'plotGaussErr' not in kwargs else kwargs['plotGaussErr']
	plotNormErr		= False		if 'plotNormErr' not in kwargs else kwargs['plotNormErr']
	plotLogNormErr	= False		if 'plotLogNormErr' not in kwargs else kwargs['plotLogNormErr']
	rng				= 'auto'	if 'rng' not in kwargs else kwargs['rng']
	sigma_CI		= 1			if 'sigma_CI' not in kwargs else kwargs['sigma_CI']
	errcolor		= 'auto'	if 'errcolor' not in kwargs else kwargs['errcolor']
	plotAvg			= False		if 'plotAvg' not in kwargs else kwargs['plotAvg']
	plotMed			= False		if 'plotMed' not in kwargs else kwargs['plotMed']
	plotStd			= False		if 'plotStd' not in kwargs else kwargs['plotStd']
	avg_label		= 'auto'	if 'avg_label' not in kwargs else kwargs['avg_label']
	med_label		= 'auto'	if 'med_label' not in kwargs else kwargs['med_label']
	std_label		= 'auto'	if 'std_label' not in kwargs else kwargs['std_label']
	avg_color		= 'red'		if 'avg_color' not in kwargs else kwargs['avg_color']
	med_color		= 'red'		if 'med_color' not in kwargs else kwargs['med_color']
	std_color		= 'red'		if 'std_color' not in kwargs else kwargs['std_color']
	avg_precision	= 2			if 'avg_precision' not in kwargs else kwargs['avg_precision']
	med_precision	= 2			if 'med_precision' not in kwargs else kwargs['med_precision']
	std_precision	= 2			if 'std_precision' not in kwargs else kwargs['std_precision']
	xtick_spacing	= None		if 'xtick_spacing' not in kwargs else kwargs['xtick_spacing']
	ytick_spacing	= None		if 'ytick_spacing' not in kwargs else kwargs['ytick_spacing']
	ax				= None		if 'ax' not in kwargs else kwargs['ax']
	hush			= True		if 'hush' not in kwargs else kwargs['hush']

	### clean data
	A = np.asarray(A, dtype=float)
	A = A[~np.isnan(A)]
	if weights is not None:
		weights = np.asarray(weights, dtype=float)
		weights = weights[~np.isnan(A)]
	N = len(A)

	### determine whether plotting raw data
	plotData = plotBins or plotSteps or plotLine

	### ensure valid input
	if not (plotBins or plotSteps or plotLine or plotGauss or plotNorm or plotLogNorm):
		print("Flag: Skipping histogram plot - at least one plot type (bins, steps, line, gauss, normal, log normal) must be true.")
		return
	if weights is not None and any(weights<0):
		print("Warning: Skipping histogram plot - weights must be non-negative.")
		return
	if sigma_CI <= 0:
		print("Flag: Skipping histogram plot - confidence interval sigma must be positive.")
		return
	if (plotErrSR or plotErrBS) and not plotData:
		print("Flag: Removing histogram error bars - at least one data plot (bins, steps, line) must be true to plot error bars.")
		plotErrSR, plotErrBS = False, False
	if plotLogNorm and any(A<=0):
		print("Flag: Removing histogram log normal fit - data must be positive.")
		plotLogNorm = False
	if plotGaussErr and not plotGauss:
		print("Flag: Removing histogram Gaussian KDE error bars - cannot plot error bars without plotting fit.")
		plotGaussErr = False
	if plotNormErr and not plotNorm:
		print("Flag: Removing histogram normal fit error bars - cannot plot error bars without plotting fit.")
		plotNormErr = False
	if plotLogNormErr and not plotLogNorm:
		print("Flag: Removing histogram log normal error bars - cannot plot error bars without plotting fit.")
		plotLogNormErr = False

	### interpret input
	if isinstance(nbin, str) and nbin == 'auto':
		nbin = ars.optbins(A, 50)
	elif not ars.isinteger(nbin):
		print("Flag: Skipping histogram plot - number of histogram bins must be either 'auto' or integer.")
		return
	if isinstance(Alim_bin, str) and Alim_bin == 'auto':
		Alim_bin = [ min(A), max(A) ]
		if Alim_bin[0] == Alim_bin[1]:
			print("Flag: Skipping histogram plot - all values are the same.")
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
	if isinstance(Ylabel, str) and Ylabel == 'auto':
		if useDensity:
			Ylabel = "Density"
		else:
			Ylabel = "Count"
	if isinstance(Ylim, str) and Ylim == 'auto':
		Ylim = [0,0]
	elif ars.isnumber(Ylim):
		Ylim = [0,Ylim]
	elif not ars.isarray(Ylim) or len(Ylim) != 2:
		print("Flag: Skipping histogram plot - axis limits must be either 'auto', number, or 2-element array.")
	if isinstance(edgecolor, str) and edgecolor == 'auto':
		edgecolor = 'black'
		if plotSteps or plotLine or plotGauss or plotNorm or plotLogNorm:
			edgecolor = None
	if isinstance(errcolor, str) and errcolor == 'auto':
		errcolor = edgecolor if edgecolor is not None else color
	if isinstance(rng, str) and rng == 'auto':
		rng = np.random

	### check for unused labels
	if not plotGauss:
		if not (gauss_label is None or gauss_label == 'auto'):
			print("Flag: Unused label input for Gaussian KDE.")
		gauss_label = None
	if not plotNorm:
		if not (norm_label is None or norm_label == 'auto'):
			print("Flag: Unused label input for normal fit.")
		norm_label = None
	if not plotLogNorm:
		if not (logNorm_label is None or logNorm_label == 'auto'):
			print("Flag: Unused label input for log normal fit.")
		logNorm_label = None
	if not plotAvg:
		if not (avg_label is None or avg_label == 'auto'):
			print("Flag: Unused label input for average line.")
		avg_label = None
	if not plotMed:
		if not (med_label is None or med_label == 'auto'):
			print("Flag: Unused label input for median line.")
		med_label = None
	if not plotStd:
		if not (std_label is None or std_label == 'auto'):
			print("Flag: Unused label input for standard deviation lines.")
		std_label = None

	### interpret fit labels
	if gauss_label == 'auto':
		if label is not None:
			gauss_label = None if plotData else 'match'
		else:
			gauss_label = "Gaussian KDE" if plotData else None
	if norm_label == 'auto':
		if label is not None:
			norm_label = None if plotData else 'match'
		else:
			norm_label = "Normal Fit" if plotData else None
	if logNorm_label == 'auto':
		if label is not None:
			logNorm_label = None if plotData else 'match'
		else:
			logNorm_label = "Log Normal Fit" if plotData else None

	### interpret line labels
	if avg_label == 'auto':
		avg_label = f"$\\mu$"
	elif avg_label is not None:
		avg_label = "$\\mu_{\\mathrm{" + f"{avg_label}" + "}}$"
	if med_label == 'auto':
		med_label = f"$M$"
	elif med_label is not None:
		med_label = "$M_{\\mathrm{" + f"{med_label}" + "}}$"
	if std_label == 'auto':
		std_label = f"$\\sigma$"
	elif std_label is not None:
		std_label = "$\\sigma_{\\mathrm{" + f"{std_label}" + "}}$"

	### determine whether plotting legend
	legend = False
	if label or gauss_label or norm_label or logNorm_label or avg_label or med_label or std_label:
		legend = True

	### calculate histogram
	heights, edges = np.histogram(A, nbin, weights=weights, range=Alim_bin)
	centers = edges[:len(edges)-1] + 1/2*(edges[1]-edges[0])
	width_bin = (Alim_bin[1]-Alim_bin[0])/nbin

	### determine how much of the data is plotted
	area_plot = sum(heights)*width_bin
	if weights is not None:
		area_full = sum(weights)*width_bin
	else:
		area_full = N*width_bin

	### determine density scaling
	scale = area_plot if useDensity else 1

	### calculate statistics
	if plotAvg or plotStd:
		avg = np.mean(A)
	if plotMed:
		med = np.median(A)
	if plotStd:
		std = np.std(A)

	### assume weighted data is uncorrelated
	if weights is not None:
		assumeIID = True

	### calculate number of independent data points
	if plotErrSR or plotErrBS or plotGaussErr or plotNormErr or plotLogNormErr:
		if assumeIID:
			tau_int = 1
		else:
			tau_int = 1 + 2*ars.calcCorrTime(A)
			if not hush and tau_int > 1:
				print(f"Using integrated correlation time estimate {tau_int:0.2f} for error bars.")

	### fit parameters
	npoint_fit = 100
	nbootstrap = 1000
	percentile_lower = norm.cdf(-sigma_CI)*100
	percentile_upper = norm.cdf(sigma_CI)*100

	### initialize label flag
	isDataLabeled = True if label is None else False

	### initialize figure
	ars.initFig(figLabel, Alabel, Ylabel, Alim_plot, None, title, ax, "Hist")

	### plot data as bins
	if plotBins:
		bars = plt.bar(centers, heights/scale, width_bin, color=color, alpha=alpha)
		plt.bar(centers, heights/scale, width_bin, facecolor='none', edgecolor=edgecolor, alpha=edgealpha)
		color = to_rgb(bars[0].get_facecolor())
		if not isDataLabeled:
			bars[0].set_label(label)
			isDataLabeled = True

	### plot data as steps
	if plotSteps:
		bars = plt.hist(A, nbin, weights=weights, range=Alim_bin, density=useDensity, color=color, linewidth=2, histtype='step')[2]
		color = to_rgb(bars[0].get_edgecolor())
		if not isDataLabeled:
			bars[0].set_label(label)
			isDataLabeled = True

	### plot data as line
	if plotLine:
		line = plt.plot(centers, heights/scale, color=color, linewidth=2)[0]
		color = to_rgb(line.get_color())
		if not isDataLabeled:
			line.set_label(label)
			isDataLabeled = True

	### square root error bars on data
	if plotErrSR:
		Y_err = np.sqrt(tau_int*heights)
		plt.errorbar(centers, heights/scale, Y_err/scale, fmt='none', linewidth=1, color=errcolor, alpha=alpha)

	### bootstrap error bars on data
	if plotErrBS:
		boot = np.zeros((nbootstrap, nbin))
		probs = weights / np.sum(weights) if weights is not None else None
		for b in range(nbootstrap):
			idxs = rng.choice(N, size=N, replace=True, p=probs)
			boot[b] = np.histogram(A[idxs], nbin, range=Alim_bin)[0]
		heights_lower = np.percentile(boot, percentile_lower, axis=0)
		heights_upper = np.percentile(boot, percentile_upper, axis=0)
		heights_err = np.vstack((heights-heights_lower, heights_upper-heights))
		heights_err *= np.sqrt(tau_int)
		plt.errorbar(centers, heights/scale, heights_err/scale, fmt='none', linewidth=1, color=errcolor, alpha=alpha)

	### gaussian kernel-density estimate
	if plotGauss:
		X = np.linspace(Alim_bin[0], Alim_bin[1], npoint_fit)
		Y = gaussian_kde(A, weights=weights)(X)*area_full
		curve = plt.plot(X, Y/scale, color=color, linewidth=2)[0]
		color = to_rgb(curve.get_color())
		if gauss_color != 'match':
			curve.set_color(gauss_color)
		if gauss_label == 'match':
			if not isDataLabeled:
				curve.set_label(label)
				isDataLabeled = True
		elif gauss_label is not None:
			curve.set_label(gauss_label)

		### gaussian KDE error
		if plotGaussErr:
			boot = np.zeros((nbootstrap, npoint_fit))
			probs = weights / np.sum(weights) if weights is not None else None
			for b in range(nbootstrap):
				idxs = rng.choice(N, size=N, replace=True, p=probs)
				boot[b] = gaussian_kde(A[idxs])(X)*area_full
			Y_lower = np.percentile(boot, percentile_lower, axis=0)
			Y_upper = np.percentile(boot, percentile_upper, axis=0)
			Y_lower = Y - (Y-Y_lower)*np.sqrt(tau_int)
			Y_upper = Y + (Y_upper-Y)*np.sqrt(tau_int)
			patch = plt.fill_between(X, Y_lower/scale, Y_upper/scale, color=color, alpha=0.2, linewidth=0)
			if gauss_color != 'match':
				patch.set_color(gauss_color)

	### normal fit
	if plotNorm:
		mu, sigma = ars.calcNormStats(A, weights)
		X = np.linspace(Alim_bin[0], Alim_bin[1], npoint_fit)
		Y = norm.pdf(X, loc=mu, scale=sigma)*area_full
		curve = plt.plot(X, Y/scale, color=color, linewidth=2)[0]
		color = to_rgb(curve.get_color())
		if norm_color != 'match':
			curve.set_color(norm_color)
		if norm_label == 'match':
			if not isDataLabeled:
				curve.set_label(label)
				isDataLabeled = True
		elif norm_label is not None:
			curve.set_label(norm_label)

		### normal fit error
		if plotNormErr:
			probs = weights / np.sum(weights) if weights is not None else None
			boot = np.zeros((nbootstrap, npoint_fit))
			for b in range(nbootstrap):
				idxs = rng.choice(N, size=N, replace=True, p=probs)
				mu, sigma = ars.calcNormStats(A[idxs])
				boot[b] = norm.pdf(X, loc=mu, scale=sigma)*area_full
			Y_lower = np.percentile(boot, percentile_lower, axis=0)
			Y_upper = np.percentile(boot, percentile_upper, axis=0)
			Y_lower = Y - (Y-Y_lower)*np.sqrt(tau_int)
			Y_upper = Y + (Y_upper-Y)*np.sqrt(tau_int)
			patch = plt.fill_between(X, Y_lower/scale, Y_upper/scale, color=color, alpha=0.2, linewidth=0)
			if norm_color != 'match':
				patch.set_color(norm_color)

	### log normal fit
	if plotLogNorm:
		logA = np.log(A)
		mu, sigma = ars.calcNormStats(logA, weights)
		X = np.linspace(Alim_bin[0], Alim_bin[1], npoint_fit)
		Y = lognorm.pdf(X, s=sigma, scale=np.exp(mu))*area_full
		curve = plt.plot(X, Y/scale, color=color, linewidth=2)[0]
		color = to_rgb(curve.get_color())
		if logNorm_color != 'match':
			curve.set_color(logNorm_color)
		if logNorm_label == 'match':
			if not isDataLabeled:
				curve.set_label(label)
				isDataLabeled = True
		elif logNorm_label is not None:
			curve.set_label(logNorm_label)

		### log normal fit error
		if plotLogNormErr:
			probs = weights / np.sum(weights) if weights is not None else None
			boot = np.zeros((nbootstrap, npoint_fit))
			for b in range(nbootstrap):
				idxs = rng.choice(N, size=N, replace=True, p=probs)
				mu, sigma = ars.calcNormStats(logA[idxs])
				boot[b] = lognorm.pdf(X, s=sigma, scale=np.exp(mu))*area_full
			Y_lower = np.percentile(boot, percentile_lower, axis=0)
			Y_upper = np.percentile(boot, percentile_upper, axis=0)
			Y_lower = Y - (Y-Y_lower)*np.sqrt(tau_int)
			Y_upper = Y + (Y_upper-Y)*np.sqrt(tau_int)
			patch = plt.fill_between(X, Y_lower/scale, Y_upper/scale, color=color, alpha=0.2, linewidth=0)
			if logNorm_color != 'match':
				patch.set_color(logNorm_color)

	### average line
	if plotAvg:
		line = plt.axvline(avg, linestyle='--', linewidth=2)
		if avg_color == 'match':
			line.set_color(color)
		else:
			line.set_color(avg_color)
		if avg_label is not None:
			line.set_label(f"{avg_label} = {avg:0.{avg_precision}f}")

	### median line
	if plotMed:
		line = plt.axvline(med, linestyle='-.', linewidth=2)
		if med_color == 'match':
			line.set_color(color)
		else:
			line.set_color(med_color)
		if med_label is not None:
			line.set_label(f"{med_label} = {med:0.{med_precision}f}")

	### standard deviation lines
	if plotStd:
		line = plt.axvline(avg+std, linestyle=':', linewidth=2)
		if std_color == 'match':
			line.set_color(color)
		else:
			line.set_color(std_color)
		line = plt.axvline(avg-std, linestyle=':', linewidth=2)
		if std_color == 'match':
			line.set_color(color)
		else:
			line.set_color(std_color)
		if std_label is not None:
			line.set_label(f"{std_label} = {std:0.{std_precision}f}")

	### set y-axis limits
	if Ylim is not None:
		plt.ylim(bottom=Ylim[0], auto=True)
		if Ylim[1] != 0:
			plt.ylim(top=Ylim[1])

	### set tick spacing
	if xtick_spacing is not None:
		plt.gca().xaxis.set_major_locator(plt.MultipleLocator(xtick_spacing))
	if ytick_spacing is not None:
		plt.gca().yaxis.set_major_locator(plt.MultipleLocator(ytick_spacing))

	### create legend
	if legend:
		plt.legend()


### shift trajectory, placing the given point at the center, optionally unwrapping molecules at boundary
def centerPointsMolecule(points, molecules, dbox3s, center=1, unwrap=True, report_every=1000):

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
	elif ars.isarray(dbox3s) and ars.isnumber(dbox3s[0]) and len(dbox3s) == 3:
		dbox3s = np.ones((nstep,3))*dbox3s
	elif not ars.isarray(dbox3s) or len(dbox3s) != nstep or not ars.isarray(dbox3s[0]) or len(dbox3s[0]) != 3:
		print("Error: Cannot center points - dbox3s must be number, nstep-element array, or nstep x 3 array.\n")
		sys.exit()
	if len(molecules) < npoint:
		print("Error: Cannot center points - molecules must be npoint-element array")
		sys.exit()
	elif len(molecules) > npoint:
		print("Warning: Molecules array has too many values, only using the first npoint values.")
		molecules = molecules[:npoint]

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
def alignPCs(r, indices='all', axis_ranking=[0,1,2], getPCs=False):

	### notes
	# indices gives the points from which to center, calculate PCs, and rotate.
	# axis_ranking gives the PC that each axis gets (in default, x-axis gets largest PC).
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
	PCs_axisRanked = PCs_decreasing[:,axis_ranking]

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


### calculate correlation time
def calcCorrTime(A, hush=False):
	A = np.asarray(A, dtype=float)
	if any(np.isnan(A)):
		acf = ars.calcAutocorrSafe(A)
	else:
		acf = ars.calcAutocorr(A)

	### Sokal window method
	M = 5
	tau = None
	tau_cumsum = np.cumsum(acf[1:])	
	for i, tau_est in enumerate(tau_cumsum):
		if i + 1 >= M * tau_est:
			tau = tau_est
			break

	### check for unconverged correlation
	if tau == None:
		print("Error: Correlation time estimate did not converge.")
		sys.exit()

	### check for uncorrelated data
	if tau < 1:
		tau = 0

	### check for poor estimate
	tau_int = 1+2*tau
	if not hush and len(A) < 50*tau_int:
		print("Warning: Correlation time estimate could be inaccurate.")
	
	### result
	return tau


### calculate autocorrelation function (fast but unintuitive)
def calcAutocorr(A):
	N = len(A)
	Ac = A - np.mean(A)
	fft_size = 2 ** int(np.ceil(np.log2(2 * N)))
	fft_data = np.fft.fft(Ac, n=fft_size)
	psd = fft_data * np.conj(fft_data)
	acv = np.fft.ifft(psd).real[:N]
	acv /= np.arange(N, 0, -1)
	acf = acv / acv[0]
	return acf


### calculate autocorrelation function (with safe handling of missing values)
def calcAutocorrSafe(A):
	A = np.asarray(A, dtype=float)
	valid = ~np.isnan(A)
	Ac = A - np.nanmean(A)
	acf = np.zeros(len(A))
	acf[0] = 1.0
	var = np.nansum(Ac[valid]**2)
	if var == 0:
		return acf
	for k in range(1, len(A)):
		v = valid[:-k] & valid[k:]
		n_pairs = np.sum(v)
		if n_pairs < 1:
			acf[k] = 0.0
			continue
		num = np.sum(Ac[:-k][v] * Ac[k:][v])
		acf[k] = num / var
	return acf


### calculate sem assuming independent measurements
def calcSEM(A):
	return np.std(A) / np.sqrt(len(A))


### check for overlap between a bead and a list of beads
def checkOverlap(r0, r_other, sigma, dbox3):
	return np.any(np.linalg.norm(ars.applyPBC(r_other-r0, dbox3),axis=1) < sigma)


### smooth evenly-spaced time series with moving average
def movAvgFilter(A, stride=1):
	if stride < 1:
		print("Flag: Skipping moving average, stride must be positive integer.")
		return A
	kernel = np.ones(stride)
	full = np.convolve(A, kernel, mode='full')
	counts = np.convolve(np.ones(len(A)), kernel, mode='full')
	center = (stride - 1) // 2
	full = full[center : center + len(A)]
	counts = counts[center : center + len(A)]
	return full / counts


### smooth evenly-spaced time series with Gaussian kernel
def gaussFilter(A, sigma):
	if sigma < 1:
		print("Flag: Skipping Gaussian filter, sigma must be positive integer.")
		return A
	return gaussian_filter1d(A, sigma)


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


### calculate weighted standard deviation
def calcNormStats(A, weights=None):
	if weights is None:
		return np.mean(A), np.std(A)
	else:
		sumw = np.sum(weights)
		mu = np.sum(weights*A)/sumw
		sigma = np.sqrt(np.sum(weights*(A-mu)**2)/sumw)
		return mu, sigma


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


### get softened version of color
def soften(color, alpha):
	rgb = np.array(to_rgb(color))
	rgb_soft = alpha * rgb + (1 - alpha)
	return tuple(rgb_soft)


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
def checkFileExist(file, name="the", required=True, requireData=False):
	if os.path.isfile(file):
		if not requireData or os.path.getsize(file):
			return True
		else:
			print(f"Error: {name} file has no content:")
			print(file + "\n")
			sys.exit()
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


### render array compactly
def compressArr(A):
	if not ars.isarray(A):
		return str(A)
	elif len(A) == 1:
		return str(A[0])
	elif len(A) == 2:
		return f"[{A[0]} {A[1]}]"
	elif max(A) == min(A):
		return f"[{A[0]} ... {A[0]}]"
	elif all(A[i]+1 == A[i+1] for i in range(len(A)-1)):
		return f"[{A[0]} ... {A[-1]}]"
	else:
		return str(np.asarray(A))


### clip and normalize between two values
def clipNorm(x, a, b):
	if b <= a:
		print("Error: Upper clip limit must be greater than lower clip limit.")
		sys.exit()
	return np.clip((x - a) / (b - a), 0, 1)


### test if variable is numeric (both float and integer count)
def isnumber(x):
	try:
		value = float(x)
		return True
	except:
		return False


### test if variable is an integer (both python int and numpy int count)
def isinteger(x):
	if isinstance(x, int) or isinstance(x, np.int64):
		return True
	return False


### check if variable is an array (both list and numpy array count)
def isarray(x, includeTuple=True):
	if isinstance(x, list) or isinstance(x, np.ndarray):
		return True
	elif includeTuple and isinstance(x, tuple):
		return True
	return False


