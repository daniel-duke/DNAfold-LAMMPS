import armament as ars
import utils
import numpy as np
import argparse
import random
import re
import os
import sys

## Description
# this script reads the output from a previous DNAfold simulation and writes
  # the files necessary for restarting the simulation.
# if adding staples, the restart geometry is used; otherwise, the binary restart
  # file is used.
# unlike most other scripts in this package, this script cannot read a copies file
  # and perform its operation on a batch of copied simulations; this is due to the
  # difficulty and unintuitiveness of matching simulations with random seeds, which
  # would neccesitate a new copies file that included associated random seeds.


################################################################################
### Parameters

def main():

	### get arguments
	parser = argparse.ArgumentParser()
	parser.add_argument('--copiesFile',	type=str, default=None,		help='name of copies file (first column - simulation folder names; second column - random seeds)')
	parser.add_argument('--simFold',	type=str, default=None,		help='name of simulation folder, used if no copies file, defaults to current folder')
	parser.add_argument('--nstep',		type=float, required=True,	help='number of simulation steps')
	parser.add_argument('--astapFile',	type=str, default=None,		help='if adding staples, path to add staple file')
	parser.add_argument('--rseed',		type=int, default=None,		help='if adding staples, random seed for initializing staple positions, only used if copies file does not contain random seeds')

	### parameters
	r12_eq = 2.72				# if adding staples, equilibrium bead separation
	sigma = 2.14				# if adding staples, bead Van der Waals radius

	### set arguments
	args = parser.parse_args()
	copiesFile = args.copiesFile
	simFold = args.simFold
	nstep = int(args.nstep)
	astapFile = args.astapFile
	rseed = args.rseed


################################################################################
### Heart

	### get simulation folders
	simFolds, nsim = utils.getSimFolds(copiesFile, simFold)

	### get random seeds
	if astapFile is not None:
		rseeds = utils.getRseeds(copiesFile, rseed, getRseedSeq=False)

	### loop over simulations
	for i in range(nsim):

		### edit input file
		lammpsFile = simFolds[i] + "lammps.in"
		nbondType = editInput(lammpsFile, nstep, astapFile)

		### add staples
		if astapFile is not None:

			### read geometry file
			geoFile = simFolds[i] + "restart_geometry.out"
			r, molecules, types, bonds, angles, extras, dbox = ars.readGeo(geoFile, extraLabel="extras", getDbox=True)

			### create random number generator
			rng = np.random.default_rng(rseeds[i])

			### add staples
			nstrand = max(molecules)
			is_add_strand = readAstap(astapFile, nstrand)
			r, types = addStap(r, molecules, types, is_add_strand, r12_eq, sigma, dbox, rng)
			bonds = updateBondTypes(bonds, types)

			### write geometry file
			outGeoFile = simFolds[i] + "restart_geometry.in"
			ars.writeGeo(outGeoFile, dbox, r, molecules, types, bonds, angles, natomType=3, nbondType=nbondType, nangleType=2, extras=extras, x_precision=4, e_precision=0)


################################################################################
### File Handlers

### read old lammps file and write 
def editInput(lammpsFile, nstep, astapFile):

	### read old lammps file
	ars.checkFileExist(lammpsFile)
	with open(lammpsFile,'r') as f:
		content_in = f.readlines()

	### initialize
	content_out = []
	nbondType = 0
	T = None
	i = 0

	### loop over input content lines
	while i < len(content_in):

		### add line to edited content by default
		content_out.append(content_in[i])

		### set how to read geometry
		if content_in[i].startswith("## Geometry"):

			### if adding stales, use geometry
			if astapFile is not None:
				content_out.append("fix extras      all property/atom i_size i_hyb_status i_is_crossover ghost yes\n")
				content_out.append("read_data       restart_geometry.in fix extras NULL Extras &\n")
				content_out.append("                extra/bond/per/atom 10 &\n")
				content_out.append("                extra/angle/per/atom 10 &\n")
				content_out.append("                extra/special/per/atom 100\n")

			### otherwise, use binary
			else:
				content_out.append("read_restart    restart_binary2.out\n")
				content_out.append("fix extras      all property/atom i_size i_hyb_status i_is_crossover ghost yes\n")
			
			### skip the appropriate number of lines
			if content_in[i+2].startswith("read_data"):
				i += 5
			elif content_in[i+1].startswith("read_restart"):
				i += 2

		### count bond types
		elif content_in[i].startswith("bond_coeff"):
			bondType = int(content_in[i].split()[1])
			nbondType = max(bondType,nbondType)

		### get temperature
		elif content_in[i].startswith("variable"):
			line = content_in[i].split()
			if line[1] == "T":
				if line[3].startswith("ramp"):
					content_out.pop()
					T = float(line[3].split("(")[1].split(")")[0].split(",")[1])
					content_out.append(f"variable        T equal {T:0.2f}")
				else:
					T = float(line[3])

		### remove scaffold relaxation
		elif content_in[i].startswith("## Relaxation"):
			content_out.pop()
			i += 7

		### modify dumps to append to older files
		if content_in[i].startswith("dump"):

			### angles
			if content_in[i].split()[0] == "dump" and content_in[i].split()[1] == "A":
				if not content_in[i+1].startswith("dump_modify"):
					content_out.append("dump_modify     A append yes\n")

			### bonds
			if content_in[i].split()[0] == "dump" and content_in[i].split()[1] == "B":
				if not content_in[i+1].startswith("dump_modify"):
					content_out.append("dump_modify     B append yes\n")

			### hybridization status and trajectory
			if content_in[i].startswith("dump_modify"):
				if content_in[i].endswith("id"):
					content_in[i] = content_in[i] + " append yes"

		### run a single step before dumps
		elif content_in[i].startswith("## Output"):
			if not content_in[i+1].startswith("run"):
				content_out.append("run             1\n")

		### adjust thermostat
		elif content_in[i].startswith("fix"):
			if content_in[i].split()[1] == "tstat":
				line = content_out.pop()
				line = re.sub(r'(langevin\s+)\S+(\s+)\S+', rf'\g<1>{T}\g<2>{T}', line)
				content_out.append(line)

		### adjust run time
		elif content_in[i].startswith("timestep"):
			content_out.append(f"run             {int(nstep-1)}\n")
			i += 1

		### remove scaffold relaxation
		elif content_in[i].startswith("## Hold"):
			content_out.pop()
			i += 3

		### next line
		i += 1

	### write edited lammps file
	with open(lammpsFile,'w') as f:
		f.writelines(content_out)

	### result
	return nbondType


### read add staple file
def readAstap(astapFile, nstrand):
	is_add_strand = [ False for i in range(nstrand) ]

	### read add staples file
	ars.checkFileExist(astapFile, "add staples")
	with open(astapFile, 'r') as f:
		content = f.readlines()
	content = ars.cleanFileContent(content)
	add_strands = [ int(line) for line in content ]
	for si in range(len(add_strands)):
		is_add_strand[add_strands[si]-1] = True

	### return strand addition status
	return is_add_strand


################################################################################
### Calculation Managers

### edit positions and types for adding staples
def addStap(r, strands, types, is_add_strand, r12_eq, sigma, dbox, rng):
	print("Initializing positions...")

	### parameters
	max_nfail_strand = 20
	max_nfail_bead = 20
	nbead = sum(strands>0)
	n_scaf = sum(strands==1)
	is_active = types!=3

	### initializations
	nbead_placed = n_scaf
	nbead_locked = n_scaf
	nstrand_locked = 1
	nstrand_placed = 0

	### loop over beads
	nfail_strand = 0
	while nbead_placed < nbead:
		bi = nbead_placed

		### skip strands that don't need adding
		if not is_add_strand[strands[bi]-1] or is_active[bi]:

			### warning if trying to add active strand
			if is_add_strand[strands[bi]-1] and is_active[bi]:
				print("Flag: Skipping the addition of an already active staple.")

			### updates
			nbead_placed += sum(strands==nstrand_locked+1)
			nbead_locked += sum(strands==nstrand_locked+1)
			nstrand_locked += 1
			continue

		### attempt to place bead
		nfail_bead = 0
		while True:

			### position linked to previous bead
			if strands[bi] == strands[bi-1]:
				r_propose = ars.applyPBC(r[bi-1] + r12_eq*ars.unitVector(ars.randUnitVec(rng)), dbox)

			### random position for new strand
			else:
				r_propose = ars.randPos(dbox, rng)

			### evaluate position, break loop if no overlap
			if not ars.checkOverlap(r_propose,r[:bi],sigma,dbox):
				break

			### if loop not broken update bead fail count
			nfail_bead += 1

			### break bead loop if too much failure
			if nfail_bead == max_nfail_bead:
				break

		### set position if all went well
		if nfail_bead < max_nfail_bead:
			r[bi] = r_propose
			nbead_placed += 1
			types[bi] = 2

			### update locked strands if end of strand
			if bi+1 == nbead or strands[bi] < strands[bi+1]:
				nbead_locked += sum(strands==nstrand_locked+1)
				nstrand_locked += 1
				nstrand_placed += 1
				nfail_strand = 0

		### reset strand if too much failure
		else:
			nfail_strand += 1
			nbead_placed = nbead_locked

			### give up if too many strand failures
			if nfail_strand == max_nfail_strand:
				print("Error: Could not place beads, try again with larger box.")
				sys.exit()

	### return positions
	print(f"Placed {nstrand_placed} staples...")
	return r, types


### activate bonds based on bead types
def updateBondTypes(bonds, types):
	nbond = len(bonds)
	for i in range(nbond):
		if types[bonds[i,1]-1] == 2 and types[bonds[i,2]-1] == 2:
			bonds[i,0] = 1
	return bonds


### run the script
if __name__ == "__main__":
	main()
	print()

