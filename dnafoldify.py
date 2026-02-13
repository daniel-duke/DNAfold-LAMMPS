import armament as ars
import argparse
from dataclasses import dataclass
import math
import sys
import json
import copy

## Description
# this script reads a caDNAno file, makes the structure DNAfold compatible, 
  # and writes a new caDNAno file.

## Fundamental Assumptions
# if both sides of a crossover have complements and the crossover is aligned,
  # the crossover is on-lattice, and thus any shift to one end of the crossover
  # must also shift the other end.
# if either side of a crossover has no complement or the crossover is misaligned,
  # the crossover is off-lattice, and thus the ends shift independently.
# scafLoops and stapLoops are relics of old code, and this if they contain
  # any values, they are removed and a warning is printed.


################################################################################
### Parameters

@dataclass
class parameters:
	cadFile: str
	cleanOnly: bool = False
	keepScafLoop: bool = False
	keepStapLoop: bool = False
	avoidAligningEnds: bool = False
	avoidHalfBeads: bool = False
	debug: bool = False
	nshift: int = 0
	optimize: bool = False

### start
def main():

	### get arguments
	parser = argparse.ArgumentParser()
	parser.add_argument('--cadFile',			type=str, required=True, 	help='name of caDNAno file')
	parser.add_argument('--debug',				action='store_true',		help='whether to print debugging output')
	parser.add_argument('--cleanOnly',			action='store_true',		help='whether to only check compatability and clean up skips and loops')
	parser.add_argument('--keepScafLoop',		action='store_true',		help='whether to keep scafLoop entries')
	parser.add_argument('--keepStapLoop',		action='store_true',		help='whether to keep stapLoop entries')
	parser.add_argument('--avoidAligningEnds',	action='store_true',		help='whether to avoid aligning two complementary but unstacked ends')
	parser.add_argument('--avoidHalfBeads',		action='store_true',		help='whether to use half beads')
	parser.add_argument('--nshift',				type=int, default=0,		help='stop at Nth shift and print debug info (0 = disabled)')
	parser.add_argument('--optimize',			action='store_true',		help='use global optimization instead of greedy shifting')

	### set arguments
	args = parser.parse_args()
	p = parameters(
		cadFile = args.cadFile,
		cleanOnly = args.cleanOnly,
		keepScafLoop = args.keepScafLoop,
		keepStapLoop = args.keepStapLoop,
		avoidAligningEnds = args.avoidAligningEnds,
		avoidHalfBeads = args.avoidHalfBeads,
		nshift = args.nshift,
		debug = args.debug,
		optimize = args.optimize)


################################################################################
### Heart

	### read the caDNAno file
	j, scaffold, staples, colors_scaffold, colors_staples, skips, loops, nnt_vstrand = parseCaDNAno(p)
	p.nnt_vstrand = nnt_vstrand

	### check compatability and clean up skips and loops
	p.nnt_bead = 4 if not p.avoidHalfBeads else 8
	scaffold, staples, colors_scaffold, colors_staples, loops = preprocess(scaffold, staples, colors_scaffold, colors_staples, skips, loops, p)
	if p.debug: print()

	### shift features to abide by the proper number of nucleotides per bead
	if not p.cleanOnly:
		if p.optimize:
			scaffold, staples, colors_scaffold, colors_staples = DNAfoldifyOpt(scaffold, staples, colors_scaffold, colors_staples, p, j, loops)
		else:
			scaffold, staples, colors_scaffold, colors_staples = DNAfoldify(scaffold, staples, colors_scaffold, colors_staples, p, j, loops)

	### write edited caDNAno file
	writeCaDNAno(j, scaffold, staples, colors_scaffold, colors_staples, loops, p)


################################################################################
### File Handlers

### extract necessary info from caDNAno file
def parseCaDNAno(p):
	print("Parsing caDNAno file...")
	
	### load caDNAno file
	ars.checkFileExist(p.cadFile,'caDNAno')
	with open(p.cadFile, 'r') as f:
		json_string = f.read()
	j = json.loads(json_string)

	### initialize
	scaffold = []
	staples = []
	skips = []
	loops = []
	colors_scaffold = None
	colors_staples = []
	found5pEndScaf = False
	nnt_vstrand = None

	### loop over virtual strands
	for el1 in j["vstrands"]:

		### get virtual strand index
		vi = el1["num"]

		### loop over the elements of the virtual strand
		for el2_key, el2 in el1.items():
			
			### read scaffold side of virtual strand
			if el2_key == "scaf":

				### get vstrand length
				if nnt_vstrand is None:
					nnt_vstrand = len(el2)
				
				### loop over nucleotides
				for ni_vstrand, neighbors in enumerate(el2):
					
					### store virtual strand index and nucleotide index for current nucleotide and its neighbors
					nt = [vi, int(ni_vstrand)]
					for s in neighbors:
						nt.append(int(s))
					scaffold.append(nt)

					### check for multiple scaffolds
					dir_3p = getDir3pScaf(nt[0])
					if isEnd(nt,-dir_3p,dir_3p):
						if not found5pEndScaf:
							found5pEndScaf = True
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

			### read skips
			elif el2_key == "skip":

				### loop over nucleotides
				for ni_vstrand, skip in enumerate(el2):
					skips.append([vi, ni_vstrand, skip])

			### read loops
			elif el2_key == "loop":

				### loop over nucleotides
				for ni_vstrand, loop in enumerate(el2):
					loops.append([vi, ni_vstrand, loop])

			### check for the mysterious scafLoop
			elif el2_key == "scafLoop":
				if len(el2) != 0 and not p.allowScafLoop:
					print("Warning: scafLoop detected, removing.\n")
					j["vstrands"][el2]["scafLoop"] = []

			###  check for the mysterious stapLoop
			elif el2_key == "stapLoop":
				if len(el2) != 0 and not p.allowStapLoop:
					print("Warning: stapLoop detected, removing.\n")
					j["vstrands"][el2]["stapLoop"] = []

			### read scaffold colors
			elif el2_key == "scaf_colors":

				### check if color defined
				if len(el2) > 0:

					### check for multiple scaffolds
					if colors_scaffold is not None:
						print("Error: Multiple scaffold colors detected.\n")
						sys.exit()

					### set scaffold color
					cID = [vi, el2[0][0], el2[0][1]]
					colors_scaffold = [cID]

			### read staple colors
			elif el2_key == "stap_colors":

				### set staple colors
				for ci in range(len(el2)):
					cID = [vi, el2[ci][0], el2[ci][1]]
					colors_staples.append(cID)

	### check if scaffold 5p end found
	if not found5pEndScaf:
		print("Error: No break found in scaffold.\n")
		sys.exit()

	### check if scaffold 5p end found
	if colors_scaffold is None:
		print("Error: No scaffold color found.\n")
		sys.exit()

	### results
	return j, scaffold, staples, colors_scaffold, colors_staples, skips, loops, nnt_vstrand


### write edited caDNAno file
def writeCaDNAno(j, scaffold, staples, colors_scaffold, colors_staples, loops, p, suffix="_edit"):
	print("Writing caDNAno file...")

	### initialize edited json
	j_edit = copy.deepcopy(j)

	### change name
	cadEditFile = p.cadFile[:-5] + suffix + p.cadFile[-5:]
	j_edit["name"] = cadEditFile

	### loop over virtual strands
	for vi in range(len(j["vstrands"])):

		### write scaffold
		for ni in range(len(scaffold)):
			if scaffold[ni][0] == j["vstrands"][vi]["num"]:
				ni_vstrand = scaffold[ni][1]
				j_edit["vstrands"][vi]["scaf"][ni_vstrand] = scaffold[ni][2:]

		### write staples
		for ni in range(len(staples)):
			if staples[ni][0] == j["vstrands"][vi]["num"]:
				ni_vstrand = staples[ni][1]
				j_edit["vstrands"][vi]["stap"][ni_vstrand] = staples[ni][2:]

		### reset colors
		j_edit["vstrands"][vi]["scaf_colors"] = []
		j_edit["vstrands"][vi]["stap_colors"] = []

		### write skips (all zero)
		for ni_vstrand in range(len(j["vstrands"][vi]["skip"])):
			j_edit["vstrands"][vi]["skip"][ni_vstrand] = 0

		### write loops
		for ni in range(len(loops)):
			if loops[ni][0] == j["vstrands"][vi]["num"]:
				ni_vstrand = loops[ni][1]
				j_edit["vstrands"][vi]["loop"][ni_vstrand] = 0
				if loops[ni][2] != 0:
					print(f"Warning: Removing loop @ vstrand {loops[ni][0]}, nucleotide {loops[ni][1]}")

		for ni_vstrand in range(len(j["vstrands"][vi]["skip"])):
			j_edit["vstrands"][vi]["skip"][ni_vstrand] = 0

	### add scaffold color
	cID = colors_scaffold[0]
	for vi in range(len(j["vstrands"])):
		if j["vstrands"][vi]["num"] == cID[0]:
			j_edit["vstrands"][vi]["scaf_colors"].append([cID[1],cID[2]])

	### add staple colors
	for cID in colors_staples:
		for vi in range(len(j["vstrands"])):
			if j["vstrands"][vi]["num"] == cID[0]:
				j_edit["vstrands"][vi]["stap_colors"].append([cID[1],cID[2]])

	### write caDNAno file
	with open(cadEditFile, 'w') as f:
		json.dump(j_edit,f,separators=(',',':'))


################################################################################
### Preprocessing

def preprocess(scaffold, staples, colors_scaffold, colors_staples, skips, loops, p):
	print("Cleaning up skips, loops, and bridges...")

	### check for high skip frequency
	for ni in range(len(skips)-7):
		if scaffold[ni+7][0] == scaffold[ni][0]:
			if sum(1 for s in skips[ni:ni+8] if s[2] != 0) > 1:
				print(f"Error: Detected skips too close together (must be at least 8 nucleotides apart).\n")
				sys.exit()

	### fix select skip scenarios
	scaffold, staples, colors_scaffold, colors_staples = fixSkipsCase1(scaffold, staples, colors_scaffold, colors_staples, skips, p)
	scaffold, staples, colors_scaffold, colors_staples = fixSkipsCase2(scaffold, staples, colors_scaffold, colors_staples, skips, p)
	scaffold, staples = fixSkipsCase3(scaffold, staples, skips, p)
	scaffold, staples = fixSkipsCase4(scaffold, staples, skips, p)

	### round loops
	for ni in range(len(loops)):
		loops[ni][2] = round(loops[ni][2]/p.nnt_bead)*p.nnt_bead

	### take care of bridges
	scaffold, staples = fixBridges(scaffold, staples, 0, getDir3pScaf(0), p)
	staples, scaffold = fixBridges(staples, scaffold, 0, getDir3pStap(0), p)

	### results
	return scaffold, staples, colors_scaffold, colors_staples, loops


### case 1: skipped nucleotide that creates blunt end when removed
def fixSkipsCase1(scaffold, staples, colors_scaffold, colors_staples, skips, p):
	for ni in range(len(scaffold)):
		if skips[ni][2] != 0:

			### check for ssDNA skip
			nts_ss, nts_hole, dir_3p_ss = isDNAss(scaffold, staples, ni)
			if dir_3p_ss == 0:
				continue
			
			### set moving strand
			nts = copy.deepcopy(nts_ss)
			ntCs = copy.deepcopy(nts_hole)
			dir_3p = dir_3p_ss

			### check skip strand for end
			if isEnd(nts[ni],1,dir_3p):
				dir_head = 1
			elif isEnd(nts[ni],-1,dir_3p):
				dir_head = -1
			else:
				continue

			### check hole strand for correct topology
			if isEnd(ntCs[ni-dir_head],dir_head,-dir_3p) and isDirectConn(nts[ni],-dir_head,dir_3p):

				### debug output
				if p.debug:
					print("Fixing case 1 skip.")

				### apply fix
				col_head, col_tail = getCols(dir_head, dir_3p)
				nts[ni][col_tail+0] = -1
				nts[ni][col_tail+1] = -1
				nts[ni-dir_head][col_head+0] = -1
				nts[ni-dir_head][col_head+1] = -1

				### apply changes
				if dir_3p == getDir3pScaf(scaffold[ni][0]):
					colors_scaffold = updateColors(scaffold[ni], colors_scaffold, -dir_head, dir_3p)
					scaffold = nts
				else:
					colors_staples = updateColors(staples[ni], colors_staples, -dir_head, dir_3p)
					staples = nts

	### result
	return scaffold, staples, colors_scaffold, colors_staples


### case 2: skipped nucleotide that creates nick when removed
def fixSkipsCase2(scaffold, staples, colors_scaffold, colors_staples, skips, p):
	for ni in range(len(scaffold)):
		if skips[ni][2] != 0:

			### check for ssDNA skip
			nts_ss, nts_hole, dir_3p_ss = isDNAss(scaffold, staples, ni)
			if dir_3p_ss == 0:
				continue

			### set moving strand
			nts = copy.deepcopy(nts_hole)
			ntCs = copy.deepcopy(nts_ss)
			dir_3p = -dir_3p_ss

			### avoid similar but different topologies
			if isCrossover(nts[ni-1],1,dir_3p) and getDntConn(nts[ni-1],1,dir_3p) == 1:
				continue
			if isCrossover(nts[ni+1],-1,dir_3p) and getDntConn(nts[ni+1],-1,dir_3p) == -1:
				continue
			if (isCrossover(nts[ni-1],1,dir_3p) and isCrossover(nts[ni+1],-1,dir_3p) and 
				getDntConn(nts[ni-1],1,dir_3p) == 0 and getDntConn(nts[ni+1],-1,dir_3p) == 0):
				continue

			### check hole strand for for correct topology
			if isEnd(nts[ni-1],1,dir_3p) and isEnd(nts[ni+1],-1,dir_3p):
				dir_head = 1
			elif isEnd(nts[ni-1],1,dir_3p) and isCrossover(nts[ni+1],-1,dir_3p):
				dir_head = 1
			elif isCrossover(nts[ni-1],1,dir_3p) and isEnd(nts[ni+1],-1,dir_3p):
				dir_head = -1
			else:
				continue
				
			### check skip strand for direct connections
			if isDirectConn(ntCs[ni],1,-dir_3p) and isDirectConn(ntCs[ni],-1,-dir_3p):

				### debug output
				if p.debug:
					print("Fixing case 2 skip.")

				### apply fix
				col_head, col_tail = getCols(dir_head, dir_3p)
				nts[ni-dir_head][col_head+0] = nts[ni][0]
				nts[ni-dir_head][col_head+1] = nts[ni][1]
				nts[ni][col_tail+0] = nts[ni-dir_head][0]
				nts[ni][col_tail+1] = nts[ni-dir_head][1]

				### apply changes
				if dir_3p == getDir3pScaf(scaffold[ni][0]):
					colors_scaffold = updateColors(scaffold[ni-dir_head], colors_scaffold, dir_head, dir_3p)
					scaffold = nts
				else:
					colors_staples = updateColors(staples[ni-dir_head], colors_staples, dir_head, dir_3p)
					staples = nts

	### result
	return scaffold, staples, colors_scaffold, colors_staples


### case 3: skipped nucleotide that creates aligned crossover when removed
def fixSkipsCase3(scaffold, staples, skips, p):
	for ni in range(len(scaffold)):
		if skips[ni][2] != 0:

			### check for ssDNA skip
			nts_ss, nts_hole, dir_3p_ss = isDNAss(scaffold, staples, ni)
			if dir_3p_ss == 0:
				continue

			### set moving strand
			nts = copy.deepcopy(nts_hole)
			ntCs = copy.deepcopy(nts_ss)
			dir_3p = -dir_3p_ss

			### check hole strand for crossover misaligned by 1 nucleotide
			if isCrossover(nts[ni-1],1,dir_3p) and getDntConn(nts[ni-1],1,dir_3p) == 1:
				dir_head = 1
			elif isCrossover(nts[ni+1],-1,dir_3p) and getDntConn(nts[ni+1],-1,dir_3p) == -1:
				dir_head = -1
			else:
				continue
				
			### check hole strand for direct connections
			if isDirectConn(ntCs[ni],1,-dir_3p) and isDirectConn(ntCs[ni],-1,-dir_3p):

				### debug output
				if p.debug:
					print("Fixing case 3 skip.")

				### apply fix
				col_head, col_tail = getCols(dir_head, dir_3p)
				nt_conn = nts[ni-dir_head][col_head:col_head+2]
				ni_conn = findNucleotide(nt_conn, nts)
				nts[ni-dir_head][col_head+0] = nts[ni][0]
				nts[ni-dir_head][col_head+1] = nts[ni][1]
				nts[ni][col_tail+0] = nts[ni-dir_head][0]
				nts[ni][col_tail+1] = nts[ni-dir_head][1]
				nts[ni][col_head+0] = nt_conn[0]
				nts[ni][col_head+1] = nt_conn[1]
				nts[ni_conn][col_tail+0] = nts[ni][0]
				nts[ni_conn][col_tail+1] = nts[ni][1]

				### apply changes
				if dir_3p == getDir3pScaf(scaffold[ni][0]):
					scaffold = nts
				else:
					staples = nts

	### result
	return scaffold, staples


### case 4: skipped pair of nucleotides that creates aligned double crossover when removed
def fixSkipsCase4(scaffold, staples, skips, p):
	for ni in range(len(scaffold)):
		if skips[ni][2] != 0:

			### check for ssDNA skip
			nts_ss, nts_hole, dir_3p_ss = isDNAss(scaffold, staples, ni)
			if dir_3p_ss == 0:
				continue

			### set moving strand
			nts = copy.deepcopy(nts_hole)
			ntCs = copy.deepcopy(nts_ss)
			dir_3p = -dir_3p_ss

			### check hole strand for correct topology
			if (isCrossover(nts[ni-1],1,dir_3p) and isCrossover(nts[ni+1],-1,dir_3p) and
				getDntConn(nts[ni-1],1,dir_3p) == 0 and getDntConn(nts[ni+1],-1,dir_3p) == 0 and
				nts[ni-1][getCol(1,dir_3p)] == nts[ni+1][getCol(-1,dir_3p)]):

				### check other side of crossovers for skip
				nt_other = [ nts[ni-1][getCol(1,dir_3p)], nts[ni][1]]
				ni_other = findNucleotide(nt_other, nts)
				if skips[ni_other] != 0:

					### check skip strands for direct connections
					if (isDirectConn(ntCs[ni],1,-dir_3p) and isDirectConn(ntCs[ni],-1,-dir_3p) and
						isDirectConn(ntCs[ni_other],1,dir_3p) and isDirectConn(ntCs[ni_other],-1,dir_3p)):

						### debug output
						if p.debug:
							print("Fixing case 4 skip.")

						### apply fix
						dir_head = 1
						col_head, col_tail = getCols(dir_head, dir_3p)
						nts[ni-dir_head][col_head+0] = nts[ni][0]
						nts[ni-dir_head][col_head+1] = nts[ni][1]
						nts[ni][col_tail+0] = nts[ni-dir_head][0]
						nts[ni][col_tail+1] = nts[ni-dir_head][1]
						nts[ni][col_head+0] = nts[ni_other][0]
						nts[ni][col_head+1] = nts[ni_other][1]
						nts[ni_other][col_tail+0] = nts[ni][0]
						nts[ni_other][col_tail+1] = nts[ni][1]
						nts[ni_other][col_head+0] = nts[ni_other-dir_head][0]
						nts[ni_other][col_head+1] = nts[ni_other-dir_head][1]
						nts[ni_other-dir_head][col_tail+0] = nts[ni_other][0]
						nts[ni_other-dir_head][col_tail+1] = nts[ni_other][1]

						### apply changes
						if dir_3p == getDir3pScaf(scaffold[ni][0]):
							scaffold = nts
						else:
							staples = nts

	### result
	return scaffold, staples


### check for incompatible bridges and unite ssDNA bridges
def fixBridges(nts, ntCs, vstrand_ref, dir_3p_ref, p):

	### loop over nucleotides
	for ni in range(len(nts)):
		dir_3p = getDir3pRef(nts[ni][0], vstrand_ref, dir_3p_ref)

		### check first bridge end
		if isNucleotideBridge(nts[ni], dir_3p):

			### get bridge metadata
			dir_head = getDirHead(nts[ni], dir_3p)
			col_head = getCol(dir_head, dir_3p)
			nt_conn = nts[ni][col_head:col_head+2]
			ni_conn = findNucleotide(nt_conn, nts)

			### check if bridge end is shiftable and compatible
			if not isBridgeEndShiftable(ntCs, ni, dir_head, dir_3p):
				continue

			### check if connected bridge end is shiftable and compatible
			if not isBridgeEndShiftable(ntCs, ni_conn, -dir_head, dir_3p):
				continue

			### try extension of first bridge end (contraction of second)
			cost_ext, nts_ext, ntCs_ext = shiftBridge(nts, ntCs, ni, dir_3p, p)

			### try contraction of first bridge end (extension of second)
			cost_con, nts_con, ntCs_con = shiftBridge(nts, ntCs, ni_conn, dir_3p, p)

			### check for invalid solution
			if cost_ext == math.inf and cost_con == math.inf:
				print(f"Error: Could not find suitable shift location for bridge @ vstrand {nts[ni][0]}, nucleotide {nts[ni][1]}\n")
				sys.exit()

			### chose extension
			if cost_ext < cost_con:
				nts = nts_ext
				ntCs = ntCs_ext

			### choose contraction
			elif cost_con < cost_ext:
				nts = nts_con
				ntCs = ntCs_con

			### chose extension
			elif dir_head == 1:
				nts = nts_ext
				ntCs = ntCs_ext

			### choose contraction
			else:
				nts = nts_con
				ntCs = ntCs_con

	### result
	return nts, ntCs


### determine whether bridge end is shiftable, given complementary strand
def isBridgeEndShiftable(ntCs, ni, dir_head, dir_3p):

	### bridge end complement does not exist: shiftable, if compatible
	if not isNucleotide(ntCs[ni]):

		### search for complementary strand
		while True:
			ni -= 1

			### complementary strand ends with end or crossover: shiftable
			if isEnd(ntCs[ni], dir_head, -dir_3p) or isCrossover(ntCs[ni], dir_head, -dir_3p):
				return True

			### complementary strand ends with bridge: incompatible
			if isBridge(ntCs[ni], dir_head, -dir_3p):
				print(f"Error: Mismatched bridge ends @ vstrand {ntCs[ni][0]}, nucleotide {ntCs[ni][1]}\n")
				sys.exit()		

	### bridge end complement has head-direction end or crossover: shiftable
	if isEnd(ntCs[ni], dir_head, -dir_3p) or isCrossover(ntCs[ni], dir_head, -dir_3p):
		return True

	### bridge end complement has head direction bridge: non-shiftable
	if isBridge(ntCs[ni], dir_head, -dir_3p):
		return False

	### search along complementary strand
	while True:
		ni += 1

		### complementary strand ends with end or crossover: non-shiftable
		if isEnd(ntCs[ni], dir_head, -dir_3p) or isCrossover(ntCs[ni], dir_head, -dir_3p):
			return False

		### complementary strand ends with bridge: incompatible
		if isBridge(ntCs[ni], dir_head, -dir_3p):
			print(f"Error: Mismatched bridge ends @ vstrand {ntCs[ni][0]}, nucleotide {ntCs[ni][1]}\n")
			sys.exit()


### attempt to unite bridge by extending the given end
def shiftBridge(nts, ntCs, ni_ext, dir_3p, p):

	### get head/shift direction
	dir_shift = getDirHead(nts[ni_ext], dir_3p)

	### get connected nucleotide
	col_withShift, col_antiShift = getCols(dir_shift, dir_3p)
	nt_con = nts[ni_ext][col_withShift:col_withShift+2]
	ni_con = findNucleotide(nt_con, nts)

	### initialize
	nts = copy.deepcopy(nts)
	ntCs = copy.deepcopy(ntCs)
	cost = 0	

	### loop over single-spot shifts
	while True:

		### check if contracting end has complement
		if isNucleotide(ntCs[ni_con]):
			return cost, nts, ntCs

		### check if extending end has room to extend
		if isNucleotide(nts[ni_ext+dir_shift]) or isNucleotide(ntCs[ni_ext+dir_shift]) or not isSameVstrand(ni_ext, ni_ext+dir_shift, p):
			return math.inf, None, None

		### shift
		nts[ni_ext][col_withShift+0] = nts[ni_ext+dir_shift][0]
		nts[ni_ext][col_withShift+1] = nts[ni_ext+dir_shift][1]
		nts[ni_ext+dir_shift][col_antiShift+0] = nts[ni_ext][0]
		nts[ni_ext+dir_shift][col_antiShift+1] = nts[ni_ext][1]
		nts[ni_ext+dir_shift][col_withShift+0] = nts[ni_con+dir_shift][0]
		nts[ni_ext+dir_shift][col_withShift+1] = nts[ni_con+dir_shift][1]
		nts[ni_con][col_antiShift+0] = -1
		nts[ni_con][col_antiShift+1] = -1
		nts[ni_con][col_withShift+0] = -1
		nts[ni_con][col_withShift+1] = -1
		nts[ni_con+dir_shift][col_antiShift+0] = nts[ni_ext+dir_shift][0]
		nts[ni_con+dir_shift][col_antiShift+1] = nts[ni_ext+dir_shift][1]

		### update bridge ends
		ni_ext += dir_shift
		ni_con += dir_shift

		### decrease cost if extension introduces new legal spot for complement
		if isFeatureLegal(ni_ext, dir_shift, p):
			cost -= 1

		### increase cost if contraction removes legal spot for complement
		if isFeatureLegal(ni_con-dir_shift, -dir_shift, p):
			cost += 1

		### check if contracted end has head-direction end
		if isEnd(nts[ni_con], dir_shift, dir_3p):

			### shift
			nts[ni_ext][col_withShift+0] = nts[ni_ext+dir_shift][0]
			nts[ni_ext][col_withShift+1] = nts[ni_ext+dir_shift][1]
			nts[ni_ext+dir_shift][col_antiShift+0] = nts[ni_ext][0]
			nts[ni_ext+dir_shift][col_antiShift+1] = nts[ni_ext][1]
			nts[ni_ext+dir_shift][col_withShift+0] = -1
			nts[ni_ext+dir_shift][col_withShift+1] = -1
			nts[ni_con][col_antiShift+0] = -1
			nts[ni_con][col_antiShift+1] = -1
			nts[ni_con][col_withShift+0] = -1
			nts[ni_con][col_withShift+1] = -1

			### check for dangling complement
			if isNucleotide(ntCs[ni_con]):
				print(f"Warning: Breaking single-nucleotide complementary connection to accomodate bridge @ vstrand {nts[ni_con][0]}, nucleotide {nts[ni_con][1]}\n")

			### finished
			return -math.inf, nts, ntCs

		### check if contracted nucleotide has head-direction crossover
		elif isCrossover(nts[ni_con], dir_shift, dir_3p):
			nt_conn = nts[ni][col_withShift:col_withShift+2]
			ni_conn = findNucleotide(nt_conn, nts)

			### shift
			nts[ni_ext][col_withShift+0] = nts[ni_ext+dir_shift][0]
			nts[ni_ext][col_withShift+1] = nts[ni_ext+dir_shift][1]
			nts[ni_ext+dir_shift][col_antiShift+0] = nts[ni_ext][0]
			nts[ni_ext+dir_shift][col_antiShift+1] = nts[ni_ext][1]
			nts[ni_ext+dir_shift][col_withShift+0] = nts[ni_conn][0]
			nts[ni_ext+dir_shift][col_withShift+1] = nts[ni_conn][1]
			nts[ni_con][col_antiShift+0] = -1
			nts[ni_con][col_antiShift+1] = -1
			nts[ni_con][col_withShift+0] = -1
			nts[ni_con][col_withShift+1] = -1

			### update crossover nucleotide
			dir_3p_conn = getDir3pRef(nts[ni_conn][0], nts[ni_ext], dir_3p)
			dir_head_conn = getDirHead(nts[ni_conn], dir_3p_conn)
			col_head_conn = getCol(dir_head_conn, dir_3p_conn)
			nts[ni_conn][col_head_conn+0] = nts[ni_ext+dir_shift][0]
			nts[ni_conn][col_head_conn+1] = nts[ni_ext+dir_shift][1]

			### check for dangling complement
			if isNucleotide(ntCs[ni_con]):
				print(f"Warning: Breaking single-nucleotide complementary connection to accomodate bridge @ vstrand {nts[ni_con][0]}, nucleotide {nts[ni_con][1]}\n")

			### finished
			return -math.inf, nts, ntCs

		### check if contracted nucleotide has head-direction bridge
		elif isBridge(nts[ni_con], dir_shift, dir_3p):
			nt_conn = nts[ni_con][col_withShift:col_withShift+2]
			ni_conn = findNucleotide(nt_conn, nts)

			### shift
			nts[ni_ext][col_withShift+0] = nts[ni_ext+dir_shift][0]
			nts[ni_ext][col_withShift+1] = nts[ni_ext+dir_shift][1]
			nts[ni_ext+dir_shift][col_antiShift+0] = nts[ni_ext][0]
			nts[ni_ext+dir_shift][col_antiShift+1] = nts[ni_ext][1]
			nts[ni_ext+dir_shift][col_withShift+0] = nts[ni_conn][0]
			nts[ni_ext+dir_shift][col_withShift+1] = nts[ni_conn][1]
			nts[ni_conn][col_antiShift+0] = nts[ni_ext+dir_shift][0]
			nts[ni_conn][col_antiShift+1] = nts[ni_ext+dir_shift][1]
			nts[ni_con][col_antiShift+0] = -1
			nts[ni_con][col_antiShift+1] = -1
			nts[ni_con][col_withShift+0] = -1
			nts[ni_con][col_withShift+1] = -1

			### check if new connected bridge end is non-shiftable
			if not isBridgeEndShiftable(ntCs, ni_conn, -dir_shift, dir_3p):
				return -math.inf, nts, ntCs

			### update bridge ends
			ni_ext +=1
			ni_con = ni_conn

			### check for dangling complement
			if isNucleotide(ntCs[ni_con]):
				print(f"Warning: Breaking single-nucleotide complementary connection to accomodate bridge @ vstrand {nts[ni_con][0]}, nucleotide {nts[ni_con][1]}\n")


################################################################################
### Global Optimization

### enumerate all features (crossovers, ends, bridges) on both strands, legal and illegal
### one feature per nucleotide (caDNAno guarantees at most one feature side per nucleotide)
def enumerateAllFeatures(scaffold, staples, p):
	features = []

	### scaffold features
	for ni in range(len(scaffold)):
		if not isNucleotide(scaffold[ni]):
			continue
		dir_3p = getDir3pScaf(scaffold[ni][0])
		if isDirectConn(scaffold[ni], 1, dir_3p) and isDirectConn(scaffold[ni], -1, dir_3p):
			continue
		if isNucleotideCrossover(scaffold[ni], dir_3p):
			is_legal = not isIllegalCrossover(scaffold[ni], dir_3p, p)
			features.append({'ni': ni, 'strand': 'scaffold', 'dir_3p': dir_3p,
				'type': 'crossover', 'is_legal': is_legal})
		elif isNucleotideEnd(scaffold[ni], dir_3p):
			is_legal = not isIllegalEnd(scaffold[ni], dir_3p, p)
			features.append({'ni': ni, 'strand': 'scaffold', 'dir_3p': dir_3p,
				'type': 'end', 'is_legal': is_legal})
		elif isNucleotideBridge(scaffold[ni], dir_3p):
			is_legal = not isIllegalBridge(scaffold[ni], dir_3p, p)
			features.append({'ni': ni, 'strand': 'scaffold', 'dir_3p': dir_3p,
				'type': 'bridge', 'is_legal': is_legal})

	### staple features
	for ni in range(len(staples)):
		if not isNucleotide(staples[ni]):
			continue
		dir_3p = getDir3pStap(staples[ni][0])
		if isDirectConn(staples[ni], 1, dir_3p) and isDirectConn(staples[ni], -1, dir_3p):
			continue
		if isNucleotideCrossover(staples[ni], dir_3p):
			is_legal = not isIllegalCrossover(staples[ni], dir_3p, p)
			features.append({'ni': ni, 'strand': 'staple', 'dir_3p': dir_3p,
				'type': 'crossover', 'is_legal': is_legal})
		elif isNucleotideEnd(staples[ni], dir_3p):
			is_legal = not isIllegalEnd(staples[ni], dir_3p, p)
			features.append({'ni': ni, 'strand': 'staple', 'dir_3p': dir_3p,
				'type': 'end', 'is_legal': is_legal})
		elif isNucleotideBridge(staples[ni], dir_3p):
			is_legal = not isIllegalBridge(staples[ni], dir_3p, p)
			features.append({'ni': ni, 'strand': 'staple', 'dir_3p': dir_3p,
				'type': 'bridge', 'is_legal': is_legal})

	return features


### build core groups for all features, deduplicate
def buildAllCoreGroups(scaffold, staples, features, p):
	grouped = set()		# (strand, ni) tuples to track grouped nucleotides
	groups = []

	for feat in features:
		ni = feat['ni']
		if (feat['strand'], ni) in grouped:
			continue

		### determine primary and complementary strands
		if feat['strand'] == 'scaffold':
			nts, ntCs = scaffold, staples
			vstrand_ref = scaffold[ni][0]
			dir_3p_ref = feat['dir_3p']
			comp_strand = 'staple'
		else:
			nts, ntCs = staples, scaffold
			vstrand_ref = staples[ni][0]
			dir_3p_ref = feat['dir_3p']
			comp_strand = 'scaffold'

		### build core group
		nis_core, niCs_core = buildGroupCore(nts, ntCs, ni, vstrand_ref, dir_3p_ref, p)

		### check if any feature in this group is illegal
		has_illegal = False
		for ni_c in nis_core:
			dir_3p = getDir3pRef(nts[ni_c][0], vstrand_ref, dir_3p_ref)
			if not isNucleotideLegal(nts[ni_c], dir_3p, p):
				has_illegal = True
				break
		if not has_illegal:
			for ni_c in niCs_core:
				dir_3p = getDir3pRef(ntCs[ni_c][0], vstrand_ref, -dir_3p_ref)
				if not isNucleotideLegal(ntCs[ni_c], dir_3p, p):
					has_illegal = True
					break

		### mark all core nucleotides as grouped with strand tags
		for ni_c in nis_core:
			grouped.add((feat['strand'], ni_c))
		for ni_c in niCs_core:
			grouped.add((comp_strand, ni_c))

		### store group
		groups.append({
			'nis_core': nis_core,
			'niCs_core': niCs_core,
			'ni_rep': ni,
			'vstrand_ref': vstrand_ref,
			'dir_3p_ref': dir_3p_ref,
			'strand': feat['strand'],
			'has_illegal': has_illegal
		})

	return groups


### compute candidate placements for a single core group
def computeCandidates(nts, ntCs, colors, colorCs, group, p):
	ni_rep = group['ni_rep']
	vstrand_ref = group['vstrand_ref']
	dir_3p_ref = group['dir_3p_ref']
	dir_3p = getDir3pRef(nts[ni_rep][0], vstrand_ref, dir_3p_ref)

	candidates = []

	### if the group is already legal, add "stay put" candidate
	if not group['has_illegal']:
		candidates.append({
			'dir_shift': 0,
			'nnt_shift': 0,
			'cost': 0,
			'swept_nis': set(),
			'swept_niCs': set(),
			'feasible': True,
			'ni_rep_after': ni_rep,
			'swapped': False
		})

	### check if this nucleotide has a feature (needed for getDirHead)
	has_feature = (isNucleotideCrossover(nts[ni_rep], dir_3p) or
				   isNucleotideEnd(nts[ni_rep], dir_3p) or
				   isNucleotideBridge(nts[ni_rep], dir_3p))

	### if feature is on complement side, swap strands for the computation
	swapped = False
	if not has_feature:
		dir_3p_c = getDir3pRef(ntCs[ni_rep][0], vstrand_ref, -dir_3p_ref)
		has_feature_c = (isNucleotideCrossover(ntCs[ni_rep], dir_3p_c) or
						 isNucleotideEnd(ntCs[ni_rep], dir_3p_c) or
						 isNucleotideBridge(ntCs[ni_rep], dir_3p_c))
		if has_feature_c:
			### swap: complement becomes primary for this computation
			nts, ntCs = ntCs, nts
			colors, colorCs = colorCs, colors
			dir_3p_ref = -dir_3p_ref
			dir_3p = dir_3p_c
			swapped = True
		else:
			return candidates

	dir_head = getDirHead(nts[ni_rep], dir_3p)

	### try each shift direction
	for dir_shift in [dir_head, -dir_head]:
		nts_copy = copy.deepcopy(nts)
		ntCs_copy = copy.deepcopy(ntCs)
		colors_copy = copy.deepcopy(colors)
		colorCs_copy = copy.deepcopy(colorCs)

		ni_curr = ni_rep
		nnt_shift = 0
		feasible = True

		### shift until legal
		max_shifts = 2 * p.nnt_bead
		while nnt_shift < max_shifts:
			### build full group for this shift
			success, nis_full, niCs_full = buildGroupFull(
				nts_copy, ntCs_copy, ni_curr, dir_shift, vstrand_ref, dir_3p_ref, p)
			if not success:
				feasible = False
				break

			### shift
			nts_copy, colors_copy = shiftGroup(nts_copy, colors_copy, nis_full, dir_shift, vstrand_ref, dir_3p_ref)
			ntCs_copy, colorCs_copy = shiftGroup(ntCs_copy, colorCs_copy, niCs_full, dir_shift, vstrand_ref, -dir_3p_ref)

			ni_curr += dir_shift
			nnt_shift += 1

			### check if legal now
			dir_3p_curr = getDir3pRef(nts_copy[ni_curr][0], vstrand_ref, dir_3p_ref)
			if isNucleotideLegal(nts_copy[ni_curr], dir_3p_curr, p):
				break

		if nnt_shift >= max_shifts:
			feasible = False

		### compute swept region: all positions between original and target for each core nucleotide
		swept_nis = set()
		swept_niCs = set()
		if feasible and nnt_shift > 0:
			for ni_c in group['nis_core']:
				for d in range(1, nnt_shift + 1):
					swept_nis.add(ni_c + d * dir_shift)
			for ni_c in group['niCs_core']:
				for d in range(1, nnt_shift + 1):
					swept_niCs.add(ni_c + d * dir_shift)

		### compute cost: shift distance
		cost = nnt_shift

		candidates.append({
			'dir_shift': dir_shift,
			'nnt_shift': nnt_shift,
			'cost': cost,
			'swept_nis': swept_nis,
			'swept_niCs': swept_niCs,
			'feasible': feasible,
			'ni_rep_after': ni_curr if feasible else None,
			'swapped': swapped
		})

	return candidates


### convert group-relative sets to absolute (scaffold, staple) sets
def getAbsoluteSets(group, cand):
	if group['strand'] == 'scaffold':
		scaf_core, stap_core = group['nis_core'], group['niCs_core']
		scaf_swept, stap_swept = cand['swept_nis'], cand['swept_niCs']
	else:
		scaf_core, stap_core = group['niCs_core'], group['nis_core']
		scaf_swept, stap_swept = cand['swept_niCs'], cand['swept_nis']
	### when swapped, swept sets are flipped relative to group strand
	if cand['swapped']:
		scaf_swept, stap_swept = stap_swept, scaf_swept
	return scaf_core, stap_core, scaf_swept, stap_swept


### build conflict graph between core groups
def buildConflictGraph(groups, all_candidates, p):
	n = len(groups)
	edges = {}

	### for each pair of groups, check if they could conflict
	for i in range(n):
		for j in range(i+1, n):
			gi = groups[i]
			gj = groups[j]

			### quick pre-filter: must share a vstrand on the same strand to conflict
			### get absolute scaffold/staple vstrand sets for each group
			scaf_vs_i = set(ni // p.nnt_vstrand for ni in (gi['nis_core'] if gi['strand'] == 'scaffold' else gi['niCs_core']))
			stap_vs_i = set(ni // p.nnt_vstrand for ni in (gi['niCs_core'] if gi['strand'] == 'scaffold' else gi['nis_core']))
			scaf_vs_j = set(ni // p.nnt_vstrand for ni in (gj['nis_core'] if gj['strand'] == 'scaffold' else gj['niCs_core']))
			stap_vs_j = set(ni // p.nnt_vstrand for ni in (gj['niCs_core'] if gj['strand'] == 'scaffold' else gj['nis_core']))

			### if no shared vstrands on the same strand, skip
			if not (scaf_vs_i & scaf_vs_j) and not (stap_vs_i & stap_vs_j):
				continue

			### distance pre-filter: closest same-strand nucleotides must be within 3*nnt_bead
			### use absolute scaffold/staple sets
			scaf_nis_i = gi['nis_core'] if gi['strand'] == 'scaffold' else gi['niCs_core']
			stap_nis_i = gi['niCs_core'] if gi['strand'] == 'scaffold' else gi['nis_core']
			scaf_nis_j = gj['nis_core'] if gj['strand'] == 'scaffold' else gj['niCs_core']
			stap_nis_j = gj['niCs_core'] if gj['strand'] == 'scaffold' else gj['nis_core']

			min_dist = math.inf
			for ni_i in scaf_nis_i:
				for ni_j in scaf_nis_j:
					if ni_i // p.nnt_vstrand == ni_j // p.nnt_vstrand:
						min_dist = min(min_dist, abs(ni_i - ni_j))
			for ni_i in stap_nis_i:
				for ni_j in stap_nis_j:
					if ni_i // p.nnt_vstrand == ni_j // p.nnt_vstrand:
						min_dist = min(min_dist, abs(ni_i - ni_j))
			if min_dist > 3 * p.nnt_bead:
				continue

			### check candidate-level compatibility
			cands_i = all_candidates[i]
			cands_j = all_candidates[j]
			compat = {}
			has_incompatible = False

			for ci, cand_i in enumerate(cands_i):
				for cj, cand_j in enumerate(cands_j):
					### both must be feasible
					if not cand_i['feasible'] or not cand_j['feasible']:
						compat[(ci, cj)] = False
						has_incompatible = True
						continue

					### get absolute scaffold/staple sets for each candidate
					scaf_core_i, stap_core_i, scaf_swept_i, stap_swept_i = getAbsoluteSets(gi, cand_i)
					scaf_core_j, stap_core_j, scaf_swept_j, stap_swept_j = getAbsoluteSets(gj, cand_j)

					shift_i = cand_i['nnt_shift'] * cand_i['dir_shift']
					shift_j = cand_j['nnt_shift'] * cand_j['dir_shift']

					scaf_shifted_i = set(ni + shift_i for ni in scaf_core_i)
					stap_shifted_i = set(ni + shift_i for ni in stap_core_i)
					scaf_shifted_j = set(ni + shift_j for ni in scaf_core_j)
					stap_shifted_j = set(ni + shift_j for ni in stap_core_j)

					### group i's swept region overlaps group j's core (original or shifted) — per strand
					conflict_ij = (bool(scaf_swept_i & scaf_core_j) or bool(scaf_swept_i & scaf_shifted_j) or
								   bool(stap_swept_i & stap_core_j) or bool(stap_swept_i & stap_shifted_j))

					### group j's swept region overlaps group i's core (original or shifted) — per strand
					conflict_ji = (bool(scaf_swept_j & scaf_core_i) or bool(scaf_swept_j & scaf_shifted_i) or
								   bool(stap_swept_j & stap_core_i) or bool(stap_swept_j & stap_shifted_i))

					### core positions overlap after both shifts — per strand
					conflict_cores = (bool(scaf_shifted_i & scaf_shifted_j) or
									  bool(stap_shifted_i & stap_shifted_j))

					if conflict_ij or conflict_ji or conflict_cores:
						compat[(ci, cj)] = False
						has_incompatible = True
					else:
						compat[(ci, cj)] = True

			if has_incompatible:
				edges[(i, j)] = compat

	return edges


### find connected components in the conflict graph
def findComponents(n_groups, edges):
	adj = {i: set() for i in range(n_groups)}
	for (i, j) in edges:
		adj[i].add(j)
		adj[j].add(i)

	visited = set()
	components = []

	for node in range(n_groups):
		if node in visited:
			continue
		### BFS
		component = []
		queue = [node]
		visited.add(node)
		while queue:
			curr = queue.pop(0)
			component.append(curr)
			for neighbor in adj[curr]:
				if neighbor not in visited:
					visited.add(neighbor)
					queue.append(neighbor)
		components.append(component)

	return components


### solve a single connected component to find optimal candidate assignment
def solveComponent(component, all_candidates, edges):
	### singleton: just pick cheapest feasible candidate
	if len(component) == 1:
		idx = component[0]
		best_cost = math.inf
		best_ci = None
		for ci, cand in enumerate(all_candidates[idx]):
			if cand['feasible'] and cand['cost'] < best_cost:
				best_cost = cand['cost']
				best_ci = ci
		return {idx: best_ci} if best_ci is not None else {}

	### general solver: brute-force over all candidate combinations
	### for small components this is fast (max ~3^6 = 729 combinations)
	### build list of (group_idx, [candidate_indices])
	group_cands = []
	for idx in component:
		feasible_cis = [ci for ci, c in enumerate(all_candidates[idx]) if c['feasible']]
		group_cands.append((idx, feasible_cis))

	### check if any group has no feasible candidates
	for idx, cis in group_cands:
		if not cis:
			return {}	# infeasible component

	### enumerate all combinations
	best_assignment = None
	best_cost = math.inf

	def solve_recursive(pos, assignment, cost_so_far):
		nonlocal best_assignment, best_cost

		### pruning
		if cost_so_far >= best_cost:
			return

		### base case: all groups assigned
		if pos == len(group_cands):
			if cost_so_far < best_cost:
				best_cost = cost_so_far
				best_assignment = dict(assignment)
			return

		idx, cis = group_cands[pos]

		### try each candidate for this group
		for ci in cis:
			### check compatibility with all previously assigned groups
			compatible = True
			for prev_pos in range(pos):
				prev_idx = group_cands[prev_pos][0]
				prev_ci = assignment[prev_idx]

				### check edge between idx and prev_idx
				edge_key = (min(idx, prev_idx), max(idx, prev_idx))
				if edge_key in edges:
					compat = edges[edge_key]
					if idx < prev_idx:
						pair_key = (ci, prev_ci)
					else:
						pair_key = (prev_ci, ci)
					if not compat.get(pair_key, True):
						compatible = False
						break

			if compatible:
				assignment[idx] = ci
				cost_so_far_new = cost_so_far + all_candidates[idx][ci]['cost']
				solve_recursive(pos + 1, assignment, cost_so_far_new)
				del assignment[idx]

	solve_recursive(0, {}, 0)
	return best_assignment if best_assignment is not None else {}


### apply all pre-computed placements
def applyAllPlacements(scaffold, staples, colors_scaffold, colors_staples, groups, all_candidates, assignment, p):

	### sort placements: apply rightward shifts from right to left, leftward shifts from left to right
	### this prevents earlier shifts from displacing nucleotides needed by later shifts
	sorted_assignments = []
	for idx, ci in assignment.items():
		cand = all_candidates[idx][ci]
		if cand['nnt_shift'] == 0:
			continue
		sorted_assignments.append((idx, ci, groups[idx]['ni_rep'], cand['dir_shift']))

	### rightward shifts (dir_shift > 0) should be applied from right to left (descending ni)
	### leftward shifts (dir_shift < 0) should be applied from left to right (ascending ni)
	sorted_assignments.sort(key=lambda x: -x[3] * x[2])

	for idx, ci, _, _ in sorted_assignments:
		cand = all_candidates[idx][ci]
		group = groups[idx]

		### determine primary and complementary strand arrays
		if group['strand'] == 'scaffold':
			nts, ntCs = scaffold, staples
			colors, colorCs = colors_scaffold, colors_staples
		else:
			nts, ntCs = staples, scaffold
			colors, colorCs = colors_staples, colors_scaffold

		vstrand_ref = group['vstrand_ref']
		dir_3p_ref = group['dir_3p_ref']
		dir_shift = cand['dir_shift']

		### if candidate was computed with swapped strands, swap here too
		if cand.get('swapped', False):
			nts, ntCs = ntCs, nts
			colors, colorCs = colorCs, colors
			dir_3p_ref = -dir_3p_ref

		### use fixCore to apply the shift (adapts to live array state)
		result = fixCore(nts, ntCs, colors, colorCs, group['ni_rep'],
			dir_shift, vstrand_ref, dir_3p_ref, p)
		if result is False:
			print(f"Warning: fixCore failed for group at ni={group['ni_rep']}")
		else:
			success, nnt_shift, nts, ntCs, colors, colorCs, displacements, displacementCs = result

		### swap back if we swapped
		if cand.get('swapped', False):
			nts, ntCs = ntCs, nts
			colors, colorCs = colorCs, colors

		### write back to scaffold/staples
		if group['strand'] == 'scaffold':
			scaffold, staples = nts, ntCs
			colors_scaffold, colors_staples = colors, colorCs
		else:
			staples, scaffold = nts, ntCs
			colors_staples, colors_scaffold = colors, colorCs

	return scaffold, staples, colors_scaffold, colors_staples


### global optimization orchestrator
def DNAfoldifyOpt(scaffold, staples, colors_scaffold, colors_staples, p, j=None, loops=None):

	### Phase 1: enumerate all features
	print("Global optimization: enumerating features...")
	features = enumerateAllFeatures(scaffold, staples, p)
	n_illegal = sum(1 for f in features if not f['is_legal'])
	n_total = len(features)
	if p.debug:
		print(f"  Found {n_total} features ({n_illegal} illegal)")

	### Phase 2: build and deduplicate core groups
	print("Global optimization: building core groups...")
	groups = buildAllCoreGroups(scaffold, staples, features, p)
	n_groups = len(groups)
	n_illegal_groups = sum(1 for g in groups if g['has_illegal'])
	if p.debug:
		print(f"  Found {n_groups} core groups ({n_illegal_groups} with illegal features)")

	### Phase 3: compute candidates for each group
	print("Global optimization: computing candidates...")
	all_candidates = []
	for group in groups:
		if group['strand'] == 'scaffold':
			nts, ntCs = scaffold, staples
			colors, colorCs = colors_scaffold, colors_staples
		else:
			nts, ntCs = staples, scaffold
			colors, colorCs = colors_staples, colors_scaffold
		cands = computeCandidates(nts, ntCs, colors, colorCs, group, p)
		all_candidates.append(cands)

	### Phase 4: build conflict graph
	print("Global optimization: building conflict graph...")
	edges = buildConflictGraph(groups, all_candidates, p)
	if p.debug:
		print(f"  Found {len(edges)} conflict edges")

	### Phase 5: decompose and solve
	print("Global optimization: solving...")
	components = findComponents(n_groups, edges)
	assignment = {}

	n_singletons = 0
	n_multi = 0
	max_component = 0
	for component in components:
		if len(component) == 1:
			n_singletons += 1
		else:
			n_multi += 1
			max_component = max(max_component, len(component))
		result = solveComponent(component, all_candidates, edges)

		### fallback: if solver found no valid assignment, pick cheapest candidate per group independently
		if not result:
			has_illegal_in_component = any(groups[idx]['has_illegal'] for idx in component)
			if has_illegal_in_component:
				print(f"Warning: Falling back to greedy for infeasible component of {len(component)} groups")
			result = {}
			for idx in component:
				best_cost = math.inf
				best_ci = None
				for ci, cand in enumerate(all_candidates[idx]):
					if cand['feasible'] and cand['cost'] < best_cost:
						best_cost = cand['cost']
						best_ci = ci
				if best_ci is not None:
					result[idx] = best_ci

		assignment.update(result)

	if p.debug:
		print(f"  {n_singletons} singletons, {n_multi} multi-group components (largest: {max_component})")

	### compute total cost
	total_cost = sum(all_candidates[idx][ci]['cost'] for idx, ci in assignment.items())
	print(f"Global optimization: total cost = {total_cost}")

	### Phase 6: apply all placements
	print("Global optimization: applying placements...")
	scaffold, staples, colors_scaffold, colors_staples = applyAllPlacements(
		scaffold, staples, colors_scaffold, colors_staples, groups, all_candidates, assignment, p)

	### Phase 7: repair pass — fix any features made illegal by displacement cascades
	n_repairs = 0
	for ni in range(len(scaffold)):
		if not isNucleotide(scaffold[ni]):
			continue
		dir_3p = getDir3pScaf(scaffold[ni][0])
		if isIllegalCrossover(scaffold[ni], dir_3p, p) or isIllegalEnd(scaffold[ni], dir_3p, p) or isIllegalBridge(scaffold[ni], dir_3p, p):
			scaffold, staples, colors_scaffold, colors_staples = fixFull(
				scaffold, staples, colors_scaffold, colors_staples,
				n_repairs, ni, dir_3p, p, j, loops)
			n_repairs += 1
	for ni in range(len(staples)):
		if not isNucleotide(staples[ni]):
			continue
		dir_3p = getDir3pStap(staples[ni][0])
		if isIllegalCrossover(staples[ni], dir_3p, p) or isIllegalEnd(staples[ni], dir_3p, p) or isIllegalBridge(staples[ni], dir_3p, p):
			staples, scaffold, colors_staples, colors_scaffold = fixFull(
				staples, scaffold, colors_staples, colors_scaffold,
				n_repairs, ni, dir_3p, p, j, loops)
			n_repairs += 1
	if n_repairs > 0:
		print(f"Global optimization: repaired {n_repairs} features displaced by cascades")

	### verify all features are now legal
	n_still_illegal = 0
	for ni in range(len(scaffold)):
		if isNucleotide(scaffold[ni]):
			dir_3p = getDir3pScaf(scaffold[ni][0])
			if not isNucleotideLegal(scaffold[ni], dir_3p, p):
				n_still_illegal += 1
	for ni in range(len(staples)):
		if isNucleotide(staples[ni]):
			dir_3p = getDir3pStap(staples[ni][0])
			if not isNucleotideLegal(staples[ni], dir_3p, p):
				n_still_illegal += 1

	if n_still_illegal > 0:
		print(f"Warning: {n_still_illegal} features still illegal after global optimization")
	else:
		print("Global optimization: all features legal!")

	return scaffold, staples, colors_scaffold, colors_staples


################################################################################
### Greedy Calculations

### adjust all nucleotides one-by-one
def DNAfoldify(scaffold, staples, colors_scaffold, colors_staples, p, j=None, loops=None):

	### initialize
	shift_count = 0

	### loop over scaffold spots
	print("Shifting scaffold crossovers...")
	if p.debug: print("")
	for ni in range(len(scaffold)):
		dir_3p = getDir3pScaf(scaffold[ni][0])
		if isIllegalCrossover(scaffold[ni], dir_3p, p):
			scaffold, staples, colors_scaffold, colors_staples = fixFull(
			scaffold, staples, colors_scaffold, colors_staples, shift_count, ni, dir_3p,  p, j, loops)
			shift_count += 1

	### loop over staple spots
	print("Shifting staple crossovers...")
	if p.debug: print("")
	for ni in range(len(staples)):
		dir_3p = getDir3pStap(staples[ni][0])
		if isIllegalCrossover(staples[ni], dir_3p, p):
			staples, scaffold, colors_staples, colors_scaffold = fixFull(
			staples, scaffold, colors_staples, colors_scaffold, shift_count, ni, dir_3p, p, j, loops)
			shift_count += 1

	## loop over scaffold spots
	print("Shifting scaffold ends...")
	if p.debug: print("")
	for ni in range(len(scaffold)):
		dir_3p = getDir3pScaf(scaffold[ni][0])
		if isIllegalEnd(scaffold[ni], dir_3p, p):
			scaffold, staples, colors_scaffold, colors_staples = fixFull(
			scaffold, staples, colors_scaffold, colors_staples, shift_count, ni, dir_3p, p, j, loops)
			shift_count += 1

	### loop over staple spots
	print("Shifting staple ends...")
	if p.debug: print("")
	for ni in range(len(staples)):
		dir_3p = getDir3pStap(staples[ni][0])
		if isIllegalEnd(staples[ni], dir_3p, p):
			staples, scaffold, colors_staples, colors_scaffold = fixFull(
			staples, scaffold, colors_staples, colors_scaffold, shift_count, ni, dir_3p, p, j, loops)
			shift_count += 1

	## loop over scaffold spots
	print("Shifting scaffold bridges...")
	if p.debug: print("")
	for ni in range(len(scaffold)):
		dir_3p = getDir3pScaf(scaffold[ni][0])
		if isIllegalBridge(scaffold[ni], dir_3p, p):
			scaffold, staples, colors_scaffold, colors_staples = fixFull(
			scaffold, staples, colors_scaffold, colors_staples, shift_count, ni, dir_3p, p, j, loops)
			shift_count += 1

	### loop over staple spots
	print("Shifting staple bridges...")
	if p.debug: print("")
	for ni in range(len(staples)):
		dir_3p = getDir3pStap(staples[ni][0])
		if isIllegalBridge(staples[ni], dir_3p, p):
			staples, scaffold, colors_staples, colors_scaffold = fixFull(
			staples, scaffold, colors_staples, colors_scaffold, shift_count, ni, dir_3p, p, j, loops)
			shift_count += 1

	### results
	return scaffold, staples, colors_scaffold, colors_staples


### build a group of nucleotides connected to a feature and find the optimal shift
def fixFull(nts, ntCs, colors, colorCs, shift_count, ni_init, dir_3p, p, j, loops):

	### stop at shift number
	if p.nshift > 0:

		### write caDNAno before shift, then shift
		if shift_count+1 == p.nshift:
			if dir_3p == 1 - 2*(nts[ni_init][0]//2):
				writeCaDNAno(j, nts, ntCs, colors, colorCs, loops, p, suffix="_pre")
				if p.debug: print()
			else:
				writeCaDNAno(j, ntCs, nts, colorCs, colors, loops, p, suffix="_pre")
				if p.debug: print()

		### write caDNAno after shift, then exit
		if shift_count == p.nshift:
			if dir_3p == 1 - 2*(nts[ni_init][0]//2):
				writeCaDNAno(j, nts, ntCs, colors, colorCs, loops, p, suffix="_post"); print()
			else:
				writeCaDNAno(j, ntCs, nts, colorCs, colors, loops, p, suffix="_post"); print()
			sys.exit()

	### check for 3p feature
	dir_head = getDirHead(nts[ni_init], dir_3p)

	### get reference identity
	vstrand_ref = nts[ni_init][0]

	### try extension
	dir_shift_ext = dir_head
	output_ext = attemptFixFull(nts, ntCs, colors, colorCs, ni_init, dir_shift_ext, vstrand_ref, dir_3p, p)
	displace_ext = output_ext[0]
	cost_ext = output_ext[1]

	### try contraction
	dir_shift_con = -dir_head
	output_con = attemptFixFull(nts, ntCs, colors, colorCs, ni_init, dir_shift_con, vstrand_ref, dir_3p, p)
	displace_con = output_con[0]
	cost_con = output_con[1]

	### check for failure
	if cost_con == math.inf and cost_ext == math.inf:
		if p.finalShift:
			print(f"Warning: Could not find suitable shift location @ vstrand {nts[ni_init][0]}, nucleotide {nts[ni_init][1]}")
		return nts, ntCs, colors, colorCs

	### chose no extra displacement
	if displace_ext and not displace_con:
		result = output_con[2:]
		dir_shift = -dir_head
		cost = cost_con
	elif displace_con and not displace_ext:
		result = output_ext[2:]
		dir_shift = dir_head
		cost = cost_ext

	### choose least total displacement
	elif cost_ext < cost_con:
		result = output_ext[2:]
		dir_shift = dir_head
		cost = cost_ext
	elif cost_con < cost_ext:
		result = output_con[2:]
		dir_shift = -dir_head
		cost = cost_con

	### chose whole bead
	elif getDirNearestLegalSpot(ni_init, dir_head, 8) == dir_head:
		result = output_ext[2:]
		dir_shift = dir_head
		cost = cost_ext
	else:
		result = output_con[2:]
		dir_shift = -dir_head
		cost = cost_con

	### debug output
	if p.debug:
		print('------ shift ------')
		print(f"init vstrand:     {nts[ni_init][0]}")
		print(f"init nucleotide:  {nts[ni_init][1]}")
		print(f"shift direction   {dir_shift}")
		print(f"shift cost:       {cost}\n")

	### results
	return result


### shift a nucleotide in a given direction until its feature is legal, moving other features if necessary and possible
def attemptFixFull(nts, ntCs, colors, colorCs, ni_init, dir_shift, vstrand_ref, dir_3p_ref, p):

	### deep copy to avoid modifying originals
	nts = copy.deepcopy(nts)
	ntCs = copy.deepcopy(ntCs)
	colors = copy.deepcopy(colors)
	colorCs = copy.deepcopy(colorCs)

	### queue of nucleotides to fix
	queue = [ni_init]
	displace = False

	### fix displaced features until none remain
	while queue:

		### get next feature to fix
		ni_init_curr = queue.pop(0)
		dir_3p_init = getDir3pRef(nts[ni_init_curr][0],vstrand_ref,dir_3p_ref)

		### fix core, initial nucleotide same identity as very initial nucleotide
		if not isNucleotideLegal(nts[ni_init_curr], dir_3p_init, p):
			nis_core, niCs_core = buildGroupCore(nts, ntCs, ni_init_curr, vstrand_ref, dir_3p_ref, p)
			success, nnt_shift, nts, ntCs, colors, colorCs, displacements, displacementCs = fixCore(
				nts, ntCs, colors, colorCs, ni_init_curr, dir_shift, vstrand_ref, dir_3p_ref, p)
			if not success:
				return math.inf, 0

		### fix core, initial nucleotide different identity as very initial nucleotide
		elif not isNucleotideLegal(ntCs[ni_init_curr], -dir_3p_init, p):
			niCs_core, nis_core = buildGroupCore(ntCs, nts, ni_init_curr, vstrand_ref, -dir_3p_ref, p)
			success, nnt_shift, ntCs, nts, colorCs, colors, displacementCs, displacements = fixCore(
				ntCs, nts, colorCs, colors, ni_init_curr, dir_shift, vstrand_ref, -dir_3p_ref, p)
			if not success:
				return math.inf, 0

		### error
		else:
			print("Error: Featureless nucleotide in queue.")
			sys.exit()

		### initialize cost
		if ni_init_curr == ni_init:
			nnt_shift_core = nnt_shift
			cost_total = 0
		else:
			displace = True

		### update cost
		cost_total += abs(sum(displacements.values()))
		cost_total += abs(sum(displacementCs.values()))

		### remove core from queue
		core = nis_core | niCs_core
		queue = [ q for q in queue if q not in core ]

		### update displaced nucleotides in queue
		for i in range(len(queue)):
			if queue[i] in displacements.keys():
				queue[i] += displacements[queue[i]]
			if queue[i] in displacementCs.keys():
				queue[i] += displacementCs[queue[i]]

		### check displaced nucleotides for illegal features to fix
		for ni in displacements.keys():
			ni += displacements[ni]
			dir_3p = getDir3pRef(nts[ni][0], vstrand_ref, dir_3p_ref)
			if not isNucleotideLegal(nts[ni], dir_3p, p):
				queue.append(ni)
		for ni in displacementCs.keys():
			ni += displacementCs[ni]
			dir_3p = getDir3pRef(ntCs[ni][0], vstrand_ref, -dir_3p_ref)
			if not isNucleotideLegal(ntCs[ni], dir_3p, p):
				queue.append(ni)

	### result
	return displace, cost_total, nts, ntCs, colors, colorCs


### just fix the core, displacing things that we don't like
def fixCore(nts, ntCs, colors, colorCs, ni_init, dir_shift, vstrand_ref, dir_3p_ref, p):
	dir_3p_init = getDir3pRef(nts[ni_init][0],vstrand_ref,dir_3p_ref)

	### initialize tracking
	nis_full_prev = set()
	niCs_full_prev = set()
	displacements = {}
	displacementCs = {}
	nnt_shift = 0

	### loop over single-spot shifts
	while True:

		### get group of nucleotides that will need to move
		success, nis_full, niCs_full = buildGroupFull(nts, ntCs, ni_init, dir_shift, vstrand_ref, dir_3p_ref, p)
		if not success:
			return False

		### get new nucleotides
		nis_full_new = nis_full - nis_full_prev
		niCs_full_new = niCs_full - niCs_full_prev

		### initailize displacements for new nucleotides
		for ni in nis_full_new:
			displacements[ni] = 0
		for ni in niCs_full_new:
			displacementCs[ni] = 0

		### shift the nucleotides
		nts, colors = shiftGroup(nts, colors, nis_full, dir_shift, vstrand_ref, dir_3p_ref)
		ntCs, colorCs = shiftGroup(ntCs, colorCs, niCs_full, dir_shift, vstrand_ref, -dir_3p_ref)

		### update displacements 
		for ni in displacements.keys():
			displacements[ni] += dir_shift
		for ni in displacementCs.keys():
			displacementCs[ni] += dir_shift

		### store nucleotides just moved
		nis_full_prev = set(ni+dir_shift for ni in nis_full)
		niCs_full_prev = set(ni+dir_shift for ni in niCs_full)

		### update trackers
		ni_init += dir_shift
		nnt_shift += 1

		### check for fixed core
		if isNucleotideLegal(nts[ni_init], dir_3p_init, p):
			break

	### result
	return success, nnt_shift, nts, ntCs, colors, colorCs, displacements, displacementCs


### create list of nucleotides that would need to move with initializing nucleotide, no matter the direction
def buildGroupCore(nts, ntCs, ni_init, vstrand_ref, dir_3p_ref, p):
	nis_group = {ni_init}
	niCs_group = set()
	nis_curr = {ni_init}
	niCs_curr = set()

	### grow group layer-by-layer
	while True:

		### initialize next layer
		nis_next = set()
		niCs_next = set()

		### loop over nucleotides in current layer
		for ni in nis_curr:
			dir_3p = getDir3pRef(nts[ni][0], vstrand_ref, dir_3p_ref)
			nis_add, niCs_add = extendGroupCore(nts, ntCs, ni, dir_3p, p)
			nis_next.update(nis_add)
			niCs_next.update(niCs_add)

		### loop over complementary nucleotides in current layer
		for ni in niCs_curr:
			dir_3p = getDir3pRef(ntCs[ni][0], vstrand_ref, -dir_3p_ref)
			niCs_add, nis_add = extendGroupCore(ntCs, nts, ni, dir_3p, p)
			nis_next.update(nis_add)
			niCs_next.update(niCs_add)

		### remove potential next layer nucleotides that are already in group
		nis_next -= nis_group
		niCs_next -= niCs_group

		### check if finished
		if not nis_next and not niCs_next:
			break

		### add new nucleotides to group
		nis_group |= nis_next
		niCs_group |= niCs_next
		nis_curr = nis_next
		niCs_curr = niCs_next

	### result
	return nis_group, niCs_group


### get list of connected features
def extendGroupCore(nts, ntCs, ni, dir_3p, p):

	### skip featureless nucleotides (direct connections in both directions)
	if isDirectConn(nts[ni], 1, dir_3p) and isDirectConn(nts[ni], -1, dir_3p):
		return set(), set()

	### find head direction
	dir_head = getDirHead(nts[ni], dir_3p)

	### initialize
	nis_add = set()
	niCs_add = set()

	### check if current nucleotide has complement and crossover connection
	if isNucleotide(ntCs[ni]) and isCrossover(nts[ni],dir_head,dir_3p):
		col_head = getCol(dir_head,dir_3p)
		nt_conn = nts[ni][col_head:col_head+2]
		ni_conn = findNucleotide(nt_conn, nts)

		### check if crossover nucleotide is aligned and has complement
		if nts[ni_conn][1] == nts[ni][1] and isNucleotide(ntCs[ni_conn]):
			if getDir3pRef(nts[ni_conn][0], nts[ni][0], dir_3p) == -dir_3p:
				nis_add.add(ni_conn)

	### check if nucleotide complementary to current spot has head-direction feature
	if isNucleotide(ntCs[ni]) and not isDirectConn(ntCs[ni],dir_head,-dir_3p):
		niCs_add.add(ni)

	### check if nucleotide opposite to head exists
	if isSameVstrand(ni, ni+dir_head, p) and isNucleotide(nts[ni+dir_head]):
		nis_add.add(ni+dir_head)

	### result
	return nis_add, niCs_add


### create list of nucleotides that would need to move to accomodate shifting the initializing nucleotide
def buildGroupFull(nts, ntCs, ni_init, dir_shift, vstrand_ref, dir_3p_ref, p):
	nis_group = {ni_init}
	niCs_group = set()
	nis_curr = {ni_init}
	niCs_curr = set()

	### grow group layer-by-layer
	while True:

		### initialize next layer
		nis_next = set()
		niCs_next = set()

		### loop over nucleotides in current layer
		for ni in nis_curr:

			dir_3p = getDir3pRef(nts[ni][0], vstrand_ref, dir_3p_ref)
			nis_add, niCs_add = extendGroupFull(nts, ntCs, ni, dir_shift, dir_3p, p)
			nis_next.update(nis_add)
			niCs_next.update(niCs_add)

		### loop over complementary nucleotides in current layer
		for ni in niCs_curr:

			dir_3p = getDir3pRef(ntCs[ni][0], vstrand_ref, -dir_3p_ref)
			niCs_add, nis_add = extendGroupFull(ntCs, nts, ni, dir_shift, dir_3p, p)
			nis_next.update(nis_add)
			niCs_next.update(niCs_add)

		### remove potential next layer nucleotides that are already in group
		nis_next -= nis_group
		niCs_next -= niCs_group

		### check if finished
		if not nis_next and not niCs_next:
			break

		### check new nucleotides for conflicts (fixed nucleotides or vstrand end)
		for ni in nis_next:
			if not isSameVstrand(ni, ni+dir_shift, p):
				return False, None, None
		for ni in niCs_next:
			if not isSameVstrand(ni, ni+dir_shift, p):
				return False, None, None

		### add new nucleotides to group
		nis_group |= nis_next
		niCs_group |= niCs_next
		nis_curr = nis_next
		niCs_curr = niCs_next

	### result
	return True, nis_group, niCs_group


### get list of connected features
def extendGroupFull(nts, ntCs, ni, dir_shift, dir_3p, p):

	### skip featureless nucleotides (direct connections in both directions)
	if isDirectConn(nts[ni], 1, dir_3p) and isDirectConn(nts[ni], -1, dir_3p):
		return set(), set()

	### find head direction
	dir_head = getDirHead(nts[ni], dir_3p)

	### initialize
	nis_add = set()
	niCs_add = set()

	### check if current nucleotide has crossover connection
	if isNucleotide(ntCs[ni]) and isCrossover(nts[ni],dir_head,dir_3p):
		col_head = getCol(dir_head,dir_3p)
		nt_conn = nts[ni][col_head:col_head+2]
		ni_conn = findNucleotide(nt_conn, nts)

		### check if crossover nucleotide is aligned and has complement
		if nts[ni_conn][1] == nts[ni][1] and isNucleotide(ntCs[ni_conn]):
			if getDir3pRef(nts[ni_conn][0], nts[ni][0], dir_3p) == -dir_3p:
				nis_add.add(ni_conn)

	### check if nucleotide complementary to current spot has head-direction feature
	if isNucleotide(ntCs[ni]) and not isDirectConn(ntCs[ni],dir_head,-dir_3p):
		niCs_add.add(ni)

	### check if nucleotide opposite to head exists
	if isSameVstrand(ni,ni+dir_head,p) and isNucleotide(nts[ni+dir_head]):
		nis_add.add(ni+dir_head)

	### extension cases
	if dir_head == dir_shift and isSameVstrand(ni,ni+dir_shift,p):

		### check if nucleotide complementary to spot about to be overtaken has anti-head-direction feature
		if isNucleotide(ntCs[ni+dir_shift]) and not isDirectConn(ntCs[ni+dir_shift],-dir_head,-dir_3p):
			niCs_add.add(ni+dir_shift)

		### check if nucleotide in next spot to be taken has anti-head-direction feature
		if isSameVstrand(ni,ni+dir_shift*2,p) and isNucleotide(nts[ni+dir_shift*2]) and not isDirectConn(nts[ni+dir_shift*2],-dir_head,dir_3p):

			### check if complements are connected
			if isDirectConn(ntCs[ni],dir_head,-dir_3p) and isDirectConn(ntCs[ni+dir_shift],dir_head,-dir_3p):
				nis_add.add(ni+dir_shift*2)

		### check if nucleotide complementary to spot about to be overtaken has head-direction feature
		if isNucleotide(ntCs[ni+dir_shift]) and not isDirectConn(ntCs[ni+dir_shift],dir_head,-dir_3p):
			if p.avoidAligningEnds:
				niCs_add.add(ni+dir_shift)

	### contraction cases
	if dir_head == -dir_shift:

		### check if nucleotide compelementary to current spot has anti-head-direction feature
		if isNucleotide(ntCs[ni]) and not isDirectConn(ntCs[ni],-dir_head,-dir_3p):
			niCs_add.add(ni)

		### check if nucleotide in spot about to be overtaken has anti-head-direction feature
		if isSameVstrand(ni,ni+dir_shift,p) and not isDirectConn(nts[ni+dir_shift],-dir_head,dir_3p):
			nis_add.add(ni+dir_shift)

		### check if nucleotide compelementary to spot about to be overtaken has head-direction feature
		if isSameVstrand(ni,ni+dir_shift,p) and isNucleotide(ntCs[ni+dir_shift]) and not isDirectConn(ntCs[ni+dir_shift],dir_head,-dir_3p):
			if p.avoidAligningEnds:
				niCs_add.add(ni+dir_shift)

	### result
	return nis_add, niCs_add


### shift a group of nucleotides in the given direction by one spot
def shiftGroup(nts, colors, nis_shift, dir_shift, vstrand_ref, dir_3p_ref):

	### sort nucleotides to shift
	nis_shift = list(nis_shift)
	if dir_shift == 1:
		nis_shift.sort(reverse=True)
	else:
		nis_shift.sort()

	### loop over nucleotides
	for ni in nis_shift:

		### get bearings
		dir_3p = getDir3pRef(nts[ni][0], vstrand_ref, dir_3p_ref)

		### skip featureless nucleotides (direct connections in both directions)
		if isDirectConn(nts[ni], 1, dir_3p) and isDirectConn(nts[ni], -1, dir_3p):
			continue

		### find head direction
		dir_head = getDirHead(nts[ni],dir_3p)
		col_head, col_tail = getCols(dir_head, dir_3p)

		### determine connection
		if isEnd(nts[ni],dir_head,dir_3p):
			nt_conn = [-1,-1]
			ni_conn = -1
		else:
			nt_conn = nts[ni][col_head:col_head+2]
			ni_conn = findNucleotide(nt_conn, nts)

		### update color identifiers if necessary
		colors = updateColors(nts[ni], colors, dir_shift, dir_3p)

		### extension
		if dir_shift == dir_head:

			### shift head forward
			nts[ni+dir_shift][col_head+0] = nt_conn[0]
			nts[ni+dir_shift][col_head+1] = nt_conn[1]
			nts[ni+dir_shift][col_tail+0] = nts[ni][0]
			nts[ni+dir_shift][col_tail+1] = nts[ni][1]
			nts[ni][col_head+0] = nts[ni+dir_shift][0]
			nts[ni][col_head+1] = nts[ni+dir_shift][1]

		### contraction
		else:

			### shift head backward
			nts[ni+dir_shift][col_head+0] = nt_conn[0]
			nts[ni+dir_shift][col_head+1] = nt_conn[1]
			nts[ni][col_tail+0] = -1
			nts[ni][col_tail+1] = -1
			nts[ni][col_head+0] = -1
			nts[ni][col_head+1] = -1

		### update crossover nucleotide if necessary
		if ni_conn != -1:
			dir_3p_conn = getDir3pRef(nts[ni_conn][0], nts[ni][0], dir_3p)
			dir_head_conn = getDirHead(nts[ni_conn], dir_3p_conn)
			col_head_conn = getCol(dir_head_conn, dir_3p_conn)
			nts[ni_conn][col_head_conn+0] = nts[ni+dir_shift][0]
			nts[ni_conn][col_head_conn+1] = nts[ni+dir_shift][1]

	### results
	return nts, colors


################################################################################
### Utility Functions

### check if feature at given location is compatible with DNAfold
def isFeatureLegal(ni, dir_feature, p):
	return (2*ni+dir_feature+1)%(2*p.nnt_bead) == 0


### check if feature at given location is compatible with whole-bead DNAfold
def getDirNearestLegalSpot(ni, dir_feature, nnt_bead):
	ni_ext = ni
	while (2*ni_ext+dir_feature+1)%(2*nnt_bead) > 0:
		ni_ext += dir_feature
	ni_con = ni
	while (2*ni_con+dir_feature+1)%(2*nnt_bead) > 0:
		ni_con -= dir_feature
	if abs(ni_ext - ni) <= abs(ni_con - ni):
		return dir_feature
	else:
		return -dir_feature


### check if nucleotide exists
def isNucleotide(nt):
	return (nt[2] != -1 or nt[4] != -1)


### check if nucleotide exists and has direct connection in given direction
def isDirectConn(nt, dir_feature, dir_3p):
	col = 4 if dir_feature == dir_3p else 2
	return (nt[col] == nt[0] and nt[col+1] == nt[1]+dir_feature)


### check if nucleotide exists and has bridge connection in given direction
def isBridge(nt, dir_feature, dir_3p):
	col = 4 if dir_feature == dir_3p else 2
	return (nt[col] == nt[0] and nt[col+1] != nt[1]+dir_feature)


### check if nucleotide exists and has crossover in given direction
def isCrossover(nt, dir_feature, dir_3p):
	col = 4 if dir_feature == dir_3p else 2
	return (nt[col] != nt[0] and nt[col] != -1)


### check if nucleotide exists and has end in given direction
def isEnd(nt, dir_feature, dir_3p):
	col = 4 if dir_feature == dir_3p else 2
	return (isNucleotide(nt) and nt[col] == -1 and nt[col+1] == -1)


### find head direction of feature
def getDirHead(nt, dir_3p):
	if not isNucleotide(nt):
		print(f"Error: Cannot determine head direction for non-existent nucleotide @ vstrand {nt[0]}, nucleotide {nt[1]}\n")
		sys.exit()
	elif not isDirectConn(nt,1,dir_3p):
		return 1
	elif not isDirectConn(nt,-1,dir_3p):
		return -1
	else:
		raise ValueError(f"Error: Cannot determine head direction for nucleotide with no feature @ vstrand {nt[0]}, nucleotide {nt[1]}\n")


### get difference in positions between nucleotide and its connection on the given side
def getDntConn(nt, dir_feature, dir_3p):
	col = 4 if dir_feature == dir_3p else 2
	if nt[col] == -1:
		print(f"Error: No connection on given side @ vstrand {nt[0]}, nucleotide {nt[1]}\n")
	return nt[col+1]-nt[1]


### get 3p direction for scaffold nucletide
def getDir3pScaf(vstrand):
	return 1 - 2*(vstrand % 2)


### get 3p direction for staple nucleotide
def getDir3pStap(vstrand):
	return 2*(vstrand % 2) - 1


### get 3p direction for nucleotide with same scaffold/staple identity as reference nucleotide
def getDir3pRef(vstrand, vstrand_ref, dir_3p_ref):
	if dir_3p_ref == getDir3pScaf(vstrand_ref):
		return getDir3pScaf(vstrand)
	else:
		return getDir3pStap(vstrand)


### get column that corresponds to given direction
def getCol(dir_feature, dir_3p):
	if dir_feature == dir_3p:
		return 4
	else:
		return 2


### get column that corresponds to given direction, and other column
def getCols(dir_feature, dir_3p):
	if dir_feature == dir_3p:
		return 4,2
	else:
		return 2,4


### find array index where the first two values match the nucleotide first two values
def findNucleotide(nt, arr):
	for ai, item in enumerate(arr):
		if item[:2] == nt[:2]:
			return ai
	print("Error: No matching entry found.\n")
	sys.exit()


### update color identifiers if moving 5p end
def updateColors(nt, colors, dir_shift, dir_3p):
	if isEnd(nt,-dir_3p,dir_3p):
		ci = findNucleotide(nt, colors)
		colors[ci][:2] = [ nt[0], nt[1]+dir_shift ]
	return colors


### determine if vstrand is single-stranded at nucleotide loction
def isDNAss(scaffold, staples, ni):
	if isNucleotide(scaffold[ni]) and not isNucleotide(staples[ni]):
		nts_ss = scaffold
		nts_hole = staples
		dir_3p_ss = getDir3pScaf(scaffold[ni][0])
		return nts_ss, nts_hole, dir_3p_ss
	elif not isNucleotide(scaffold[ni]) and isNucleotide(staples[ni]):
		nts_ss = staples
		nts_hole = scaffold
		dir_3p_ss = getDir3pStap(staples[ni][0])
		return nts_ss, nts_hole, dir_3p_ss
	else:
		return scaffold, staples, 0


### determine if there is room on vstrand for a shift
def isSameVstrand(ni1, ni2, p):
	return ni1//p.nnt_vstrand == ni2//p.nnt_vstrand


################################################################################
### Logic Functions

def isNucleotideBridge(nt, dir_3p):
	return isBridge(nt,1,dir_3p) or isBridge(nt,-1,dir_3p)


def isNucleotideCrossover(nt, dir_3p):
	return isCrossover(nt,1,dir_3p) or isCrossover(nt,-1,dir_3p)


def isNucleotideEnd(nt, dir_3p):
	return isEnd(nt,1,dir_3p) or isEnd(nt,-1,dir_3p)


def isIllegalBridge(nt, dir_3p, p):
	return ( (isBridge(nt,dir_3p,dir_3p) and not isFeatureLegal(nt[1],dir_3p,p)) or 
			 (isBridge(nt,-dir_3p,dir_3p) and not isFeatureLegal(nt[1],-dir_3p,p)) )


def isIllegalCrossover(nt, dir_3p, p):
	return ( (isCrossover(nt,dir_3p,dir_3p) and not isFeatureLegal(nt[1],dir_3p,p)) or 
			 (isCrossover(nt,-dir_3p,dir_3p) and not isFeatureLegal(nt[1],-dir_3p,p)) )


def isIllegalEnd(nt, dir_3p, p):
	return ( (isEnd(nt,dir_3p,dir_3p) and not isFeatureLegal(nt[1],dir_3p,p)) or 
			 (isEnd(nt,-dir_3p,dir_3p) and not isFeatureLegal(nt[1],-dir_3p,p)) )


def isNucleotideLegal(nt, dir_3p, p):
	return not (isIllegalBridge(nt,dir_3p,p) or isIllegalCrossover(nt,dir_3p,p) or isIllegalEnd(nt,dir_3p,p))


### run the script
if __name__ == "__main__":
	main()
	print()

