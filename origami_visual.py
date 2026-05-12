import armament as ars
import utils
import argparse
import matplotlib.pyplot as plt
import numpy as np
import sys

## Description
# this script reads a caDNAno file (and optionally an oxDNA configuration
  # file) to get the positions for a DNA origami design, then it writes
  # geometry and ovito session state files for visualization.


################################################################################
### Parameters

def main():

	### get arguments
	parser = argparse.ArgumentParser()
	parser.add_argument('--cadFile',		type=str, default=None,		help='if using cadnano positions, name of caDNAno file')
	parser.add_argument('--oxFiles',		type=str, nargs=2,			help='if using oxdna positions, name of topology and configuration files')
	parser.add_argument('--geoFile',		type=str, default=None,		help='if using lammps positions, name of geometry file')
	parser.add_argument('--rstapFile',		type=str, default=None,		help='if reserving staples, name of reserved staples file')
	parser.add_argument('--linearScaf',		action='store_true',		help='whether to add backbone bond between scaffold ends')
	parser.add_argument('--scaf-shift',		type=int, default=0,		help='if linear scaffold, bead shift for cut location (3\' end chasing 5\' end)')
	parser.add_argument('--r12-half',		type=float, default=0,		help='if using caDNAno positions, separation distance (in bead units) between overlapping half beads')
	parser.add_argument('--axis-thetas',	type=float, nargs=3,		help='rotation angles (in degrees) of the origami about the three coordinate axes (x,y,z)')
	parser.add_argument('--noOvito',		action='store_true',		help='whether to write ovito session state file')
	parser.add_argument('--hideStap',		action='store_true',		help='whether to hide all staples from view and ')
	parser.add_argument('--win-render',		type=str, default=None,		help='what window to render (none, front, side_ortho, side_perspective, corner)')
	parser.add_argument('--win-size',		type=float, nargs=2,		help='if rendering, pixel size of the window (default to [1000,1000])')
	
	### set arguments
	args = parser.parse_args()
	cadFile = args.cadFile
	oxFiles = args.oxFiles
	geoFile = args.geoFile
	rstapFile = args.rstapFile
	linearScaf = args.linearScaf
	scaf_shift = args.scaf_shift
	r12_half = args.r12_half
	axis_thetas = args.axis_thetas
	noOvito = args.noOvito
	hideStap = args.hideStap
	win_render = args.win_render
	win_size = args.win_size

	### set long defaults
	if axis_thetas is None:
		axis_thetas = [0,0,0]
	if win_size is None:
		win_size = [1000,1000]

	### check position source
	source_r = utils.getPositionSource(cadFile, oxFiles, geoFile)


################################################################################
### Heart

	### get reserved staples
	reserved_strands = []
	if rstapFile is not None:
		reserved_strands = readRstap(rstapFile)

	### get position data
	if source_r == 'cadnano':
		r, strands = utils.initPositionsCaDNAno(cadFile, scaf_shift, r12_half)
	elif source_r == 'oxdna':
		r, strands = utils.initPositionsOxDNA(cadFile, oxFiles[0], oxFiles[1], scaf_shift)
	elif source_r == 'lammps':
		r, strands = ars.readGeo(geoFile)[:2]

	### prepare position data
	r, types, bonds, dbox3 = prepGeoData(r, strands, reserved_strands, linearScaf, axis_thetas)

	### output folder
	outFold = "analysis/"
	ars.createSafeFold(outFold)

	### write geometry
	outGeoFile = outFold + "geometry_ideal.in"
	ars.writeGeo(outGeoFile, dbox3, r, strands, types, bonds)

	### write ovito file
	if not noOvito:
		ovitoFile = outFold + "vis_ideal.ovito"
		figFile = outFold + "vis_ideal_" + win_render + ".png" if win_render is not None else None
		writeOvito(ovitoFile, outGeoFile, figFile, hideStap, win_render, win_size)


################################################################################
### File Handlers

### write session state vito file that visualizes the geometry
def writeOvito(ovitoFile, outGeoFile, figFile, hideStap, win_render, win_size):

	### import ovito
	from ovito import scene
	from ovito.io import import_file
	from ovito.modifiers import ComputePropertyModifier
	from ovito.modifiers import DeleteSelectedModifier

	### set colors
	scaf_color = ars.getColor("orchid")
	stap_color = ars.getColor("silver")

	### get base geometry
	pipeline = import_file(outGeoFile, atom_style="molecular")
	pipeline.add_to_scene()

	### prepare basic DNAfold scene
	pipeline = utils.setOvitoBasics(pipeline)

	### set scaffold and staple particle radii and bond widths (thin scaffold)
	pipeline.modifiers.append(ComputePropertyModifier(output_property='Radius', expressions=['(ParticleType==1)?0.6:1']))
	pipeline.modifiers.append(ComputePropertyModifier(operate_on='bonds', output_property='Width', expressions=['(@1.ParticleType==1)?1.2:2']))

	### set colors (scaffold color 1, staple color 2)
	pipeline.modifiers.append(ComputePropertyModifier(output_property='Color', expressions=[f'(ParticleType==1)?{scaf_color[0]}/255:{stap_color[0]}/255', f'(ParticleType==1)?{scaf_color[1]}/255:{stap_color[1]}/255', f'(ParticleType==1)?{scaf_color[2]}/255:{stap_color[2]}/255']))

	### remove reserved staples
	pipeline.modifiers.append(ComputePropertyModifier(output_property='Selection', expressions=['ParticleType==3']))

	### add option to hide all staples
	pipeline.modifiers.append(ComputePropertyModifier(enabled=hideStap, output_property='Selection', expressions=['ParticleType!=1']))
	pipeline.modifiers.append(DeleteSelectedModifier())

	### render chosen viewport
	if win_render is not None:
		if win_render == 'front':
			viewport = scene.viewports[0]
		elif win_render == 'side_ortho':
			viewport = scene.viewports[1]
		elif win_render == 'side_perspective':
			viewport = scene.viewports[2]
		elif win_render == 'corner':
			viewport = scene.viewports[3]
		else:
			print("Error: Unrecognized window selection.\n")
			sys.exit()

		### save figure
		viewport.render_image(size=win_size, filename=figFile, alpha=True)

	### write ovito file
	scene.save(ovitoFile)
	pipeline.remove_from_scene()


### read staple file
def readRstap(rstapFile):

	### read reserved staples file
	ars.checkFileExist(rstapFile, "reserved staples")
	with open(rstapFile, 'r') as f:
		reserved_strands = [ int(line.strip()) for line in f ]

	### return strand indices of reserved staples
	return reserved_strands


################################################################################
### Utility Functions

### get geometry data ready for visualization
def prepGeoData(r, strands, reserved_strands, linearScaf, axis_thetas):
	n_ori = len(strands)
	n_scaf = sum(strands==1)
	n_padBox = 2

	### types
	types = np.ones(n_ori)
	for bi in range(n_scaf,n_ori):
		if strands[bi] in reserved_strands:
			types[bi] = 3
		else:
			types[bi] = 2

	### get bonds
	bonds = np.zeros((0,3),dtype=int)
	for bi in range(n_ori-1):
		if strands[bi] == strands[bi+1]:
			bonds = np.append(bonds, [[strands[bi],bi+1,bi+2]], axis=0)

	### add scaffold ends bond
	if not linearScaf:
		bonds = np.append(bonds, [[1,1,n_scaf]], axis=0)

	### rotate coordinates
	r = utils.rotateAxes(r, axis_thetas)

	### box diameter
	dbox3 = [ max(abs(r[:,0]))+n_padBox*2.4, max(abs(r[:,1]))+n_padBox*2.4, max(abs(r[:,2]))+n_padBox*2.72 ]
	dbox3 = [ float(2*d) for d in dbox3 ]

	### return results
	return r, types, bonds, dbox3


### run the script
if __name__ == "__main__":
	main()
	print()

