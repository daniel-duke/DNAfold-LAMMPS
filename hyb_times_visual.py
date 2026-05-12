import armament as ars
import utils
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pickle
import sys

## Description
# this script reads a DNAfold hybridization time trajectory (or a batch of
  # trajectories), calculates the first hybridization times, and writes 
  # geometry, trajectory, and ovito files for visualizing these results.
# this script will only work if "backend_basics.py" has already been run
  # for each simulation (requires a populated "analysis" folder).
# there are 4 hybridization time results:
  # 1) individual geometry: first hyb time 
  # 2) individual trajectory: hyb status
  # 3) averaged geometry: averaged first hyb time
  # 4) averaged trajectory: hyb status probability


################################################################################
### Parameters

def main():

	### get arguments
	parser = argparse.ArgumentParser()
	parser.add_argument('--copiesFile',			type=str, default=None,		help='name of copies file (first column - simulation folder names)')	
	parser.add_argument('--simFold',			type=str, default=None,		help='name of simulation folder, used if no copies file, defaults to current folder')
	parser.add_argument('--nstep-skip',			type=float, default=0,		help='number of recorded initial steps to skip')
	parser.add_argument('--coarse-time',		type=int, default=1,		help='coarse factor for time steps')
	parser.add_argument('--nstep-max',			type=float, default=None,	help='max number of steps to extract, excluding first step (defualt to all)')
	parser.add_argument('--cadFile',			type=str, default=None,		help='if using cadnano positions, name of caDNAno file')
	parser.add_argument('--oxFiles',			type=str, nargs=2,			help='if using oxdna positions, name of topology and configuration files')
	parser.add_argument('--geoFile',			type=str, default=None,		help='if using lammps positions, name of geometry file')
	parser.add_argument('--includeMis',			action='store_true',		help='whether to count misbonds as hybridizations')
	parser.add_argument('--writeIndiv',			action='store_true',		help='whether to write individual hybridization trajectories')
	parser.add_argument('--time-avg-type',		type=str, default='max',	help='how to merge individual bead hyb times for each staple (indiv, avg, max, min)')
	parser.add_argument('--status-avg-type',	type=str, default='min',	help='how to merge individual bead hyb status for each staple (indiv, avg, max, min)')
	parser.add_argument('--noOvito',			action='store_true',		help='whether to write ovito session state file')
	parser.add_argument('--noOvito',			action='store_true',		help='whether to write ovito session state file')
	parser.add_argument('--win-render',			type=str, default=None,		help='what window to render (none, front, side_ortho, side_perspective, corner)')
	parser.add_argument('--win-size',			type=float, nargs=2,		help='if rendering, pixel size of the window (default to [1000,1000])')
	parser.add_argument('--frame-rate',			type=float, default=10,		help='if rendering, frame rate of movie (frames per second)')
	parser.add_argument('--frame-start',		type=int, default=0,		help='if rendering, first frame of the movie')
	parser.add_argument('--frame-stop',			type=int, default=None,		help='if rendering, last frame of the movie (None for last step)')
	parser.add_argument('--coarse-frames',		type=int, default=1,		help='if rendering, coarse factor for frames')

	### set arguments
	args = parser.parse_args()
	copiesFile = args.copiesFile
	simFold = args.simFold
	nstep_skip = args.nstep_skip
	coarse_time = args.coarse_time
	nstep_max = args.nstep_max
	cadFile = args.cadFile
	oxFiles = args.oxFiles
	geoFile = args.geoFile
	includeMis = args.includeMis
	writeIndiv = args.writeIndiv
	time_avg_type = args.time_avg_type
	status_avg_type = args.status_avg_type
	noOvito = args.noOvito
	win_render = args.win_render
	win_size = args.win_size
	frame_rate = args.frame_rate
	frame_start = args.frame_start
	frame_stop = args.frame_stop
	coarse_frames = args.coarse_frames

	### interpret input
	nstep_max = 0 if nstep_max is None else int(nstep_max)+1


################################################################################
### Heart

	### get simulation folders
	simFolds, nsim = utils.getSimFolds(copiesFile, simFold)

	### get pickled data
	connFile = simFolds[0] + "analysis/connectivity_vars.pkl"
	strands, sizes, bonds_backbone, complements, n_scaf, nbead, scaf_shift = readConn(connFile)

	### check steps per frame consistency
	steps_per_frame = utils.checkStepsPerFrameSame(simFolds, "analysis/hyb_status.dat", requireSame=False, isHyb=True)
	if nsim > 1 and steps_per_frame == 0:
		print("Flag: inconsistent steps per frame, not analyzing averaged data.")

	### get position data
	source_r = utils.getPositionSource(cadFile, oxFiles, geoFile)
	if source_r == 'cadnano':
		r = utils.initPositionsCaDNAno(cadFile, scaf_shift)[0]
	elif source_r == 'oxdna':
		r = utils.initPositionsOxDNA(cadFile, oxFiles[0], oxFiles[1], scaf_shift)[0]
	elif source_r == 'lammps':
		r = ars.readGeo(geoFile)[0]

	### prepare position data
	dbox3 = prepGeoData(r)

	### get minimum number of steps
	nstep_allSim = np.zeros(nsim,dtype=int)
	for i in range(nsim):
		datFile = simFolds[i] + "analysis/trajectory_centered.dat"
		nstep_allSim[i] = ars.getNstep(datFile, nstep_skip, coarse_time)
	nstep_min = int(min(nstep_allSim))
	nstep_use = nstep_min if nstep_max == 0 else min([nstep_min,nstep_max+1])

	### determine which scaffold beads have no complements
	is_noCompScaf = [ len(c)==0 for c in complements[:n_scaf] ]

	### initialize
	hyb_status_allSim = np.zeros((nsim,nstep_use,n_scaf))
	first_hyb_times_scaled_allSim = np.zeros((nsim,n_scaf))

	### loop over simulations
	for i in range(nsim):

		### analyze hybridizations
		hybFile = simFolds[i] + "analysis/hyb_status.dat"; print()
		hyb_status_allSim[i] = utils.readHybStatus(hybFile, sizes, nstep_max=nstep_use, n_read=n_scaf, includeMis=includeMis)
		first_hyb_times_scaled_allSim[i] = utils.calcFirstHybTimes(hyb_status_allSim[i], n_scaf)
		
		### adjustments for beads with no complements
		if not includeMis:
			hyb_status_allSim[i,:,is_noCompScaf] = -1
			first_hyb_times_scaled_allSim[i,is_noCompScaf] = -1

		### write individual simulation files
		if writeIndiv:

			### output files
			outGeoFile = simFolds[i] + "analysis/hyb_times_geometry.in"
			outDatFile = simFolds[i] + "analysis/hyb_times_trajectory.dat"
			ovitoFile = simFolds[i] + "analysis/vis_hyb_times.ovito"

			### static data (first hyb times)
			colors = propScafToStap(first_hyb_times_scaled_allSim[i], complements, strands, time_avg_type)
			ars.writeGeo(outGeoFile, dbox3, r, types=strands, charges=colors, bonds=bonds_backbone)

			### trajectory data (hyb status trajectory)
			colors = propScafToStap(hyb_status_allSim[i], complements, strands, status_avg_type)
			writeAtomDump(outDatFile, dbox3, r, colors, steps_per_frame)

			### ovito visualization
			if not noOvito: writeOvito(ovitoFile, outGeoFile, outDatFile, win_render, win_size, frame_rate, frame_start, frame_stop, coarse_frames)

	### averaged hybridization times
	if nsim > 1 and steps_per_frame:

		### output files
		outGeoFile = "analysis/hyb_times_geometry.in"
		outDatFile = "analysis/hyb_times_trajectory.dat"
		ovitoFile = "analysis/vis_hyb_times.ovito"

		### calculate average data
		hyb_status_avg, first_hyb_times_scaled_avg = averageHybData(hyb_status_allSim, first_hyb_times_scaled_allSim)
		
		### static data (first hyb times)
		colors = propScafToStap(first_hyb_times_scaled_avg, complements, strands, time_avg_type)
		ars.writeGeo(outGeoFile, dbox3, r, types=strands, charges=colors, bonds=bonds_backbone)

		### trajectory data (hyb probability trajectory)
		colors = propScafToStap(hyb_status_avg, complements, strands, status_avg_type)
		writeAtomDump(outDatFile, dbox3, r, colors, steps_per_frame)

		### ovito visualization
		if not noOvito: writeOvito(ovitoFile, outGeoFile, outDatFile, win_render, win_size, frame_rate, frame_start, frame_stop, coarse_frames)


################################################################################
### File Handlers

### write lammps-style trajectory for stationairy points with changing colors
def writeAtomDump(outDatFile, dbox3, r, colors, steps_per_frame):
	nstep = colors.shape[0]
	npoint = r.shape[0]
	len_npoint = len(str(npoint))
	len_ncolor = len(str(max([max(i) for i in colors])))
	len_dbox3 = len(str(int(max(dbox3)/2)))
	with open(outDatFile,'w') as f:
		for i in range(nstep):
			f.write(f"ITEM: TIMESTEP\n{i*steps_per_frame}\n")
			f.write(f"ITEM: NUMBER OF ATOMS\n{npoint}\n")
			f.write(f"ITEM: BOX BOUNDS pp pp pp\n")
			f.write(f"-{dbox3[0]/2:<{len_dbox3+3}.2f} {dbox3[0]/2:<{len_dbox3+3}.2f} xlo xhi\n")
			f.write(f"-{dbox3[1]/2:<{len_dbox3+3}.2f} {dbox3[1]/2:<{len_dbox3+3}.2f} ylo yhi\n")
			f.write(f"-{dbox3[2]/2:<{len_dbox3+3}.2f} {dbox3[2]/2:<{len_dbox3+3}.2f} zlo zhi\n")
			f.write(f"ITEM: ATOMS id q xs ys zs\n")
			for j in range(npoint):
				f.write(f"{j+1:<{len_npoint}} " + \
						f"{colors[i][j]:<{len_ncolor}}  " + \
						f"{r[j,0]/dbox3[0]+1/2:10.8f} " + \
						f"{r[j,1]/dbox3[1]+1/2:10.8f} " + \
						f"{r[j,2]/dbox3[2]+1/2:10.8f}\n")


### write session state ovito file that visualizes the geometry
def writeOvito(ovitoFile, outGeoFile, outDatFile, win_render, win_size, frame_rate, frame_start, frame_stop, coarse_frames):

	### import ovito
	from ovito import scene
	from ovito.io import import_file
	from ovito.modifiers import LoadTrajectoryModifier
	from ovito.modifiers import ComputePropertyModifier
	from ovito.modifiers import ColorCodingModifier
	from ovito.modifiers import DeleteSelectedModifier

	### set colors
	scaf_default_color = ars.getColor('purple')
	scaf_noComp_color = ars.getColor('grey')

	### initialize pipeline
	pipeline = import_file(outGeoFile, atom_style='full')
	pipeline.add_to_scene()

	### prepare basic DNAfold scene
	pipeline = utils.setOvitoBasics(pipeline)

	### load trajectory
	traj_pipeline = import_file(outDatFile, multiple_frames=True)
	traj_mod = LoadTrajectoryModifier()
	traj_mod.source.load(outDatFile)
	pipeline.modifiers.append(traj_mod)

	### set scaffold and staple particle radii and bond widths (thin scaffold)
	pipeline.modifiers.append(ComputePropertyModifier(output_property='Radius', expressions=['(ParticleType==1)?0.6:1']))
	pipeline.modifiers.append(ComputePropertyModifier(operate_on='bonds', output_property='Width', expressions=['(@1.ParticleType==1)?1.2:2']))

	### set color gradient based on charge
	pipeline.modifiers.append(ColorCodingModifier(property='Charge', start_value=0, end_value=1, gradient=ColorCodingModifier.Viridis()))
	
	### set scaffold color to uniform default
	pipeline.modifiers.append(ComputePropertyModifier(output_property='Color', expressions=[f'(ParticleType==1)?{scaf_default_color[0]}/255:Color.R', f'(ParticleType==1)?{scaf_default_color[1]}/255:Color.G', f'(ParticleType==1)?{scaf_default_color[2]}/255:Color.B']))
	
	### neutralize color of beads with no complements
	pipeline.modifiers.append(ComputePropertyModifier(output_property='Color', expressions=[f'(Charge==-1)?{scaf_noComp_color[0]}/255:Color.R', f'(Charge==-1)?{scaf_noComp_color[1]}/255:Color.G', f'(Charge==-1)?{scaf_noComp_color[2]}/255:Color.B']))

	### add option to hide all staples
	pipeline.modifiers.append(ComputePropertyModifier(enabled=False, output_property='Selection', expressions=['ParticleType!=1']))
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

		### render 

		### write movie file
		movFile = outFold + "vis_folding_" + win_render + ".mp4"
		if frame_stop is None: frame_stop = pipeline.num_frames-1
		viewport.render_anim(size=win_size, filename=movFile, fps=frame_rate, range=[frame_start,frame_stop], every_nth=coarse_frames, alpha=True)


	### write ovito file
	scene.save(ovitoFile)
	pipeline.remove_from_scene()


################################################################################
### File Handlers

### get connectivity variables
def readConn(connFile):
	ars.checkFileExist(connFile, "connectivity")
	with open(connFile, 'rb') as f:
		params = pickle.load(f)
	strands = params['strands']
	sizes = params['sizes']
	bonds_backbone = params['bonds_backbone']
	complements = params['complements']
	n_scaf = params['n_scaf']
	nbead = params['nbead']
	circularScaf = params['circularScaf']
	scaf_shift = 0 if circularScaf else params['scaf_shift']
	return strands, sizes, bonds_backbone, complements, n_scaf, nbead, scaf_shift


################################################################################
### Calculation Managers

### average the first hybridization times across several simulations
def averageHybData(hyb_status_allSim, first_hyb_times_scaled_allSim):
	nsim = hyb_status_allSim.shape[0]
	nstep = hyb_status_allSim.shape[1]
	n_scaf = first_hyb_times_scaled_allSim.shape[1]

	### deal with hyb status
	hyb_status_avg = np.mean(hyb_status_allSim, axis=0)

	### deal with first hyb times
	first_hyb_times_scaled_avg = np.zeros(n_scaf)
	for i in range(n_scaf):
		is_hybSim = first_hyb_times_scaled_allSim[:,i] != 1
		if not any(is_hybSim):
			first_hyb_times_scaled_avg[i] = 1
		else:
			first_hyb_times_scaled_avg[i] = np.mean(first_hyb_times_scaled_allSim[is_hybSim,i])

	### results
	return hyb_status_avg, first_hyb_times_scaled_avg


### set property of scaffold beads to the complementary staple beads
def propScafToStap(prop_scaf, complements, strands, avg_type):

	### single time step
	if prop_scaf.ndim == 1:
		prop = propScafToStapSingle(prop_scaf, strands, complements, avg_type)

	### trajectory
	if prop_scaf.ndim == 2:
		nstep = prop_scaf.shape[0]
		n_ori = len(complements)
		prop = np.zeros((nstep,n_ori))
		for i in range(nstep):
			prop[i] = propScafToStapSingle(prop_scaf[i], strands, complements, avg_type)

	### result
	return prop


### calculate correlation between hybridization times (h) and product quality (q)
def propScafToStapSingle(prop_scaf, strands, complements, avg_type):
	n_scaf = len(prop_scaf)
	n_ori = len(complements)
	nstrand = max(strands)

	### initialize
	prop = np.zeros(n_ori)
	prop[:n_scaf] = prop_scaf

	### keep individually separate
	if avg_type == 'indiv':
		prop[:n_scaf] = prop_scaf
		for bi in range(n_scaf,n_ori):
			if len(complements[bi]) > 0:
				prop[bi] = prop_scaf[complements[bi][0]-1]
			else:
				print("Error: All staple beads must have scaffold complement if individually assigning scaffold to staple poperties.")
				sys.exit()

	### merge somehow
	elif avg_type == 'avg' or avg_type == 'min' or avg_type == 'max':
		prop_grouped = [ np.array([]) for si in range(nstrand) ]
		prop_grouped[0] = np.zeros(1)
		for bi in range(n_scaf):
			if len(complements[bi]) > 0:
				strand = strands[complements[bi][0]-1]
				prop_grouped[strand-1] = np.append(prop_grouped[strand-1],prop_scaf[bi])
		prop_strand = np.zeros(nstrand)
		for si in range(1,nstrand):
			if avg_type == 'avg':
				prop_strand[si] = np.mean(prop_grouped[si])
			elif avg_type == 'min':
				prop_strand[si] = np.min(prop_grouped[si])
			elif avg_type == 'max':
				prop_strand[si] = np.max(prop_grouped[si])
		for bi in range(n_scaf,n_ori):
			prop[bi] = prop_strand[strands[bi]-1]

	### error message
	else:
		print("Error: Unknown average type.\n")
		sys.exit()

	### result
	return prop


################################################################################
### Utility Functions

### get geometry data ready for visualization
def prepGeoData(r):
	n_padBox = 2

	### box diameter
	dbox3 = [ max(abs(r[:,0]))+n_padBox*2.4, max(abs(r[:,1]))+n_padBox*2.4, max(abs(r[:,2]))+n_padBox*2.72 ]
	dbox3 = [ 2*i for i in dbox3 ]

	### results
	return dbox3


### run the script
if __name__ == "__main__":
	main()
	print()

