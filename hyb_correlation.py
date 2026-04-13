import armament as ars
import utils
import argparse
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn.linear_model import LassoCV
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pickle
import sys
import os

## Description
# this script reads a batch of DNAfold trajectories and calculates the correlation
  # of the staple hybridization times with some measure of the final product
  # quality (for now, either crystallinity or final number of bound staples).
# this script will only work if "backend_basics.py" has already been run for
  # the given simulation (requires a populated "analysis" folder).
# misbonds are not counted as hybridizations.
# the hybridization / product quality correlation (hybCorr) is a rather simple
  # concept when applied to individual beads; however, when extracting a
  # single correlation value for each strand, there are several options.
  # First, there are the options where some "composite" hyb time is calculed
  # for each strand, then this value is correlated with the product quality.
  # This composite value can be either the average, earliest, or latest of
  # the hyb times of the component beads. Second, there are the options where
  # the correlation is calulated for each component bead, then some
  # "composite" correlation is calculated. This composite value can be either 
  # the average or the max (absolute value) correlation.


################################################################################
### Parameters

def main():

	### get arguments
	parser = argparse.ArgumentParser()
	parser.add_argument('--copiesFile',		type=str, default=None,			help='name of copies file (first column - simulation folder names)')	
	parser.add_argument('--cadFile',		type=str, default=None,			help='if using cadnano positions, name of caDNAno file')
	parser.add_argument('--oxFiles',		type=str, nargs=2,				help='if using oxdna positions, name of topology and configuration files')
	parser.add_argument('--geoFile',		type=str, default=None,			help='if using lammps positions, name of geometry file')
	parser.add_argument('--nstep-skip',		type=float, default=0,			help='if not loading results, number of recorded initial steps to skip')
	parser.add_argument('--coarse-time',	type=int, default=1,			help='if not loading results, coarse factor for time steps')
	parser.add_argument('--loadResults',	action='store_true',			help='whether to load the results from a pickle file')
	parser.add_argument('--nstep-max',		type=float, default=0,			help='max number of extracted steps to use, excluding initial frame (0 for all)')
	parser.add_argument('--tail',			type=float, default=0,			help='time (in seconds) at end of simulation to use for calculating final product quality (defaults to last step)')
	parser.add_argument('--corr-var',		type=str, default='final_S',	help='what to correlate with the strands (final_S, final_n_hyb)')
	parser.add_argument('--corr-type',		type=str, default='hyb_last',	help='how to average correlation across strand (hyb_avg, hyb_first, hyb_last, corr_avg, corr_max')
	parser.add_argument('--report',			type=str, default=None,			help='what staple results to report (staple, corr, all)')
	parser.add_argument('--doML',			action='store_true',			help='whether to attempt using machine learning to uncover correlations')
	parser.add_argument('--noOvito',		action='store_true',			help='whether to write ovito session state file')

	### set arguments
	args = parser.parse_args()
	copiesFile = args.copiesFile
	cadFile = args.cadFile
	oxFiles = args.oxFiles
	geoFile = args.geoFile
	nstep_skip = int(args.nstep_skip)
	coarse_time = args.coarse_time
	loadResults = args.loadResults
	nstep_max = int(args.nstep_max)
	tail = args.tail
	corr_var = args.corr_var
	corr_type = args.corr_type
	report = args.report
	doML = args.doML
	noOvito = args.noOvito
	paramFlag = False

	### check arguments
	if copiesFile is None and not loadResults:
		print("Error: Copies file required if not loading results.")
		sys.exit()
	if tail == parser.get_default('tail'):
		print("Flag: Using default tail (last step only), which may not be ideal.")
		paramFlag = True

	### check position source
	source_r = utils.getPositionSource(cadFile, oxFiles, geoFile)


################################################################################
### Heart

	### results file
	resFile = "analysis/hyb_correlation_results.pkl"

	### read data and calculate results
	if not loadResults:

		### get simulation folders
		simFolds, nsim = utils.getSimFolds(copiesFile)

		### get pickled data
		connFile = simFolds[0] + "analysis/connectivity_vars.pkl"
		strands, sizes, bonds_backbone, complements, n_scaf, nbead, scaf_shift = readConn(connFile)

		### check steps per frame consistency
		steps_per_frame = utils.checkStepsPerFrameSame(simFolds, "analysis/hyb_status.dat", isHyb=True)

		### get minimum number of steps
		nstep_allSim = np.zeros(nsim,dtype=int)
		for i in range(nsim):
			datFile = simFolds[i] + "analysis/trajectory_centered.dat"
			nstep_allSim[i] = ars.getNstep(datFile, nstep_skip, coarse_time)
		nstep_min = int(min(nstep_allSim))
		nstep_use = nstep_min if nstep_max == 0 else min([nstep_min,nstep_max+1])

		### loop through simulations
		first_hyb_times_scaled_allSim = np.zeros((nsim,n_scaf))
		n_hyb_frac_allSim = np.zeros((nsim,nstep_use))
		S_allSim = np.zeros((nsim,nstep_use))
		for i in range(nsim):

			### calculate hyb times
			hybFile = simFolds[i] + "analysis/hyb_status.dat"; print()
			hyb_status = utils.readHybStatus(hybFile, sizes, nstep_skip, coarse_time, nstep_max=nstep_use, n_read=n_scaf)
			first_hyb_times_scaled_allSim[i] = utils.calcFirstHybTimes(hyb_status, n_scaf)
			n_hyb_frac_allSim[i] = np.sum(hyb_status==1,axis=1)/n_scaf

			### calculate crystallinity
			datFile = simFolds[i] + "analysis/trajectory_centered.dat"
			points, _, dbox = ars.readAtomDump(datFile, nstep_skip, coarse_time, bdis=list(range(1,n_scaf+1)), nstep_max=nstep_use)
			S_allSim[i] = utils.calcCrystallinity(points, dbox)

		### store results
		with open(resFile, 'wb') as f:
			pickle.dump([first_hyb_times_scaled_allSim, n_hyb_frac_allSim, S_allSim, strands, bonds_backbone, complements, n_scaf, scaf_shift, steps_per_frame], f)

	### load results
	else:
		cucumber = ars.unpickle(resFile, [2,2,2,1,2,2,0,0,0])
		[first_hyb_times_scaled_allSim, n_hyb_frac_allSim, S_allSim, strands, bonds_backbone, complements, n_scaf, scaf_shift, steps_per_frame] = cucumber

		### trim steps
		nstep_pkl = S_allSim.shape[1]
		nstep_use = nstep_pkl if nstep_max == 0 else min([nstep_pkl,nstep_max+1])
		first_hyb_times_scaled_allSim = first_hyb_times_scaled_allSim[:,:nstep_use]
		n_hyb_frac_allSim = n_hyb_frac_allSim[:,:nstep_use]
		S_allSim = S_allSim[:,:nstep_use]


################################################################################
### Results

	### print simulation length
	print(f"\nSimulation length: {nstep_use*utils.getTimeStep(steps_per_frame):.2f} seconds")

	### select product quality variable for hybridization correlation
	nstep_skip = max([0, nstep_use - (int(tail/utils.getTimeStep(steps_per_frame))+1) ])
	if corr_var == 'final_n_hyb':
		product_quality = np.mean(n_hyb_frac_allSim[:,nstep_skip:nstep_use],axis=1)
	elif corr_var == 'final_S':
		product_quality =  np.mean(S_allSim[:,nstep_skip:nstep_use],axis=1)
	else:
		print("Error: Unknown correlation variable.\n")
		sys.exit()

	### calculate and visualize correlation
	hybCorr, hybCorr_strand, ht_strand = calcHybCorr(first_hyb_times_scaled_allSim, product_quality, strands, complements, corr_type)
	
	### get position data
	if source_r == 'cadnano':
		r = utils.initPositionsCaDNAno(cadFile, scaf_shift)[0]
	elif source_r == 'oxdna':
		r = utils.initPositionsOxDNA(cadFile, oxFiles[0], oxFiles[1], scaf_shift)[0]
	elif source_r == 'lammps':
		r = ars.readGeo(geoFile)[0]

	### prepare position data
	r, charges, dbox3 = prepGeoData(r, strands, complements, hybCorr, hybCorr_strand)

	### write geometry and ovito files
	outGeoFile = "analysis/geometry_hybCorr.in"
	ars.writeGeo(outGeoFile, dbox3, r, types=strands, charges=charges, bonds=bonds_backbone)
	if not noOvito:
		ovitoFile = "analysis/vis_hybCorr.ovito"
		writeOvito(ovitoFile, outGeoFile)

	### report correlations
	if report is not None:

		### values
		staple_labels = np.arange(2,max(strands)+1)
		sorted_results = sorted(zip(hybCorr_strand[1:],staple_labels), reverse=True)
		print("\nCorrelation by strand:")
		for corr, s in sorted_results:
			if report == 'staple':
				print(f"{s:2.0f}")
			elif report == 'corr':
				print(f"{corr:0.4f}")
			elif report == 'all':
				print(f"Strand {s:2.0f}: {corr:0.4f}")
			else:
				print("Error: unknown values to report.\n")
				sys.exit()

		### statistics
		plotCorrHist(first_hyb_times_scaled_allSim, product_quality, strands, complements, corr_type)

	### machine learning
	if doML:
		linReg(ht_strand,product_quality)
		lasso(ht_strand,product_quality)
		linRegPCA(ht_strand,product_quality)
		lassoPCA(ht_strand,product_quality)
		mlp(ht_strand,product_quality)

	### display
	if report is not None or doML:
		plt.show()

	### parameter warning
	if paramFlag:
		print("\n!!! Warning !!!")
		print("At least one flag was raised when setting parameters.")


################################################################################
### Plotters

### plot histogram of hybridization correlations
def plotCorrHist(first_hyb_times_scaled_allSim, product_quality, strands, complements, corr_type):

	### actual correlation
	hybCorr_strand = calcHybCorr(first_hyb_times_scaled_allSim, product_quality, strands, complements, corr_type)[1]

	### random correlation
	nrand = 100
	nstrand = max(strands)
	hybCorr_strand_rand = np.zeros((nrand,nstrand))
	for i in range(nrand):
		np.random.shuffle(product_quality)
		hybCorr_strand_rand[i] = calcHybCorr(first_hyb_times_scaled_allSim, product_quality, strands, complements, corr_type)[1]
	hybCorr_strand_rand = hybCorr_strand_rand.reshape(nrand*nstrand)

	### plot
	nbin = 10
	Alim = [-1,1]
	ars.magicPlot()
	ars.plotHist(hybCorr_strand,      figLabel="Corr Hist", nbin=nbin, Alim_bin=Alim, useDensity=True, label="Original Data")
	ars.plotHist(hybCorr_strand_rand, figLabel="Corr Hist", nbin=nbin, Alim_bin=Alim, useDensity=True, plotBins=False, plotLine=True, color='k', label="Randomized")
	plt.legend()


### write session state vito file that visualizes the geometry
def writeOvito(ovitoFile, outGeoFile):

	### import ovito
	from ovito import scene
	from ovito.io import import_file
	from ovito.modifiers import ComputePropertyModifier
	from ovito.modifiers import ColorCodingModifier
	from ovito.modifiers import DeleteSelectedModifier

	### initialize pipeline
	pipeline = import_file(outGeoFile, atom_style="full")
	pipeline.add_to_scene()

	### prepare basic DNAfold scene
	pipeline = utils.setOvitoBasics(pipeline)

	### set scaffold and staple particle radii and bond widths (thin scaffold)
	pipeline.modifiers.append(ComputePropertyModifier(output_property='Radius', expressions=['(ParticleType==1)?0.6:1']))
	pipeline.modifiers.append(ComputePropertyModifier(operate_on='bonds', output_property='Width', expressions=['(@1.ParticleType==1)?1.2:2']))

	### set color gradient based on charge
	pipeline.modifiers.append(ColorCodingModifier(property='Charge', start_value=-1, end_value=1, gradient=ColorCodingModifier.BlueWhiteRed()))
	
	### set scaffold color to white
	pipeline.modifiers.append(ComputePropertyModifier(output_property='Color', expressions=['(ParticleType==1)?1:Color.R', '(ParticleType==1)?1:Color.G', '(ParticleType==1)?1:Color.B']))

	### add option to hide all staples
	pipeline.modifiers.append(ComputePropertyModifier(enabled=False, output_property='Selection', expressions=['ParticleType!=1']))
	pipeline.modifiers.append(DeleteSelectedModifier())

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

### calculate correlation between hybridization times (h) and product quality (q)
def calcHybCorr(ht, pq, strands, complements, corr_type):
	nsim = ht.shape[0]
	n_scaf = ht.shape[1]
	nstrand = max(strands)
	ht_strand = np.zeros((nsim,nstrand))
	corr_strand = np.zeros(nstrand)

	### correlation by bead
	corr = np.zeros(n_scaf)
	for bi in range(n_scaf):
		if len(set(ht[:,bi])) != 1:
			corr[bi] = np.corrcoef(ht[:,bi],pq)[0,1]

	### group correlation by strands, pre-correlation methods
	ht_grouped = [ np.zeros((nsim,0)) for i in range(nstrand) ]
	ht_grouped[0] = np.zeros((nsim,1))
	for bi in range(n_scaf):
		if len(complements[bi]) > 0:
			strand = strands[complements[bi][0]-1]
			A = ht_grouped[strand-1]
			B = ht[:,bi].reshape(nsim,1)
			ht_grouped[strand-1] = np.concatenate((A,B),axis=1)
	for si in range(1,nstrand):
		if corr_type == 'hyb_avg':
			ht_strand[:,si] = np.mean(ht_grouped[si],axis=1)
		elif corr_type == 'hyb_first':
			ht_strand[:,si] = np.min(ht_grouped[si],axis=1)
		elif corr_type == 'hyb_last':
			ht_strand[:,si] = np.max(ht_grouped[si],axis=1)
		if corr_type == 'hyb_avg' or corr_type == 'hyb_first' or corr_type == 'hyb_last':
			if len(set(ht_strand[:,si])) != 1:
				corr_strand[si] = np.corrcoef(ht_strand[:,si],pq)[0,1]

	### group correlation by strands, post-correlation methods
	if corr_type == 'corr_avg' or corr_type == 'corr_max':
		corr_grouped = [ [] for si in range(nstrand) ]
		corr_grouped[0] = [0]
		for bi in range(n_scaf):
			if len(complements[bi]) > 0:
				strand = strands[complements[bi][0]-1]
				corr_grouped[strand-1].append(corr[bi])
		if corr_type == 'corr_avg':
			corr_strand = np.array([ np.mean(corr_grouped[si]) for si in range(nstrand) ])
		elif corr_type == 'corr_max':
			for si in range(nstrand):
				if all(c > 0 for c in corr_grouped[si]):
					corr_strand[si] = max(corr_grouped[si])
				elif all(c < 0 for c in corr_grouped[si]):
					corr_strand[si] = min(corr_grouped[si])
				else:
					corr_strand[si] = 0

	### error message
	elif corr_type != 'hyb_avg' and corr_type != 'hyb_first' and corr_type != 'hyb_last':
		print("Error: Unknown correlation type.\n")
		sys.exit()

	### results
	return corr, corr_strand, ht_strand


################################################################################
### Machine Learning

### boring
def linReg(X, y):

	# Train-test split
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

	# Fit Linear Regression model
	model = LinearRegression()
	model.fit(X_train, y_train)

	# Predict and evaluate
	y_pred = model.predict(X_test)
	mse = mean_squared_error(y_test, y_pred)
	r2 = r2_score(y_test, y_pred)

	# Metrics
	print(f"\nLinear Regression Performance:")
	print(f"Mean Squared Error (MSE): {mse:0.4f}")
	print(f"R-squared (R²): {r2:0.4f}")

	# Plot predicted vs actual
	ars.magicPlot()
	plt.figure("Lin Reg")
	plt.scatter(y_test, y_pred)
	plt.xlabel("True values")
	plt.ylabel("Predicted values")
	plt.title("Linear Regression: Test Set Predictions")
	plt.grid(True)


### giddy up
def lasso(X, y):

	# Train-test split
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

	# Fit Lasso Regression model
	lasso = Lasso(alpha=0.1)
	lasso.fit(X_train, y_train)

	# Predict and evaluate
	y_pred = lasso.predict(X_test)
	mse = mean_squared_error(y_test, y_pred)
	r2 = r2_score(y_test, y_pred)

	# Metrics
	print(f"\nLasso Performance:")
	print(f"Mean Squared Error (MSE): {mse:0.4f}")
	print(f"R-squared (R²): {r2:0.4f}")
	print(f"Best alpha: {lasso.alpha:0.4f}")

	# Plot predicted vs actual
	ars.magicPlot()
	plt.figure("Lasso")
	plt.scatter(y_test, y_pred)
	plt.xlabel("True values")
	plt.ylabel("Predicted values")
	plt.title("Lasso Regression: Test Set Predictions")
	plt.grid(True)


### less boring
def linRegPCA(X, y):

	# Train-test split
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

	# Apply PCA (retain 95% variance)
	pca = PCA(n_components=0.95)
	X_train_pca = pca.fit_transform(X_train)
	X_test_pca = pca.transform(X_test)

	# Fit Linear Regression on PCA-transformed data
	model = LinearRegression()
	model.fit(X_train_pca, y_train)

	# Predict and evaluate
	y_pred = model.predict(X_test_pca)
	mse = mean_squared_error(y_test, y_pred)
	r2 = r2_score(y_test, y_pred)

	# Metrics
	print(f"\nLinear Regression with PCA Performance:")
	print(f"Mean Squared Error (MSE): {mse:0.4f}")
	print(f"R-squared (R²): {r2:0.4f}")
	print(f"Number of PCA components used: {pca.n_components_}")

	# Plot predicted vs actual
	ars.magicPlot()
	plt.figure("Lin Reg PCA")
	plt.scatter(y_test, y_pred)
	plt.xlabel("True values")
	plt.ylabel("Predicted values")
	plt.title("Linear Regression with PCA: Test Set Predictions")
	plt.grid(True)


### straight exciting
def lassoPCA(X, y):

	# Train-test split
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

	# Apply PCA (retain 95% of variance or manually pick n_components)
	pca = PCA(n_components=0.95)
	X_train_pca = pca.fit_transform(X_train)
	X_test_pca = pca.transform(X_test)

	# Lasso with cross-validation to select best alpha
	lasso = LassoCV(cv=5, random_state=42).fit(X_train_pca, y_train)

	# Predict and evaluate
	y_pred = lasso.predict(X_test_pca)
	mse = mean_squared_error(y_test, y_pred)
	r2 = r2_score(y_test, y_pred)

	# Metrics
	print(f"\nLasso with PCA Performance:")
	print(f"Mean Squared Error (MSE): {mse:0.4f}")
	print(f"R-squared (R²): {r2:0.4f}")
	print(f"Number of PCA components used: {pca.n_components_}")
	print(f"Best alpha: {lasso.alpha_:0.4f}")

	# Plot predicted vs actual
	ars.magicPlot()
	plt.figure("Lasso PCA")
	plt.scatter(y_test, y_pred)
	plt.xlabel("True values")
	plt.ylabel("Predicted values")
	plt.title("Lasso Regression with PCA: Test Set Predictions")
	plt.grid(True)


### absolutely thrilling
def mlp(X, y):

	# Train-test split
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

	# Train MLP
	mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu', max_iter=1000, random_state=42)
	mlp.fit(X_train, y_train)

	# Predict and evaluate
	y_pred = mlp.predict(X_test)
	mse = mean_squared_error(y_test, y_pred)
	r2 = r2_score(y_test, y_pred)

	# Metrics
	print(f"\nMPL Performance:")
	print(f"MSE: {mse:0.4f}")
	print(f"R²: {r2:0.4f}")

	# Plot predicted vs actual
	ars.magicPlot()
	plt.figure("MLP")
	plt.scatter(y_test, y_pred)
	plt.xlabel("True Values")
	plt.ylabel("Predicted Values")
	plt.title("MLP Regression: Test Set Predictions")
	plt.grid(True)


################################################################################
### Utility Functions

### get geometry data ready for visualization
def prepGeoData(r, strands, complements, hybCorr, hybCorr_strand):
	n_ori = len(strands)
	n_scaf = sum(strands==1)
	n_padBox = 2

	### assign charge
	charges = np.zeros(n_ori)
	charges[:n_scaf] = hybCorr
	for bi in range(n_scaf,n_ori):
		charges[bi] = hybCorr_strand[strands[bi]-1]

	### box diameter
	dbox3 = [ max(abs(r[:,0]))+n_padBox*2.4, max(abs(r[:,1]))+n_padBox*2.4, max(abs(r[:,2]))+n_padBox*2.72 ]
	dbox3 = [ 2*i for i in dbox3 ]

	### results
	return r, charges, dbox3


### run the script
if __name__ == "__main__":
	main()
	print()

