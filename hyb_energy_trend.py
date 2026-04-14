import armament as ars
import utils
import numpy as np
from scipy.stats import linregress
import matplotlib.pyplot as plt
import nupack
import sys


################################################################################
### Parameters

def main():

	### parameters
	nseq = 800
	salt = 1
	nnt_bead = 8
	T_min = 20
	T_max = 60
	nT = 5

	### random seed
	np.random.seed(42)

	### get source sequences
	m13file = "m13mp18.txt"
	with open(m13file) as f:
		m13seq = f.readlines()[0]

	### check number of sequences
	if nseq*nnt_bead > len(m13seq):
		print("Error: Too many sequences.\n")
		sys.exit()
	elif nseq < 10:
		print("Error: Should use at least 10 sequences.\n")
		sys.exit()

	### check temperature range
	if nT <= 1:
		print("Error: Need at least two temperature points.\n")
		sys.exit()

	### initialize sequence
	start = np.random.randint(len(m13seq)-nseq*nnt_bead+1)
	seqs = [None]*nseq
	for i in range(nseq):
		seqs[i] = m13seq[start+i*nnt_bead:start+(i+1)*nnt_bead]

	### initialize
	T = np.linspace(T_min,T_max,nT)
	deltaG = np.zeros((nT,nseq))

	### temperature loop
	for i in range(nT):
		modelDNA = nupack.Model(material='dna', celsius=T[i], sodium=salt)

		### sequence loop
		for j in range(nseq):

			### calculate free energy with complement
			seq_comp = getComplement(seqs[j])
			deltaG[i,j] = calcSantaLuciaNupack(seqs[j], seq_comp, modelDNA)

	### calculate trend line for complementary energies
	deltaG_med = np.median(deltaG,axis=1)
	slope, intercept = linregress(T,deltaG_med)[:2]

	### that little something extra
	ars.magicPlot()

	### plot for individual sequences
	ars.initFig("E Lines", "T [$^{\\circ}$C]", "$\\Delta G_{hyb}$ [kcal/mol]")
	ars.plotLine(T, deltaG[:,:10], "E Lines")

	### plot distribution trends
	ars.initFig("T Dists", "T [$^{\\circ}$C]", "$\\Delta G_{hyb}$ [kcal/mol]")
	ars.plotDists(deltaG, "T Dists", X=T, plotViolin=True)
	ars.plotLine(T, slope*T+intercept, "T Dists")

	### report trend line
	print("Trend line parameters:")
	print(f"slope      = {slope:.4f} kcal/mol/K")
	print(f"intercept  = {intercept:.2f} kcal/mol")

	### display
	plt.show()


################################################################################
### Utility Functions

### get complimentary sequence
def getComplement(seq):
	comp = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
	return ''.join(comp[b] for b in reversed(seq))


### calculate binding free energy from Santa Lucia parameters
def calcSantaLuciaNupack(seq1, seq2, model):
	mfe_structures = nupack.mfe(strands=[seq1,seq2], model=model)
	if len(mfe_structures) == 0: return 0
	return mfe_structures[0].energy


### run the script
if __name__ == "__main__":
	main()
	print()

