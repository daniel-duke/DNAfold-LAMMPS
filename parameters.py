import armament as ars
import numpy as np
import sys

class parameters:

	### initialize
	def __init__(self, params):

		### set parameters
		self.nstep_relax = params['nstep_relax']
		self.nstep_fold = params['nstep_fold']
		self.nstep_hold = params['nstep_hold']
		self.dump_every = params['dump_every']
		self.dt = params['dt']
		self.dbox = params['dbox']
		self.T_relax = params['T_relax']
		self.T_init = params['T_init']
		self.T_final = params['T_final']
		self.ncopy_stap = params['ncopy_stap']
		self.circularScaf = params['circularScaf']
		self.scaf_shift = params['scaf_shift']
		self.reserveStap = params['reserveStap']
		self.forceBind = params['forceBind']
		self.startBound = params['startBound']
		self.seqDepHyb = params['seqDepHyb']
		self.misbinding = params['misbinding']
		self.nlevel_U = params['nlevel_U']
		self.npoint_T = params['npoint_T']
		self.debug = params['debug']
		self.nnt_bead = params['nnt_bead']
		self.sigma = params['sigma']
		self.epsilon = params['epsilon']
		self.r12_eq = params['r12_eq']
		self.k_x = params['k_x']
		self.dsLp = params['dsLp']
		self.r12_cut_hyb = params['r12_cut_hyb']
		self.U_hyb = params['U_hyb']
		self.U_hyb_max = params['U_hyb_max']
		self.U_hyb_min = params['U_hyb_min']
		self.U_mis_min = params['U_mis_min']
		self.salt = params['salt']
		self.n_scaf = 0
		self.n_stap = 0
		self.n_ori = 0
		self.nbead = 0
		self.nstrand = 0
		self.paramFlag = False

		### check dump frequency
		if self.dump_every%2 != 0:
			print("Flag: Dump frequency must be an even number (for write restart purposes), adding 1.")
			self.dump_every += 1
			self.paramFlag = True

		### check scaffold shift compatibility with circular scaffold
		if self.circularScaf and self.scaf_shift != 0:
			print("Flag: If circular scaffold, scaffold should not be shifted (to reduce ambiguity), setting scaffold shift to 0.")
			self.scaf_shift = 0
			self.paramFlag = True

		### check staple copies compatibility with forced binding
		if self.forceBind and self.ncopy_stap > 1:
			print("Flag: Multiple staple copies useless when force binding, using only 1 staple copy.")
			self.forceBind = False
			self.paramFlag = True

		### check misbinding compatibility with forced binding
		if self.forceBind and self.misbinding:
			print("Flag: Misbinding useless when force binding, removing misbinding.")
			self.misbinding = False
			self.paramFlag = True

		### check energy levels compatibility with forced binding
		if self.forceBind and self.nlevel_U > 1:
			print("Flag: Multipel energy levels useless when force binding, setting energy levels to 1.")
			self.nlevel_U = 1
			self.paramFlag = True

		### check sequence dependence compatibility with energy levels
		if self.nlevel_U == 1 and self.seqDepHyb:
			print("Flag: Sequence dependent hybridization requires more than 1 energy level, removing sequence dependence.")
			self.seqDepHyb = False
			self.paramFlag = True

		### check misbinding compatibility with sequence dependence
		if not self.seqDepHyb and self.misbinding:
			print("Flag: Misbinding requires sequence dependent hybridization, removing misbinding.")
			self.misbinding = False
			self.paramFlag = True

		### check temperature level compatibility with energy levels
		if self.nlevel_U == 1 and self.npoint_T > 1:
			print("Flag: Temperature dependenct hybridization requires more than 1 energy level, setting temperature levels to 1.")
			self.npoint_T = 1
			self.paramFlag = True

		### check temperature levels compatibility with temperature
		if self.T_init != self.T_final and self.npoint_T == 1:
			print("Flag: Temperature ramps require more than 1 hybridization temperature level, setting final temperature to initial.")
			self.T_final = self.T_init
			self.paramFlag = True

		### check temperature levels compatibility with temperature
		if self.T_init == self.T_final and self.npoint_T > 1:
			print("Flag: No need for multiple hybridization temperature levels for isothermal simulations, setting temperature levels to 1.")
			self.npoint_T = 1
			self.paramFlag = True

		### check energy levels compatibility with temperature and sequence dependence
		if self.T_init == self.T_final and not self.seqDepHyb and self.nlevel_U > 1:
			print("Flag: No need for multiple hybridization energy levels for isothermal simulations without sequence dependence, setting energy levels to 1.")
			self.nlevel_U = 1
			self.paramFlag = True

		### for nice output
		if self.paramFlag:
			print("")


	### record values
	def record(self, paramsFile, rseeds, rseeds_seq):
		with open(paramsFile, 'w') as f:

			f.write("## Parameters\n")
			f.write(f"nstep_relax       {self.nstep_relax:0.0f}\n")
			f.write(f"nstep_fold        {self.nstep_fold:0.0f}\n")
			f.write(f"nstep_hold        {self.nstep_hold:0.0f}\n")
			f.write(f"dump_every        {self.dump_every:0.0f}\n")
			f.write(f"dt [ns]           {self.dt}\n")
			f.write(f"dbox [nm]         {self.dbox:0.2f}\n")
			f.write(f"T_relax [C]       {self.T_relax}\n")
			f.write(f"T_init [C]        {self.T_init}\n")
			f.write(f"T_final [C]       {self.T_final}\n")
			f.write(f"ncopy_stap        {self.ncopy_stap}\n")
			f.write(f"circularScaf      {self.circularScaf}\n")
			f.write(f"scaf_shift        {self.scaf_shift}\n")
			f.write(f"reserveStap       {self.reserveStap}\n")
			f.write(f"forceBind         {self.forceBind}\n")
			f.write(f"startBound        {self.startBound}\n")

			f.write("\n## Hybridization\n")
			f.write(f"seqDepHyb         {self.seqDepHyb}\n")
			f.write(f"misbinding        {self.misbinding}\n")
			f.write(f"nlevel_U          {self.nlevel_U}\n")
			f.write(f"npoint_T          {self.npoint_T}\n")
			f.write(f"U_hyb [kcal]      {self.U_hyb:0.2f}")
			if self.nlevel_U > 1 or self.npoint_T > 1:
				f.write(" (unused)")
			f.write("\n")

			f.write(f"U_hyb_max [kcal]  {self.U_hyb_max:0.2f}")
			if self.nlevel_U == 1:
				f.write(" (unused)")
			f.write("\n")

			f.write(f"U_hyb_min [kcal]  {self.U_hyb_min:0.2f}")
			if self.nlevel_U == 1:
				f.write(" (unused)")
			f.write("\n")

			f.write(f"U_mis_min [kcal]  {self.U_mis_min:0.2f}")
			if not self.misbinding:
				f.write(" (unused)")
			f.write("\n")
			
			f.write("\n## Random Seeds\n")
			f.write(f"rseeds            {ars.compressArr(rseeds)}\n")
			f.write(f"rseeds_seq        {ars.compressArr(rseeds_seq)}\n")


