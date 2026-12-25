"""
This is my sandbox for testing new features and ideas in the smclib library.
It is not intended for production use and may contain experimental code that
is subject to change. Use at your own risk.
"""

import smclib as smc
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

def f0(a,b,c,d):
    return a+c+(b-d)

def f1(a,b,c,d):
    return np.log(a*b)+np.sqrt(c+d)

def f2(a,b,c,d):
    return np.where(a>b,
             a+d-c*b,
             a-b+c*d/(a+b))

sim = smc.MCSim([f0, f1, f2], 10)
sim.addDistribution(smc.dist_uniform(1,1.5,rng=rng))
sim.addDistribution(smc.dist_uniform(0.3,1.7,rng=rng))
sim.addDistribution(smc.dist_uniform(-1,1,rng=rng))
sim.addDistribution(smc.dist_uniform(1.1,4,rng=rng))
sim.estimateMininumN_1D(fcn_index=2)
sim.simulate()
sim.computePDF_CDF(bins=200)
sim.plotPDF_CDF_1D_Data(fcn_indices=[2])



#############

exit()

def estimateMininumN_1D(self, fcn_index:int, minN:int=1_000,
                            maxN:int=10_000_000, batches=20,
                            maxDifference:float=5e-3,bins=200,
                            coverageIntervall=0.90):
        """
        tbd
        """

        # check if simulation object has distributions
        if len(self.distributions) <= 0:
            raise AttributeError("distributions list must not be empty.")  

        if coverageIntervall <= 0.0 or 1.0 < coverageIntervall:
            raise ValueError("coverage intervall must be 0<intervall<=1")

        Nbachtes = np.round(np.logspace(np.log2(minN), np.log2(maxN), batches, base=2))
        wmd = []
        for N in Nbachtes:
            self.simulate(N)
            self.computePDF_CDF(bins=bins)
            mi, ma, mu, md = self.getStatsPDF_1D(p=coverageIntervall,fcn_index=fcn_index)
            wmd.append((ma-mi,mu,md))

        weights = np.linspace(0,1,batches)

        weighted_wmd_means = np.array(wmd).T        
        for i,entry in enumerate(weighted_wmd_means):
            weighted_wmd_means[i] = np.sum((entry*weights)/np.sum(weights))
        
        abs_devitions_from_means = np.abs(np.array(wmd).T - weighted_wmd_means)

        plt.subplot(1,2,1)
        plt.title("real values")
        plt.semilogx(Nbachtes,wmd,marker='o',label=["width","mean","median"])
        for entry in weighted_wmd_means:
            plt.semilogx(Nbachtes,np.ones_like(Nbachtes)*entry)
        plt.grid()
        plt.legend()

        plt.subplot(1,2,2)
        plt.title("deviations")
        plt.loglog(Nbachtes,abs_devitions_from_means.T,marker='o',label=["width","mean","median"])
        plt.grid()
        plt.legend()
        plt.show()