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