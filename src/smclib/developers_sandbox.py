import smclib as smc
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.RandomState(0)

def f0(a,b,c,d):
    return a+c+(b-d)

def f1(a,b,c,d):
    return np.log(a*b)+np.sqrt(c+d)

def f2(a,b,c,d):
    return np.where(a>b,
             a+d-c*b,
             a-b+c*d/(a+b))

sim = smc.MCSim([f0, f1, f2], 10)
sim.addDistribution(smc.dist_uniform(1,1.1,rng=rng))
sim.addDistribution(smc.dist_uniform(0.5,0.6,rng=rng))
sim.addDistribution(smc.dist_uniform(-1,1,rng=rng))
sim.addDistribution(smc.dist_uniform(5,5.3,rng=rng))
sim.estimateMininumN_1D(fcn_index=2)