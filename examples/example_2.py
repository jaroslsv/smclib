import smclib as smc
import numpy as np
import matplotlib.pyplot as plt

"""
angle 'a' is absolute, angle 'b' is relative to 'a'

pt = x0 + L1 * (cos(a), sin(a)) + L2 * (cos(a+b), sin(a+b))

x0 = vector of initial position
L1 = (0.50 +/- 0.01)m
L2 = (0.38 +/- 0.01)m
a  = (0 +/- 1) deg
b  = (0 +/- 1) deg
"""

def fcn(x0, y0, L1, L2, a, b):
    a = np.deg2rad(a)
    b = np.deg2rad(b)
    return np.array([x0, y0]) + np.array([L1*np.cos(a), L1*np.sin(a)]) + np.array([L2*np.cos(a+b), L2*np.sin(a+b)])

rng = np.random.RandomState(0)
sim = smc.MCSim([fcn],int(1e7))
sim.addDistribution(smc.dist_uniform_points_in_circle(0.01,rng)) # x0, y0
sim.addDistribution(smc.dist_uniform(0.5-0.01,0.5+0.01,rng)) # L1
sim.addDistribution(smc.dist_uniform(0.38-0.01,0.38+0.01,rng)) # L2
sim.addDistribution(smc.dist_normal(0.0, 1.0, rng)) # a
sim.addDistribution(smc.dist_normal(0.0, 1.0, rng)) # b
sim.simulate()
sim.computePDF_CDF()
sim.plotPDF_CDF_2D_Data(0,(0,1),
                        xlabel="x / m", ylabel="y / m",
                        title="Position heatmap",p_contours=(0.5,0.9),
                        cbarlabel="counts / m^2") 