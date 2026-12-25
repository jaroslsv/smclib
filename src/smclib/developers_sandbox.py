"""
This is my sandbox for testing new features and ideas in the smclib library.
It is not intended for production use and may contain experimental code that
is subject to change. Use at your own risk.
"""

import smclib as smc
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

S = smc.MCSim([
    (lambda x,y:x),
    (lambda x,y : np.array([x*y,x+y,x,y]))
    ],0)
S.addDistribution(smc.dist_uniform_points_in_circle(1.0,rng))

Ni = np.linspace(10_000, 1_000_000, 10)
max_v = []
min_v = []
mu_v = []
for n in Ni:
    S.simulate_and_append(int(n))
    mi, ma, mu, md = S.getStatsPDF_1D(1.0,0)
    max_v.append(ma)
    min_v.append(mi)
    mu_v.append(mu)
    print(f"{S.shots}")

S.plotPDF_CDF_2D_Data(1,(2,3))