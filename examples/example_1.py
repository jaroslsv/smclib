import smclib as smc
import numpy as np
import matplotlib.pyplot as plt

"""
Let's assume following situation:

You need to connect two parts with cylinder pins

Part 1 and 2: have each two bores 5H7 with a distance of (20 +/- 0.05)mm
Both cylinder pins are 5h6

5H7 --> 5 0/+0.012
5h6 --> 5 0/-0.008

Will there be an interferance and if so, how large will it be and how
likely will it occur? --> here comes the smclib into play

Part 1
+--> Bore 1 : d11
+--> Bore 2 : d12
+--> distance between bores : L1

Part 2
+--> Bore 1 : d21
+--> Bore 2 : d22
+--> distance between bores : L2

Diameter dylinder pin 1 : d31
Diameter dylinder pin 2 : d32

"""

# define a function for the gap
# a positive gap means that there is no interfernce and vice versa
def gap(d11,d12,L1,
        d21,d22,L2,
        d31, d32):
    return 0.5*(d11+d21+d22+d12)-d31-d32-np.abs(L1-L2)

# Create RandomState object
rng = np.random.RandomState(0)

# Set up Monte-Carlo Simulation object
sim = smc.MCSim([gap],int(1e6))

sim.addDistribution(smc.dist_uniform(5.0 ,5.0+0.012,rng)) # d11, index = 0
sim.addDistribution(smc.dist_uniform(5.0 ,5.0+0.012,rng)) # d12, index = 1
sim.addDistribution(smc.dist_uniform(20-0.05,20+0.05,rng))# L1,  index = 2

sim.addDistribution(smc.dist_uniform(5.0 ,5.0+0.012,rng)) # d21, index = 3
sim.addDistribution(smc.dist_uniform(5.0 ,5.0+0.012,rng)) # d22, index = 4
sim.addDistribution(smc.dist_uniform(20-0.05,20+0.05,rng))# L2,  index = 5

sim.addDistribution(smc.dist_uniform(5.0-0.008 ,5.0,rng)) # d31, index = 6
sim.addDistribution(smc.dist_uniform(5.0-0.008 ,5.0,rng)) # d32, index = 7

sim.simulate()
sim.computePDF_CDF(bins=100)

confidence_intervall = 0.90
index = 0
res0 = sim.getCDF_PForValue_1D(0.0,index)
res1 = sim.getCDF_PForValue_1D(np.min(sim.results[index]),index)

print(f"Probability that there will be interference {100*(res0-res1):.1f}%")

sim.plotPDF_CDF_1D_Data(fcn_indices=[0], xlabel="Gap / mm", ylabelPDF="PDF / shots", ylabelCDF="CDF", title=f"Probability distributions\nMonte-Carlo with {sim.shots} shots, with confidence intervall = {100*confidence_intervall}%\n(Distance tolerance for L1/L2 = +/- 0.05)", p_intervall=confidence_intervall)

"""
From last example we saw that the possibility is too high
for an interference. Let's test some other tolerances...
"""

half_tol = np.logspace(np.log10(0.002), np.log10(0.05),12,base=10)
print(f"\nLet's test different tolerances:")

p_interference = []

for i,tol in enumerate(half_tol):
    # update sim
    sim.updateDistribution(index=2, d=smc.dist_uniform(20-tol,20+tol,rng))
    sim.updateDistribution(index=5, d=smc.dist_uniform(20-tol,20+tol,rng))

    # simulate and compute PDF/CDF
    sim.simulate()
    sim.computePDF_CDF(bins=100)

    # get boundaries    
    res_worst_case = sim.getStatsPDF_1D(p=1.0, fcn_index=index)
    bounds = sim.getCDF_PForValue_1D([0.0, np.min(sim.results[index])],index)

    # output
    print(f"Iteration {i+1} of {len(half_tol)}", end='\r')
    p_interference.append(100*(bounds[0]-bounds[1]))

plt.figure(0)
plt.subplot(1,2,1)
plt.title("Lin-scale")
plt.plot(half_tol,p_interference,marker='x')
plt.xlabel("half tolerance / mm")
plt.ylabel("probability for interference / %")
plt.grid()

plt.subplot(1,2,2)
plt.title("Log-scale")
plt.semilogy(half_tol,p_interference,marker='x')
plt.xlabel("half tolerance / mm")
plt.ylabel("probability for interference / %")
plt.grid()

plt.show()