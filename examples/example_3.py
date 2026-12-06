import smclib as smc
import numpy as np
import matplotlib.pyplot as plt

"""
Assume you have a resistor network that follows this equation:

R_total = R1 + 1/(1/R2 + 1/R3) + 1/(2/R4)

Because you want to use normed parts you need to know
which tolerances really are required.

"""   

def R(R1, R2, R3, R4):
    return R1 + 1/(1/R2 + 1/R3) + 1/(2/R4)

# base values
R1b = 27 #ohm
R2b = 100 #ohm
R3b = 220 #ohm
R4b = 47 #ohm
base = np.array([R1b, R2b, R3b, R4b])

# tolerance classes (+/-) & relative cost of resistor type
# (only as example, not real values)
tol_cost_table = {
    0.01 : 10,
    0.05 : 3,
    0.10 : 1
}

testMatrix = np.array(smc.createTestMatrix(4,
                                           [0.01,
                                            0.05,
                                            0.10])
            ).T


# Goal: minimize 90%-deviation and minimise costs
rng = np.random.RandomState(0)

sim = smc.MCSim([R], int(5e4))
sim.addDistribution(smc.dist_uniform(R1b,R1b,rng))
sim.addDistribution(smc.dist_uniform(R2b,R2b,rng))
sim.addDistribution(smc.dist_uniform(R3b,R3b,rng))
sim.addDistribution(smc.dist_uniform(R4b,R4b,rng))


width = []
sum_of_rel_costs = []

for k, entry in enumerate(testMatrix):
    print(f"Iteration {k+1} / {len(testMatrix)}   ", end='\r')
    for i in range(len(base)):
        sim.updateDistribution(i, smc.dist_uniform(base[i]*(1-entry[i]),base[i]*(1+entry[i]),rng))
    sim.simulate()
    mi, ma, mu, med = sim.getStatsPDF_1D(p=0.90, fcn_index=0)

    width.append(ma-mi)
    sum_of_rel_costs.append(np.sum(np.array([tol_cost_table[tol] for tol in entry])))

print("\n")
max_allowable_width = 5.0 # ohm
for i in range(len(testMatrix)):
    if width[i] > max_allowable_width:
        continue
    print(f"total rel. cost: {(sum_of_rel_costs[i]):.0f}, width={width[i]:.2f}", end='\t')
    print(f"total rel. cost * width: {(sum_of_rel_costs[i]*width[i]):.1f}, tols={testMatrix[i]}")

"""
16 of 81 combinations fulfil the requirement (90 %-width <= 5 ohm).
The cheapest one (5/1/5/5 %, cost 19) is not the least precise one.
The most precise one (1/1/1/1 %) is ca. 3.4x more precise
but ca. 2.1x more expensive.
"""