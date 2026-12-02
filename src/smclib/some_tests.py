import smclib as smc
import numpy as np
import matplotlib.pyplot as plt
import time

rng = np.random.RandomState(0)

### TEST 0
a = np.linspace(-5,10,19)
b = 5.314
res = smc.__getIndexInListFromValue__(b,a)

### TEST 1
tmp0 = smc.dist_uniform(-10,10,rng)
tmp0.distribute(100000)
counts0, bins0 = np.histogram(tmp0.distribution,bins=100)
#print((counts0,bins0))

tmp1 = smc.dist_normal(0,3,rng)
tmp1.distribute(100000)
counts1, bins1 = np.histogram(tmp1.distribution,bins=100)
#print((counts1,bins1))

plt.stairs(counts0,bins0)
plt.stairs(counts1,bins1)
plt.show()

### TEST 2
tmp2 = smc.dist_uniform_points_in_circle(10,rng, (10,-50))
tmp2.distribute(2000)
plt.plot(tmp2.distribution[0],tmp2.distribution[1],linewidth=0, marker='o',markersize=0.4)
plt.grid()
plt.show()

### TEST 3
def fcn0(a,b,c,d):
    return np.abs(a)*d+c*b+(a-c)**2

def fcn1(a,b,c,d):
    return np.array([
        a-b/c+d,
        c*d+a, 
        a+b+c+d
    ])

def fcn2(a,b,c,d):
    return np.linalg.norm(np.array([a-c,b-d]),ord=2,axis=0)

rng = np.random.RandomState(0)
sim = smc.MCSim([fcn0, fcn1, fcn2], int(1e3))
sim.addDistribution(smc.dist_uniform_points_in_circle(0.1,rng,(0,0),"Pts 1")) # a,b
sim.addDistribution(smc.dist_uniform_points_in_circle(0.1,rng,(0,5),"Pts 2")) # c,d
#sim.addDistribution(smc.dist_uniform(0.1,0.2,rng))
#sim.addDistribution(smc.dist_uniform(0.1,0.2,rng))
#sim.addDistribution(smc.dist_uniform(2.1,3.0,rng))
#sim.addDistribution(smc.dist_uniform(-2,-1,rng))
#sim.simulate(append=True)
#sim.computePDF_CDF(bins=200)
#sim.simulate(append=True,N=200)


p=0.8
idx = 0
N = [1e3, 1e4, 1e5, 1e6, 4e6, 5e6]

t0_0 = time.time()
mins, maxs = [], []
for n in N:    
    sim.simulate(N=n,append=True)
    sim.computePDF_CDF(bins=200)
    ret = sim.getStatsPDF_1D(p, idx)
    mins.append(ret[0])
    maxs.append(ret[1])
t0_1 = time.time()

N=np.cumsum(N)

plt.figure(0)
plt.subplot(2,1,1)
plt.semilogx(N, mins, marker='o')
plt.grid()
plt.subplot(2,1,2)
plt.semilogx(N, maxs, marker='o')
plt.grid()
plt.show(block=False)

rng = np.random.RandomState(0)
sim = smc.MCSim([fcn0, fcn1, fcn2], int(1e3))
sim.addDistribution(smc.dist_uniform_points_in_circle(0.1,rng,(0,0),"Pts 1")) # a,b
sim.addDistribution(smc.dist_uniform_points_in_circle(0.1,rng,(0,5),"Pts 2")) # c,d


t1_0 = time.time()
mins, maxs = [], []
for n in N:    
    sim.simulate(N=n)
    sim.computePDF_CDF(bins=200)
    ret = sim.getStatsPDF_1D(p, idx)
    mins.append(ret[0])
    maxs.append(ret[1])
t1_1 = time.time()
print(f"V0 = {t0_1-t0_0}")
print(f"V1 = {t1_1-t1_0}")

plt.figure(1)
plt.subplot(2,1,1)
plt.semilogx(N, mins, marker='o')
plt.grid()
plt.subplot(2,1,2)
plt.semilogx(N, maxs, marker='o')
plt.grid()
plt.show()



sim.plotPDF_CDF_1D_Data(fcn_indices=[idx], title="El Titel", p_intervall=p, xlabel="x-axis",ylabelPDF="PDF / Counts", ylabelCDF="CDF")

pass