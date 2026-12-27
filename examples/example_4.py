import smclib as smc
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import warnings

rng = np.random.default_rng(0)
fcn = lambda a,b,c,d : a*b+c*d*b

S = smc.MCSim([fcn],0)
S.addDistribution(smc.dist_uniform(-0.1, 0.2,rng))
S.addDistribution(smc.dist_uniform(-0.1, 0.2,rng))
S.addDistribution(smc.dist_uniform(0.15, 0.4,rng))
S.addDistribution(smc.dist_uniform(0.2, 3,rng))

# get minimum and maximum
res_min = minimize(
    fun=lambda x: fcn(x[0],x[1],x[2],x[3]),
    x0=[
        (S.distributions[0].lower_limit+S.distributions[0].upper_limit)/2,
        (S.distributions[1].lower_limit+S.distributions[1].upper_limit)/2,
        (S.distributions[2].lower_limit+S.distributions[2].upper_limit)/2,
        (S.distributions[3].lower_limit+S.distributions[3].upper_limit)/2 
    ],
    bounds=[
        (S.distributions[0].lower_limit, S.distributions[0].upper_limit),
        (S.distributions[1].lower_limit, S.distributions[1].upper_limit),
        (S.distributions[2].lower_limit, S.distributions[2].upper_limit),
        (S.distributions[3].lower_limit, S.distributions[3].upper_limit)
    ]
)
res_max = minimize(
    fun=lambda x: -fcn(x[0],x[1],x[2],x[3]),
    x0=[
        (S.distributions[0].lower_limit+S.distributions[0].upper_limit)/2,
        (S.distributions[1].lower_limit+S.distributions[1].upper_limit)/2,
        (S.distributions[2].lower_limit+S.distributions[2].upper_limit)/2,
        (S.distributions[3].lower_limit+S.distributions[3].upper_limit)/2        
    ],
    bounds=[
        (S.distributions[0].lower_limit, S.distributions[0].upper_limit),
        (S.distributions[1].lower_limit, S.distributions[1].upper_limit),
        (S.distributions[2].lower_limit, S.distributions[2].upper_limit),
        (S.distributions[3].lower_limit, S.distributions[3].upper_limit)
    ]
)
if not(res_min.success and res_max.success):
     warnings.warn("WARNING: res_min/max may not be optimal")
width = -res_max.fun - res_min.fun
plt.figure(0)
plt.plot([1000,2e7],[width,width],label="optimal solution")


Sum = 2e7   # max number of total shots
a = 1000.0     # inital number of shots
N = 110     # number of steps
# minimiser for squared sum of geometrical series
minf = lambda c : np.square(Sum-(a*(c**N-1)/(c-1)))
# d_minf = d(minf)/dc
d_minf = lambda c : (2*a*(c+c**(1+N)*(N-1)-c**N*N)*(a*(c**N-1)+Sum-c*Sum))/((c-1)**3*c)
res = minimize(fun=minf, jac=d_minf, x0=1.1, bounds=[(1.0, None)])
if not res.success:
    res = minimize(fun=minf, x0=1.1, bounds=[(1.0, None)], method='COBYLA') 
    if not res.success:
        raise RuntimeError("Could not reverse minimisation problem for obtaining 'c' in 'minf'")
c = res.x[0]
shot_steps = np.array([a*c**i for i in range(N)],dtype=int)

M = []
i = 1
for shots in shot_steps:
    S.simulate_and_append(shots)
    S.computePDF_CDF(200)
    M.append([S.shots,*S.getStatsPDF_1D(p=1.0,fcn_index=0)])
    print(f"{i} / {N}",end='\r')
    i+=1
M = np.array(M).T

plt.semilogx(M[0],M[2]-M[1],marker="x",label="sweeping")
plt.legend()
plt.grid(True)
plt.xlabel("number of shots")
plt.ylabel("distance between min and max")
plt.show(block=False)

print("You can clearly see that the deviation between two\n\
plateux is not strictly monotonic: some jumps are lower than\n\
the next one. Additionally the jump behaviour is depmendet on\n\
the seed of a rng. Therefore an optimal 'step-estimation'-method\n\
is hard to find for arbitrary functions when the critera is\n\
the span from min to max of a PDF. For those applications\n\
I recommend using analytical methods or bounded/constrained\n\
optimisation.")
input("\nPress Enter to continue...")

p=0.95
print(f"Let's continue with the width of e.g. the {100*p}% interval as\n\
a 'stop'-marker")

S.computePDF_CDF(200)
S.plotPDF_CDF_1D_Data([0],xlabel="values",block=False, p_interval=p)

S.clear(resetShots=True)
M = []
i = 1
for shots in shot_steps:
    S.simulate_and_append(shots)
    S.computePDF_CDF(200)
    M.append([S.shots,*S.getStatsPDF_1D(p=p,fcn_index=0)])
    print(f"{i} / {N}",end='\r')
    i+=1
M = np.array(M).T

print("...and now we can see that there is a\n\
convergence-like behaviour. Nevertheless, an 'abs-diff'-\n\
criterion is not sufficient in general, e.g. the first\n\
occurence below 1e-3 we got with less 1e4 shots, which\n\
is obviously too low.")

plt.figure(1)
plt.subplot(2,1,1)
plt.semilogx(M[0],M[2]-M[1],marker="x",label="sweeping")
plt.legend()
plt.grid(True)
plt.xlabel("number of shots")
plt.ylabel(f"{100*p}% interval")

plt.subplot(2,1,2)
plt.loglog(M[0],np.abs(np.diff(M[2]-M[1],prepend=0)),marker="x",label="sweeping")
plt.legend()
plt.grid(True)
plt.xlabel("number of shots")
plt.ylabel(f"abs. difference to last value")

plt.show(block=True)

# tbd mit gleitendem durchschnitt und anderen methoden + verweis auf JCGM 101:2008
# hier weitermachen