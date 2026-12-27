import numpy as np
import pytest
import smclib as smc
from scipy.special import erfc

def CDF_normal(x, mu, sig):
    # P(X<=x) of N(mu, sig) --> erfc((mu-x)/(sig*sqrt(2)))/2, erfc := 1-erf
    # with mu=mean, sig=standard deviation
    return erfc((mu-x)/(sig*np.sqrt(2)))/2

seeds = [0,1,2,3,4]

@pytest.mark.parametrize("seed", seeds)
def test_getValueForCDF_P_1D(seed):
    atol = 5e-3
    rng = np.random.default_rng(seed)
    
    S = smc.MCSim(fcns=[lambda a:a], shots=int(15e6))
    
    S.addDistribution(smc.dist_uniform(-2, 8,rng=rng))
    S.simulate()
    assert np.isclose(S.getValueForCDF_P_1D(p=0.2,fcn_index=0), 0.0, atol=atol)

    mu = -3.31
    sig = 2.15
    v = -1.0
    S.updateDistribution(0,smc.dist_normal(mu,sig,rng))
    assert int(15e6) == S.shots
    S.simulate()
    assert np.isclose(
        S.getValueForCDF_P_1D(p=CDF_normal(v,mu,sig),fcn_index=0),
        v,
        atol=atol
    )

@pytest.mark.parametrize("seed", seeds)
def test_getCDF_PForValue_1D(seed):
    atol = 4e-4
    rng = np.random.default_rng(seed)

    S = smc.MCSim(fcns=[lambda a:a], shots=int(15e6))

    S.addDistribution(smc.dist_uniform(-2, 8,rng=rng))
    S.simulate()
    assert np.isclose(
        S.getCDF_PForValue_1D(1.0,0)-S.getCDF_PForValue_1D(0.0,0),
        0.1,
        atol=atol
    )

    mu = -3.31
    sig = 2.15
    S.updateDistribution(0,smc.dist_normal(mu,sig,rng))
    assert int(15e6) == S.shots
    S.simulate()    
    
    assert np.isclose(
        S.getCDF_PForValue_1D(-1,0),
        CDF_normal(-1,mu,sig),
        atol=atol
    )

@pytest.mark.parametrize("seed", seeds)
def test_worst_best_mean_from_uniform_dists(seed):   
    rng = np.random.default_rng(seed)    
    f = lambda a,b,c: a + b + c

    a = (10.15, 10.2)
    b = (3.75, 3.80)
    c = (0.05, 0.06)

    sim = smc.MCSim([f], int(15e6))
    sim.addDistribution(smc.dist_uniform(a[0], a[1], rng)) # a
    sim.addDistribution(smc.dist_uniform(b[0], b[1], rng)) # b
    sim.addDistribution(smc.dist_uniform(c[0], c[1], rng)) # c
    sim.simulate()

    f_max = a[1] + b[1] + c[1]
    f_min = a[0] + b[0] + c[0]

    tol = 1e-3

    print(f"\nTest: worst, best and mean from uniform distributions")
    print(f"Seed: {seed}")
    print(f"Maximum: {sim.results[0].max()}, Expected: {f_max}, deviation: {sim.results[0].max() - f_max}")
    print(f"Minimum: {sim.results[0].min()}, Expected: {f_min}, deviation: {sim.results[0].min() - f_min}")
    print(f"Mean: {sim.results[0].mean()}, Expected: {(f_max + f_min)/2}, deviation: {sim.results[0].mean() - (f_max + f_min)/2}")

    assert np.isclose(sim.results[0].max(), f_max, atol=tol) # check if the maximum is correct
    assert np.isclose(sim.results[0].min(), f_min, atol=tol) # check if the minimum is correct
    assert np.isclose(sim.results[0].mean(), (f_max + f_min)/2, atol=tol) # check if the mean is correct
    assert np.where(sim.results[0] > f_max, 1, 0).sum() == 0 # check if there are no values greater than the maximum   
    assert np.where(sim.results[0] < f_min, 1, 0).sum() == 0 # check if there are no values less than the minimum

@pytest.mark.parametrize("seed", seeds)
def test_uniform_pts_in_circle(seed):
    rng = np.random.default_rng(seed)

    N_points = int(1e7)
    rtol = 0.001
    diameter = 100
    R = diameter / 2
    r = np.sqrt(R**2 / 2)

    print(f"\nTest uniform_pts_in_circle")
    print(f"Seed: {seed}")

    dist = smc.dist_uniform_points_in_circle(
        diameter=diameter,
        rng=rng)
    dist.distribute(N_points)

    radii = np.linalg.norm(dist.distribution,ord=2,axis=0)

    # all points within the circle
    assert np.sum(np.where(radii<=R,1,0)) == N_points

    # points evenly distributed #1
    # radial distribution
    pts_0_r = np.sum(np.where(radii <= r,1,0))
    pts_0_R = np.sum(np.where(radii <= R,1,0))
    tmp = np.abs((pts_0_R - pts_0_r) - N_points / 2)
    print(f"Radial distribution difference: {tmp} of {N_points} points --> uneven = {(100*tmp/N_points)}%")
    assert tmp <= N_points * rtol

    # points evenly distributed #2
    # comparing number of pts in quadrants
    pts_q12 = np.sum(np.where(dist.distribution[1] >= 0, 1, 0))
    pts_q23 = np.sum(np.where(dist.distribution[0] <= 0, 1, 0))
    pts_q34 = np.sum(np.where(dist.distribution[1] <= 0, 1, 0))
    pts_q41 = np.sum(np.where(dist.distribution[0] >= 0, 1, 0))
    tmp = np.abs([pts_q12-pts_q34,pts_q23-pts_q41]).max()
    print(f"quadrants distribution difference: {tmp} of {N_points} points --> uneven = {(100*tmp/N_points)}%")
    assert tmp < N_points * rtol

def test_check_translation_circ_dist():
    z = (-2.55, 3.91)
    dist = smc.dist_uniform_points_in_circle(
        diameter=0.0,
        rng=np.random.default_rng(),
        zero=z)
    dist.distribute(10)
    assert np.allclose(dist.distribution[0],z[0])
    assert np.allclose(dist.distribution[1],z[1]) 

@pytest.mark.parametrize("seed", seeds)
def test_distributions_updateFunction_statistics(seed):
    atol = 1e-3
    fcn = lambda a : a

    sim = smc.MCSim([fcn],int(15e6))
    sim.addDistribution(smc.dist_uniform(-1,+1,np.random.default_rng(seed)))
    sim.simulate()

    mi, ma, mu, md = sim.getStatsPDF_1D(p=1.0,fcn_index=0)    
    assert np.isclose(mi,-1,atol=atol)
    assert np.isclose(ma,+1,atol=atol)
    assert np.isclose(mu,0,atol=atol)
    assert np.isclose(md,0,atol=atol)

    mi, ma, mu, md = sim.getStatsPDF_1D(p=0.2,fcn_index=0)
    assert np.isclose(mi,-0.2,atol=atol)
    assert np.isclose(ma,+0.2,atol=atol)
    assert np.isclose(mu,0,atol=atol)
    assert np.isclose(md,0,atol=atol)

    mi, ma, mu, md = sim.getStatsPDF_1D(p=(0.5,0.75),fcn_index=0)
    assert np.isclose(mi,0,atol=atol)
    assert np.isclose(ma,0.5,atol=atol)
    assert np.isclose(mu,0.25,atol=atol)
    assert np.isclose(md,0.25,atol=atol)

    sim.updateDistribution(index=0,d=smc.dist_normal(mean=0.7, sigma=1.0, rng=np.random.default_rng(seed)))
    sim.simulate()
    mi, ma, mu, md = sim.getStatsPDF_1D(p=0.682689492,fcn_index=0)
    assert np.isclose(mi,-0.3,atol=atol)
    assert np.isclose(ma,+1.7,atol=atol)
    assert np.isclose(mu,0.7,atol=atol)
    assert np.isclose(md,0.7,atol=atol)

def test_TestMatrix1():
    N = 2
    v = ['a', 'b']

    # Result must be
    res = [        
        ['a', 'b', 'a', 'b'],
        ['a', 'a', 'b', 'b']
    ]

    ret = smc.createTestMatrix(N,v)
    assert res == ret

def test_TestMatrix2():
    N = 2
    v = ['a', 'b', 'c']

    # Result must be
    res = [        
        ['a', 'b', 'c', 'a', 'b', 'c', 'a', 'b', 'c'],
        ['a', 'a', 'a', 'b', 'b', 'b', 'c', 'c', 'c']
    ]

    ret = smc.createTestMatrix(N,v)
    assert res == ret

def test_TestMatrix3():
    N = 3
    v = ['a', 'b']

    # Result must be
    res = [
        ['a', 'b', 'a', 'b', 'a', 'b', 'a', 'b'],
        ['a', 'a', 'b', 'b', 'a', 'a', 'b', 'b'],
        ['a', 'a', 'a', 'a', 'b', 'b', 'b', 'b']    
    ]

    ret = smc.createTestMatrix(N,v)    
    assert res == ret

@pytest.mark.parametrize("seed", seeds)
def test_simulate_append(seed):
    def fcn1(a,b,c,d):
        return np.array([a,b,c,d])

    def fcn2(a,b,c,d):
        return a+b*c+d

    rng1 = np.random.default_rng(seed)            
    rng2 = np.random.default_rng(seed)            
    rng3 = np.random.default_rng(seed)            
    rng4 = np.random.default_rng(seed)
    rng5 = np.random.default_rng(seed)
    rng6 = np.random.default_rng(seed)
    rng7 = np.random.default_rng(seed)
    rng8 = np.random.default_rng(seed)

    S = smc.MCSim([fcn1, fcn2],0)
    S.addDistribution(smc.dist_uniform(0,5,rng1))
    S.addDistribution(smc.dist_uniform(2,5,rng2))
    S.addDistribution(smc.dist_uniform(1,5,rng3))
    S.addDistribution(smc.dist_uniform(-10,5,rng4))
    S.simulate_and_append(1)
    S.simulate_and_append(9)
    S.simulate_and_append(10)
    S.simulate_and_append(80)
    S.simulate_and_append(900)
    assert S.shots == 1000

    Q = smc.MCSim([fcn1, fcn2], 1000)
    Q.addDistribution(smc.dist_uniform(0,5,rng5))
    Q.addDistribution(smc.dist_uniform(2,5,rng6))
    Q.addDistribution(smc.dist_uniform(1,5,rng7))
    Q.addDistribution(smc.dist_uniform(-10,5,rng8))
    Q.simulate()

    assert not (False in np.concatenate([
        np.isclose(S.results[i], Q.results[i]).ravel()
        for i in range(len(S.results))
    ]))

    assert not (False in np.concatenate([
        np.isclose(S.distributed_values[i], Q.distributed_values[i]).ravel()
        for i in range(len(S.distributed_values))
    ]))

def test_update_discards_old_samples():
    rng = np.random.default_rng(0)
    S = smc.MCSim([lambda a: a], 1000)
    S.addDistribution(smc.dist_uniform(0, 1, rng))
    S.simulate()
    S.updateDistribution(0, smc.dist_uniform(100, 101, rng))
    S.simulate_and_append(500)
    S.simulate_and_append(500)
    assert S.shots == len(S.results[0]) == 1000
    assert S.results[0].min() >= 100