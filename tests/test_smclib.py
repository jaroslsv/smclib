import numpy as np
import pytest
import smclib as smc

N = 5
seeds = np.random.default_rng().integers(0, 2**32-1, size=N)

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

@pytest.mark.parametrize("seed", seeds)
def test_distributions_updateFunction_statistics(seed):
    atol = 0.001
    fcn = lambda a : a

    sim = smc.MCSim([fcn],int(1e7))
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

    sim.updateDistribution(index=0,d=smc.dist_normal(mean=0.0, sigma=1.0, rng=np.random.default_rng(seed)))
    sim.simulate()
    mi, ma, mu, md = sim.getStatsPDF_1D(p=0.682689492,fcn_index=0)
    assert np.isclose(mi,-1,atol=atol)
    assert np.isclose(ma,+1,atol=atol)
    assert np.isclose(mu,0.0,atol=atol)
    assert np.isclose(md,0.0,atol=atol)