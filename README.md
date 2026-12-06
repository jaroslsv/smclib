# smclib
 
[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
 
**Simple Monte-Carlo library for uncertainty propagation and statistical tolerance analysis.**
 
## Purpose
 
`smclib` answers one general question:
 
> *If the inputs of a model scatter, how does its result scatter?*
 
The model is any Python function $y = f(x_1, \dots, x_n)$. You describe how the inputs scatter; `smclib` samples them, evaluates the function and gives you the **full distribution of the result**. From it you get:
 
- the **probability** of an event, e.g. failure, interference, exceeding a limit
- **quantiles and intervals**, e.g. the range that contains 95 % of all outcomes
- **1D and 2D plots** (PDF, CDF, heatmaps with probability contours)
- the basis for **parameter studies and optimisation**: which inputs must be tightly controlled, and which may be relaxed?
 
The library knows nothing about the meaning of the function, so it is **not limited to a specific field**. Typical applications:
 
| Field | Example question |
|---|---|
| Mechanical engineering | Will an assembly fit? How far does a mechanism's end point scatter? |
| Electrical engineering | What range of output voltage results from component tolerances? |
| Measurement / metrology | What is the uncertainty of a quantity derived from several measured values? |
| Process engineering | How do variations in raw material and process parameters affect product quality? |
| Physics / simulation | How sensitive is a model result to uncertain parameters? |
| Finance / planning | What is the distribution of total project cost or duration if individual items are uncertain? |
 
The examples in this repository come from mechanics and electronics (assembly, kinematics, resistor network) because tolerance analysis is the original motivation.
 
### Simple to use
 
No statistical derivations, no sensitivity coefficients, no linearisation. A complete analysis takes three steps:
 
```python
sim = smc.MCSim([my_function], 1_000_000)        # 1. function + number of samples
sim.addDistribution(smc.dist_uniform(lo, hi, rng)) # 2. one distribution per input
sim.simulate()                                     # 3. run
```
 
### Why Monte Carlo?
 
The Monte-Carlo method is the most general method for propagating uncertainties. It only needs to **evaluate** the function, so it makes no assumptions about it:
 
| Property of the function | Worst case | RSS / linearisation | **Monte Carlo** |
|---|---|---|---|
| strongly non-linear | only if monotonic | ✗ approximation error | ✓ |
| kinks, e.g. `abs()`, `max()` | only if monotonic | ✗ not differentiable | ✓ |
| jumps, case distinctions, `if` | ✗ | ✗ | ✓ |
| many inputs (high dimension) | ✓ very conservative | ✓ | ✓ |
| non-normal input distributions | – | ✗ | ✓ |
| dependent (correlated) inputs | ignored | only via covariances | ✓ |
| result | bounds | standard deviation | **full distribution** |
 
The statistical error of a Monte-Carlo estimate decreases with $1/\sqrt{N}$ — **independent of the number of inputs**. This is why the method remains practicable in high dimensions where grid-based methods fail. It is also the reference method of the metrology standard for uncertainty propagation, JCGM 101:2008 (GUM Supplement 1), for cases where linearisation is inadequate.
 
The price is computing time and the need to know the input distributions (see [Limitations](#limitations)).
 
### Dependent variables are allowed
 
Inputs do **not** have to be statistically independent. Many analytical methods (e.g. RSS) require independent inputs or at least a known covariance matrix and a linear model. Monte Carlo only needs to be able to *draw* samples — and samples can be drawn jointly, with any dependency built in.
 
Example: parts from a CNC machine that is measured in-process and corrected accordingly. The dimensions of these parts are not independent: they share the current state of the machine (tool wear, thermal drift, last correction), and each correction depends on the parts measured before. Such a process can be described directly as a sampling rule — draw the machine state, then the parts produced in that state — without deriving the joint distribution analytically.
 
The effect can be large: in the pin connection of the [quick start](#quick-start), if both bore spacings share a common machine offset (correlation ≈ 0.94) instead of scattering independently, the probability of interference drops from ≈ 64 % to ≈ 3 % — with identical tolerance zones.
 
In `smclib`, dependent inputs are modelled with a custom `Distribution` that returns several rows at once (shape `(k, shots)`).
 
---
 
## Installation
 
Requires Python ≥ 3.14 with `numpy`, `scipy` and `matplotlib`.
 
```bash
git clone https://github.com/jaroslsv/smclib.git
cd smclib
pip install .
```
 
---
 
## Quick start
 
Two parts, each with two bores **5H7** (5.000 … 5.012 mm) at a spacing of **(20 ± 0.05) mm**, joined by two pins **5h6** (4.992 … 5.000 mm). What is the probability of interference?
 
```python
import numpy as np
import smclib as smc
 
# gap > 0: assembly possible, gap < 0: interference
def gap(d11, d12, L1, d21, d22, L2, d31, d32):
    return 0.5 * (d11 + d21 + d22 + d12) - d31 - d32 - np.abs(L1 - L2)
 
rng = np.random.RandomState(0)
sim = smc.MCSim([gap], int(1e6))
 
# order of addDistribution() == order of the function arguments
for lo, hi in [(5.000, 5.012), (5.000, 5.012), (19.95, 20.05),   # part 1
               (5.000, 5.012), (5.000, 5.012), (19.95, 20.05),   # part 2
               (4.992, 5.000), (4.992, 5.000)]:                  # pins
    sim.addDistribution(smc.dist_uniform(lo, hi, rng))
 
sim.simulate()
sim.computePDF_CDF(bins=100)
 
print(f"P(interference) = {100 * sim.getCDF_PForValue_1D(0.0, 0):.1f} %")
sim.plotPDF_CDF_1D_Data([0], xlabel="Gap / mm", title="Gap", p_intervall=0.9)
```
 
Result (seed 0): **≈ 64 %** at ± 0.05 mm, **≈ 3 %** at ± 0.01 mm.
 
---
 
## API
 
**Distributions** (each takes a `numpy.random.RandomState`):
 
| Class | Description |
|---|---|
| `dist_uniform(lower, upper, rng)` | uniform between the limits |
| `dist_normal(mean, sigma, rng)` | normal distribution |
| `dist_uniform_points_in_circle(diameter, rng, zero=(0, 0))` | points uniform over a circular area (position tolerance Ø t); occupies **two** function arguments (x, y) |
| `Distribution` | base class for custom distributions: implement `distribute(self, shots)` and set `self.distribution` to shape `(shots,)` or `(k, shots)` |
 
Distributions are drawn independently of each other; dependencies are modelled within one distribution (see above).
 
**`MCSim(fcns, shots)`** – `fcns` is a list of vectorised functions; each may return shape `(N,)` or `(m, N)`.
 
| Method | Description |
|---|---|
| `addDistribution(d)` / `updateDistribution(i, d)` | add / replace an input |
| `simulate(N=None, append=False)` | sample and evaluate |
| `computePDF_CDF(bins=100)` | histogram and CDF (for plotting) |
| `getCDF_PForValue_1D(value, i)` | P(y ≤ value) |
| `getValueForCDF_P_1D(p, i)` | quantile |
| `getStatsPDF_1D(p, i)` | (min, max, mean, median) within a probability interval |
| `plotPDF_CDF_1D_Data(...)` | PDF/CDF plot of 1D results |
| `plotPDF_CDF_2D_Data(i, (0, 1), ...)` | heatmap with marginal histograms and probability contours for 2D results |
 
Results are stored in `sim.results`.
 
**Helper**
 
| Function | Description |
|---|---|
| `createTestMatrix(N, v)` | all combinations of the values `v` for `N` candidates (`len(v)**N` combinations), e.g. for tolerance studies |
 
---
 
## Examples
 
- [`examples/example_1.py`](examples/example_1.py) – pin connection above, plus a sweep of the spacing tolerance
- [`examples/example_2.py`](examples/example_2.py) – end-point scatter of a two-link arm (2D result, normally distributed angles)
- [`examples/example_3.py`](examples/example_3.py) – resistor network: all 81 combinations of the tolerance classes 1 / 5 / 10 % are evaluated with `createTestMatrix`; which combinations meet a required 90 % range of R_total, and at what relative cost?
 
---
 
## Limitations
 
- **Sample size:** the standard error of an estimated probability is $\sqrt{p(1-p)/N}$. For small probabilities (ppm range) choose roughly $N \gtrsim 100/p$.
- **Input distributions:** the result is only as good as the assumed input distributions and dependencies.
- **Memory:** all samples are held in memory, roughly $8 \cdot N$ bytes per input and per result component.
 
---
 
## Additional module: `bore_pin_sleeve_pattern`
 
`src/smclib/bore_pin_sleeve_pattern.py` analyses the assemblability of two parts joined by several pin/bore or sleeve connections at once. For each Monte-Carlo sample it determines the best relative position of the parts (rotation and translation) that maximises the smallest clearance of all connections.
 
> **Note:** This module is currently not documented. Documentation with an illustrative example will follow. It is only indirectly related to the core library `smclib`, but is of general relevance for mechanical engineering.
 
---
 
## License
 
MIT – see [LICENSE](LICENSE).
 