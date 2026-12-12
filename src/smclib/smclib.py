"""
Simple Library for Monte-Carlo-Simulations

Author:         Yaroslav Kovalev
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from time import thread_time_ns
from math import isclose

def _getSymBoundsFromP(p:float):
    # p := [0, 1]
    # returns --> tuple
    if 0.0 <= p and p <= 1.0:
        return ((1.0 - p) / 2.0, p / 2.0 + 0.5)
    else:
        raise ValueError("'p' must --> 0 <= p <= 1")

def _getIndexInListFromValue(value, arr:np.ndarray):
    # 'arr' must fullfill --> arr[0] <= arr[1] <= ... <= arr[n]
    if value <= np.min(arr):
        return 0
    if value >= np.max(arr):
        return len(arr)-1

    for i in range(len(arr)-1):
        if arr[i] <= value and value <= arr[i+1]:
            if np.abs(value - arr[i]) <= np.abs(value - arr[i+1]):
                return i
            else:
                return i+1
    return None

def createTestMatrix(N:int, v:list):
    """
    Creates a matrix of all possible combinations of values in 'v' for 'N' candidates.
    Each row of the matrix corresponds to a candidate, and each column corresponds to a value from 'v'. The resulting matrix has shape (N, len(v)**N).
    
    :param N: Number of candidates
    :type N: int
    :param v: List of values for candidates
    :type v: list
    """
    
    b = len(v)
    return [[v[(j // b**i) % b] for j in range(b**N)] for i in range(N)]

def uniform_pts_in_circle(d:float,N:int,rng:np.random.Generator):
    """
    Creates N points uniformly distributed in a circle with diameter d.
    
    :param d: Diameter of the circle
    :type d: float
    :param N: Number of points to generate
    :type N: int
    :param rng: Random number generator
    :type rng: np.random.Generator
    """
    if isclose(d,0.0):
        return np.zeros((N, 2))

    if d < 0.0:
        raise ValueError("diameter must be positive")
        
    r = rng.triangular(left=0, mode=d/2, right=d/2,size=N)
    angles = rng.uniform(0,2*np.pi,N)
    x = r*np.cos(angles)
    y = r*np.sin(angles)
    return np.array([x,y]).transpose()

class Distribution:
    def __init__(self,rng:np.random.Generator,name:str):
        self.distribution = None
        self.rng = rng
        self.name = name

    def distribute(self,shots:int)->np.ndarray:
        # left empty on purpose --> after inheritance
        raise NotImplementedError("Subclasses must implement this method")

class dist_uniform(Distribution):
    def __init__(self,lower_limit:float, upper_limit:float, rng:np.random.Generator, name:str=None):
        super().__init__(rng=rng,name=name)
        if lower_limit > upper_limit:
            raise Exception("lower_limit must be smaller than upper_limit")
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit

    def distribute(self,shots:int)->None:
        self.distribution = self.rng.uniform(self.lower_limit,self.upper_limit,shots)

class dist_normal(Distribution):
    def __init__(self, mean:float, sigma:float, rng:np.random.Generator, name:str=None):
        super().__init__(rng=rng,name=name)
        self.mean = mean
        self.sigma = sigma

    def distribute(self,shots:int)->None:
        self.distribution = self.rng.normal(self.mean, self.sigma, shots)

class dist_uniform_points_in_circle(Distribution):
    def __init__(self, diameter:float, rng:np.random.Generator, zero=(0.0,0.0), name:str=None):
        super().__init__(rng,name=name)
        self.diameter = diameter
        self.x, self.y = None, None
        self.zero = zero

    def distribute(self, shots:int)->None:
        self.distribution = uniform_pts_in_circle(self.diameter,shots,self.rng).transpose()
        self.distribution[0,:] += self.zero[0]
        self.distribution[1,:] += self.zero[1]

class MCSim:
    def __init__(self,fcns:list, shots:int):
        """
        Creates a Monte-Carlo Simulation object with the specified functions and number of shots.
        
        :param fcns: List of functions to simulate
        :type fcns: list
        :param shots: Number of shots for the simulation
        :type shots: int
        """
        self.shots = shots
        self.functions = fcns # fcn(a_1, a_2, ... , a_n)

        self.distributions = [] # inputs
        self.distributed_values = [] # outputs
        self.results = [] # returned values from functions

        self.stats_PDF = []
        self.stats_CDF = []
        self.stats_bin_edges = []
        self.stats_bin_middle_pts = [] # one element less than _bin_edges

    def addDistribution(self, d:Distribution):
        """
        Adds a distribution to the list of distributions for the simulation. The order of distributions corresponds to the order of function arguments.
        
        :param d: Distribution object to add
        :type d: Distribution
        """
        self.distributions.append(d)

    def updateDistribution(self, index:int, d:Distribution):
        """
        updates an existing distribution at the specified index with a new distribution. The index corresponds to the order of function arguments.
        
        :param index: Index of the distribution to update
        :type index: int
        :param d: New distribution object
        :type d: Distribution
        """
        self.distributions[index] = d

    def simulate(self, N=None, append=False):
        
        # N != None --> override self.shots
        if not append:
            self.distributed_values.clear()
            self.results.clear()

        self.stats_bin_edges.clear()
        self.stats_bin_middle_pts.clear()
        self.stats_CDF.clear()
        self.stats_PDF.clear()

        # distribute
        for dist in self.distributions:
            if not (N == None):
                if N > 0:
                    self.shots = int(N)
            dist.distribute(self.shots)

        # initalise list
        if self.distributed_values == []:
            for dist in self.distributions:
                if len(np.shape(dist.distribution)) > 1:
                    for j in range(np.shape(dist.distribution)[0]):
                        self.distributed_values.append(dist.distribution[j])
                else:
                    self.distributed_values.append(dist.distribution)
        
        elif append and len(self.distributed_values) == sum(
                np.shape(dist.distribution)[0] if np.ndim(dist.distribution) > 1 else 1
                for dist in self.distributions):
           
            k = 0
            for dist in self.distributions:
                if len(np.shape(dist.distribution)) > 1:
                    for j in range(np.shape(dist.distribution)[0]):
                        self.distributed_values[k] = np.append(self.distributed_values[k], dist.distribution[j])
                        k += 1
                else:
                    self.distributed_values[k] = np.append(self.distributed_values[k], dist.distribution)
                    k += 1

        else:
            raise IndexError("Dimensions of input don't match current state")

        ## apply values to function
        if self.results == []:
            for fcn in self.functions:
                self.results.append(fcn(*self.distributed_values))
        elif append and len(self.results) == len(self.functions):
            for i,fcn in enumerate(self.functions):
                self.results[i] = fcn(*self.distributed_values)
        else:
            raise IndexError("Dimensions of input don't match current state")  

    @staticmethod
    def getPDF_CDF(data:np.ndarray, bins:int=100):        
        pdf, bin_edges = np.histogram(data,bins=bins)
        cdf = np.cumsum(pdf)
        cdf = cdf / np.max(cdf)
        bin_middle_pts = (bin_edges[:-1] + bin_edges[1:])/2.0
        return (bin_middle_pts, bin_edges, pdf, cdf)

    def computePDF_CDF(self,bins=100):
        self.stats_bin_middle_pts.clear()
        self.stats_bin_edges.clear()
        self.stats_PDF.clear()
        self.stats_CDF.clear()

        for entry in self.results:            
            if len(entry.shape) == 1:
                bm,b,p,c = self.getPDF_CDF(entry,bins=bins)
                self.stats_bin_middle_pts.append(bm)
                self.stats_bin_edges.append(b)
                self.stats_PDF.append(p)
                self.stats_CDF.append(c)
            elif len(entry.shape) == 2:
                tmp_bm = []
                tmp_b = []
                tmp_p = []
                tmp_c = []
                for i in range(len(entry)):
                    bm,b,p,c = self.getPDF_CDF(entry[i],bins=bins)
                    tmp_bm.append(bm)
                    tmp_b.append(b)
                    tmp_p.append(p)
                    tmp_c.append(c)                    
                self.stats_bin_middle_pts.append(np.array(tmp_bm))
                self.stats_bin_edges.append(np.array(tmp_b))
                self.stats_PDF.append(np.array(tmp_p))
                self.stats_CDF.append(np.array(tmp_c))
            else:
                raise TypeError("Dimensions must be eiter '(n,)' or '(n,m)'")

    def getValueForCDF_P_1D(self,p,fcn_index:int):
        # 0 <= p <= 1 --> from CDF
        # p as 'float' or 'np.ndarray'
        return np.quantile(self.results[fcn_index], p)

    def getCDF_PForValue_1D(self, value, fcn_index:int):
        # value as 'float' or 'np.ndarray'
        # inverse function to 'getValueForP_1D'
        r = np.sort(self.results[fcn_index])
        return np.searchsorted(r, value, side="right") / len(r)

    def getStatsPDF_1D(self,p,fcn_index:int):
        # p as 'float' 0 <= p <= 1 OR as tuple (float, float)
        # min, max, mean, median
        lo, hi = None, None
        if isinstance(p, float):
            lo, hi = _getSymBoundsFromP(p)
        elif isinstance(p, tuple):
            if len(p) == 2:
                lo, hi = p
            else:
                raise ValueError("You must provide a tuple of exactly 2 floats")
        else:
            raise TypeError("'p' must be float or tuple (lo, hi)")

        r = self.results[fcn_index]
        r_min, r_max = np.quantile(r, [lo, hi])
        sel = r[(r >= r_min) & (r <= r_max)]
        r_mean = np.mean(sel)
        r_median = np.median(sel)

        return r_min, r_max, r_mean, r_median

    def plotPDF_CDF_1D_Data(self, fcn_indices=[], xlabel="", ylabelPDF="", ylabelCDF="",title="", p_intervall = None, block=True):
        # results of function must be scalar nd.array e.g. (n,)
        if len(fcn_indices) < 1:
            raise ValueError("'indices' must not be emtpy")

        p_lower, p_upper = None, None
        # p_intervall:
        # --> None : nothing happens
        # --> (a,b): user defined probability intervall, 0 <= a < b <= 1
        # --> a:float : 0 < a < 1, calculate and set intervall symmetrically
        if type(p_intervall) == tuple:
            if len(p_intervall) == 2:
                p_lower, p_upper = p_intervall
            else:
                raise IndexError("")
        elif type(p_intervall) == float:
            p_lower, p_upper = _getSymBoundsFromP(p_intervall)            
        
        plt.figure(thread_time_ns())        
        plt.subplot(2,1,1)
        plt.title(title)
        for c,i in enumerate(fcn_indices):
            plt.stairs(values=self.stats_PDF[i],edges=self.stats_bin_edges[i],linewidth=1)
            if p_lower != None:
                lo, hi = self.getValueForCDF_P_1D([p_lower, p_upper], i)              
                fill_between_x = np.linspace(lo,hi,2*len(self.stats_PDF[i]))
                fill_between_y = np.interp(fill_between_x,self.stats_bin_middle_pts[i],self.stats_PDF[i])
                plt.fill_between(fill_between_x,fill_between_y,alpha=0.2,hatch="x")

        plt.xlabel(xlabel)
        plt.ylabel(ylabelPDF)
        plt.grid()

        plt.subplot(2,1,2)
        for c,i in enumerate(fcn_indices):
            plt.stairs(values=self.stats_CDF[i],edges=self.stats_bin_edges[i],linewidth=1)
            ## not sure whether to add intervalls for CDF
            #if p_lower != None: 
            #    lo = np.interp(p_lower, self.stats_CDF[i], self.stats_bin_middle_pts[i])
            #    hi = np.interp(p_upper, self.stats_CDF[i], self.stats_bin_middle_pts[i])
            #    fill_between_x = np.linspace(lo,hi,2*len(self.stats_CDF[i]))
            #    fill_between_y = np.interp(fill_between_x,self.stats_bin_middle_pts[i],self.stats_CDF[i])
            #    plt.fill_between(fill_between_x,fill_between_y,alpha=0.3,hatch="/")
        plt.xlabel(xlabel)
        plt.ylabel(ylabelCDF)
        plt.grid()

        plt.show(block=block)

    def plotPDF_CDF_2D_Data(self, fcn_index:int, fcn_subindices=[],
                            xlabel="", ylabel="", title="", cbarlabel="", histlabel="",
                            bins=50, levels=8, p_contours=None, density=False,
                            contour_color="white", block=True):
        """Plot the point density of 2D results as a heatmap with iso-lines and marginal histograms.

        Layout: heatmap of the 2D histogram (colormap 'viridis') with iso-lines and a
        colorbar; histogram of X above and histogram of Y to the right of the heatmap.
        All three plots share their axes, i.e. the marginal histograms use the same
        bin edges and axis limits as the heatmap.

        The data are taken directly from self.results; computePDF_CDF() is not required.

        Args:
            fcn_index (int): Index of the function in self.functions. Its result must
                have the shape (m, n) with m >= 2 (e.g. a function returning np.array([x, y])).
            fcn_subindices (list): Exactly two row indices [i, j] of that result:
                X = results[fcn_index][i], Y = results[fcn_index][j].
            xlabel (str): Label of the x-axis (also applies to the X histogram).
            ylabel (str): Label of the y-axis (also applies to the Y histogram).
            title (str): Title of the figure.
            cbarlabel (str): Label of the colorbar.
            histlabel (str): Label of the frequency axis of both marginal histograms.
            bins (int or (int, int) or array-like): Bin specification as accepted by
                np.histogram2d. Default 50 (note: computePDF_CDF uses 100 by default).
            levels (int or array-like or None): Iso-lines of equal density.
                - int n: at most n lines at "nice" values between 0 and the maximum
                  (both excluded); their values are also marked on the colorbar.
                - array-like: explicit level values (counts or density, see 'density').
                - 0 or None: no iso-lines.
                Ignored if 'p_contours' is given.
            p_contours (tuple of float or None): Probability masses p with 0 < p < 1,
                e.g. (0.5, 0.9). Draws the iso-lines enclosing the highest-density region
                that contains the fraction p of all points; lines are labelled with p.
            density (bool): False --> number of points per bin (as in the 1D plot);
                True --> probability density (integral = 1). Applies to the heatmap
                and both marginal histograms.
            contour_color (str): Matplotlib color of the iso-lines. Default 'white'.
            block (bool): Passed to plt.show(block=...).

        Returns:
            tuple: (fig, ax_main, ax_histx, ax_histy, ax_cbar), so the figure and all
            axes can be modified afterwards (useful with block=False).

        Raises:
            ValueError: If 'fcn_subindices' does not contain exactly two indices, or a
                value in 'p_contours' is not within 0 < p < 1.
            TypeError: If the result of the function is not two-dimensional.

        Notes:
            The iso-lines are computed from the unsmoothed 2D histogram. In sparsely
            populated regions (low number of shots, many bins, p close to 1) they are
            therefore jagged; increase the number of shots or reduce 'bins'.
            The axes are not scaled equally, so a circle may appear as an ellipse.

        Example:
            >>> sim.plotPDF_CDF_2D_Data(0, [0, 1],
            ...     xlabel="X-position [mm]", ylabel="Y-position [mm]", title="Hole position",
            ...     cbarlabel="Points per bin", histlabel="Points", p_contours=(0.5, 0.9))
        """
        if len(fcn_subindices) != 2:
            raise ValueError("for 2D-data exactly 2 'fcn_subindices' are needed")

        data = np.asarray(self.results[fcn_index])
        if data.ndim != 2:
            raise TypeError("result of function must have the shape (m, n) with m >= 2")
        x = data[fcn_subindices[0]]
        y = data[fcn_subindices[1]]

        H, xedges, yedges = np.histogram2d(x, y, bins=bins)
        if density:
            Z = H / (H.sum() * np.outer(np.diff(xedges), np.diff(yedges)))
        else:
            Z = H

        #PDF CDF
        fig0 = plt.figure(thread_time_ns(), figsize=(8, 7), layout="constrained")
        gs = fig0.add_gridspec(2, 3, width_ratios=(4, 1, 0.15), height_ratios=(1, 4))
        ax = fig0.add_subplot(gs[1, 0])
        ax_hx = fig0.add_subplot(gs[0, 0], sharex=ax)
        ax_hy = fig0.add_subplot(gs[1, 1], sharey=ax)
        cax = fig0.add_subplot(gs[1, 2])

        # Heatmap
        mesh = ax.pcolormesh(xedges, yedges, Z.T, cmap="viridis", shading="flat")
        cb = fig0.colorbar(mesh, cax=cax)
        cb.set_label(cbarlabel)

        # Iso-lines
        xc = (xedges[:-1] + xedges[1:]) / 2.0
        yc = (yedges[:-1] + yedges[1:]) / 2.0
        if p_contours is not None:            
            order = np.argsort(Z.ravel())[::-1]
            Z_sorted = Z.ravel()[order]
            cum = np.cumsum(H.ravel()[order]) / H.sum()
            lvl_labels = {}
            for p in p_contours:
                if not (0.0 < p < 1.0):
                    raise ValueError("values of 'p_contours' must --> 0 < p < 1")
                idx = min(int(np.searchsorted(cum, p)), len(Z_sorted) - 1)
                lvl_labels.setdefault(float(Z_sorted[idx]), []).append(f"{p:g}")
            lvls = sorted(lvl_labels)
            cs = ax.contour(xc, yc, Z.T, levels=lvls, colors=contour_color, linewidths=1.0)
            ax.clabel(cs, fmt={l: "p = " + ", ".join(lvl_labels[l]) for l in lvls}, fontsize=8)
        elif levels:
            if np.isscalar(levels):                
                lv = MaxNLocator(int(levels) + 1).tick_values(0.0, Z.max())
                levels = lv[(lv > 0.0) & (lv < Z.max())]
            cs = ax.contour(xc, yc, Z.T, levels=levels, colors=contour_color, linewidths=0.8)
            cb.add_lines(cs)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        hx, _ = np.histogram(x, bins=xedges, density=density)
        hy, _ = np.histogram(y, bins=yedges, density=density)
        color = plt.get_cmap("viridis")(0.35)
        ax_hx.stairs(hx, xedges, fill=True, color=color, alpha=0.6)
        ax_hx.stairs(hx, xedges, color=color, linewidth=1)
        ax_hy.stairs(hy, yedges, orientation="horizontal", fill=True, color=color, alpha=0.6)
        ax_hy.stairs(hy, yedges, orientation="horizontal", color=color, linewidth=1)
        ax_hx.tick_params(labelbottom=False)
        ax_hy.tick_params(labelleft=False)
        ax_hx.set_ylabel(histlabel)
        ax_hy.set_xlabel(histlabel)
        ax_hx.grid()
        ax_hy.grid()
        ax_hx.set_title(title)

        plt.show(block=block)
        return fig0, ax, ax_hx, ax_hy, cax

    def estimateMininumN_1D(self, fcn_index:int, minN:int=1_000,
                            maxN:int=10_000_000, batches=20,
                            maxDifference:float=5e-3,bins=200,
                            confidenceIntervall=0.90):
        """
        tbd
        """

        # check if simulation object has distributions
        if len(self.distributions) <= 0:
            raise AttributeError("distributions list must not be empty.")  

        if confidenceIntervall <= 0.0 or 1.0 < confidenceIntervall:
            raise ValueError("confidence intervall must be 0<intervall<=1")

        Nbachtes = np.round(np.logspace(np.log2(minN), np.log2(maxN), batches, base=2))
        wmd = []
        for N in Nbachtes:
            self.simulate(N)
            self.computePDF_CDF(bins=bins)
            mi, ma, mu, md = self.getStatsPDF_1D(p=confidenceIntervall,fcn_index=fcn_index)
            wmd.append((ma-mi,mu,md))

        weights = np.linspace(0,1,batches)

        weighted_wmd_means = np.array(wmd).T        
        for i,entry in enumerate(weighted_wmd_means):
            weighted_wmd_means[i] = np.sum((entry*weights)/np.sum(weights))
        
        abs_devitions_from_means = np.abs(np.array(wmd).T - weighted_wmd_means)

        plt.subplot(1,2,1)
        plt.title("real values")
        plt.semilogx(Nbachtes,wmd,marker='o',label=["width","mean","median"])
        for entry in weighted_wmd_means:
            plt.semilogx(Nbachtes,np.ones_like(Nbachtes)*entry)
        plt.grid()
        plt.legend()

        plt.subplot(1,2,2)
        plt.title("deviations")
        plt.loglog(Nbachtes,abs_devitions_from_means.T,marker='o',label=["width","mean","median"])
        plt.grid()
        plt.legend()
        plt.show()