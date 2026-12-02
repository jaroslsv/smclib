"""
Simple Library for Monte-Carlo-Simulations

Author:         Yaroslav Kovalev
"""

import numpy as np
import matplotlib.pyplot as plt
from time import thread_time_ns

def __getSymBoundsFromP__(p:float):
    # p := [0, 1]
    # returns --> tuple
    if 0.0 <= p and p <= 1.0:
        return ((1.0 - p) / 2.0, p / 2.0 + 0.5)
    else:
        raise ValueError("'p' must --> 0 <= p <= 1")

def __getIndexInListFromValue__(value, arr:np.ndarray):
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

def uniform_pts_in_circle(d:float,N:int,rng:np.random.RandomState):
    if d==0:
        return np.zeros((N, 2))
        
    r = rng.triangular(left=0, mode=d/2, right=d/2,size=N)
    angles = rng.uniform(0,2*np.pi,N)
    x = r*np.cos(angles)
    y = r*np.sin(angles)
    return np.array([x,y]).transpose()

class Distribution:
    def __init__(self,rng:np.random.RandomState,name:str):
        self.distribution = None
        self.rng = rng
        self.name = name

    def distribute(self,shots:int)->np.ndarray:
        # left empty on purpose --> after inheritance
        raise NotImplementedError("Subclasses must implement this method")

class dist_uniform(Distribution):
    def __init__(self,lower_limit:float, upper_limit:float, rng:np.random.RandomState, name:str=None):
        super().__init__(rng=rng,name=name)
        if lower_limit > upper_limit:
            raise Exception("lower_limit must be smaller than upper_limit")
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit

    def distribute(self,shots:int)->None:
        self.distribution = self.rng.uniform(self.lower_limit,self.upper_limit,shots)

class dist_normal(Distribution):
    def __init__(self, mean:float, sigma:float, rng:np.random.RandomState, name:str=None):
        super().__init__(rng=rng,name=name)
        self.mean = mean
        self.sigma = sigma

    def distribute(self,shots:int)->None:
        self.distribution = self.rng.normal(self.mean, self.sigma, shots)

class dist_uniform_points_in_circle(Distribution):
    def __init__(self, diameter:float, rng:np.random.RandomState, zero=(0.0,0.0), name:str=None):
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
        self.distributions.append(d)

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

    def getValueForP_1D(self,p,fcn_index:int):
        # 0 <= p <= 1
        # p as 'float' or 'nd.ndarray'
        return np.quantile(self.results[fcn_index], p)

    def getStatsPDF_1D(self,p,fcn_index:int):
        # p as 'float' 0 <= p <= 1 OR as tuple (float, float)
        # min, max, mean, median
        lo, hi = None, None
        if isinstance(p, float):
            lo, hi = __getSymBoundsFromP__(p)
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
            p_lower, p_upper = __getSymBoundsFromP__(p_intervall)            
        
        plt.figure(thread_time_ns())        
        plt.subplot(2,1,1)
        plt.title(title)
        for c,i in enumerate(fcn_indices):
            plt.stairs(values=self.stats_PDF[i],edges=self.stats_bin_edges[i],linewidth=1)
            if p_lower != None:
                lo, hi = self.getValueForP_1D([p_lower, p_upper], i)              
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

    def plotPDF_CDF_2D_Data(self, fcn_index:int, fcn_subindices=[]):
        if len(fcn_subindices) != 2:
            raise ValueError("for 2D-data exactly 2 'fcn_subindices' are needed")   

        #PDF CDF
        fig0 = plt.figure(thread_time_ns())

        raise NotImplementedError()