import smclib as MC
import numpy as np

"""
Let's assume following situation:

You need to connect two parts with cylinder pins

Part 1 and 2: have each two bores 5H7 with a distance of (20 +/- 0.05)mm
Both cylinder pins are 5h6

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

# Set up Monte-Carlo Simulation object
# tbd