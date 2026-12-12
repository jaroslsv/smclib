from .smclib import (
    MCSim,
    Distribution,
    dist_uniform,
    dist_normal,
    dist_uniform_points_in_circle,
    uniform_pts_in_circle,
    createTestMatrix,
    estimateMininumN_1D
)

__version__ = "1.0.0"

__all__ = [
    "MCSim",
    "Distribution",
    "dist_uniform",
    "dist_normal",
    "dist_uniform_points_in_circle",
    "uniform_pts_in_circle",
    "createTestMatrix",
    "estimateMininumN_1D"
]