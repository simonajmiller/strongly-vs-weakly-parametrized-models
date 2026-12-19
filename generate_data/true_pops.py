import numpy as np
from scipy.stats import skewnorm

"""
1D Skewnormal population
"""

# Definition of true underlying population
MU_POP_TRUE = -0.1
SIG_POP_TRUE = 0.2
SKEW_POP_TRUE = 5

# Corresponding mean and std
SKEWNORM_MEAN_TRUE, SKEWNORM_VAR_TRUE, _, _ = skewnorm.stats(
    a=SKEW_POP_TRUE, loc=MU_POP_TRUE, scale=SIG_POP_TRUE, moments='mvsk'
)
SKEWNORM_STD_TRUE = np.sqrt(SKEWNORM_VAR_TRUE)

# Selection function: Pdet(x) = m*(x-a)
PDET_A = -1  # shift
PDET_M = 0.5 # slope


"""
2D Piecewise Linear sigma(y|x) population
"""

# Domain: x ~ U(X_RANGE_2D); y | x lives on Y_RANGE_2D
X_RANGE_2D = (0., 1.)
Y_RANGE_2D = (-1., 1.)

# ln sigma_y(x) is piecewise linear through (knot, ln width): sigma_y = 0.5 for x <= 0.5,
# falling exponentially to 0.05 at x = 0.9, then constant
SIGMA_Y_KNOTS = (0., 0.5, 0.9, 1.)
SIGMA_Y_WIDTHS = (0.5, 0.5, 0.05, 0.05)

# Uncorrelated control: sigma_y = 0.05 at every x
SIGMA_Y_CONSTANT = 0.05


def sigma_y_piecewise_linear(x):
    # width parameter of p(y | x) for the piecewise-linear population
    return np.exp(np.interp(x, SIGMA_Y_KNOTS, np.log(SIGMA_Y_WIDTHS)))