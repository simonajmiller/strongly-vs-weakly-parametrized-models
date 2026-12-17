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