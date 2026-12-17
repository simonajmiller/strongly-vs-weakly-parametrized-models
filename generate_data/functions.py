import numpy as np
from scipy.special import ndtr  # fast normal CDF
from scipy.integrate import cumulative_trapezoid

"""
GAUSSIAN POPULATION MODEL
"""

def gaussian_pdf(x, mean, std_dev):
    """
    Calculates the Gaussian Probability Density Function (PDF) for a given x.

    Args:
        x (float or array-like): The value(s) at which to evaluate the PDF.
        mean (float): The mean of the Gaussian distribution.
        std_dev (float): The standard deviation of the Gaussian distribution.

    Returns:
        float or array-like: The PDF value(s) at x.
    """
    coefficient = 1 / (std_dev * np.sqrt(2 * np.pi))
    exponent = -0.5 * ((x - mean) / std_dev)**2
    pdf_value = coefficient * np.exp(exponent)
    return pdf_value

def hierarchical_log_likelihood_gaussian(x_maxLs, sigma_meas, mu, sigma): 
    """
    Calculates hiearchical logL assuming both the population model and 
    individual event likelihoods are Gaussian. Assumes no selection effects!

    Args:
        x_maxLs (float or array-like): The maximum likelihood value(s) for
          the catalog.
        sigma_meas (float or array-like) : The individual-event measurement uncertainty.
          If an array, must be same length as x_maxLs.
        mu (float or array-like): The mean of the Population Gaussian distribution.
        sigma (float or array-like): The standard deviation of the Population Gaussian 
          distribution.

    Returns:
        float or array-like: log liklihood value for (mu, sigma) hyper
          parameter. (NOT NORMALIZED!)
    """
    x_maxLs = np.asarray(x_maxLs)
    N = x_maxLs.size

    # if shared measurement uncertainty across all events
    if isinstance(sigma_meas, float) or isinstance(sigma_meas, int):
        sig_sum_sq = sigma_meas**2 + sigma**2
        coefficient = np.power(2 *np.pi*sig_sum_sq, -N/2)
        exponent = -0.5 / sig_sum_sq * np.sum((x_maxLs[:, None, None] - mu)**2,axis=0)
        L = coefficient * np.exp(exponent)
        return np.log(L)
        
    else:
        assert len(x_maxLs) == len(sigma_meas), "must provide sigma_meas for each event"
        logL = 0
        for sigma_meas_i, x_maxL_i in zip(sigma_meas, x_maxLs): 
            sig_sum_sq = sigma_meas_i**2 + sigma**2
            log_coeff = -0.5*np.log(2*np.pi) - 0.5*np.log(sig_sum_sq)
            exponent = -0.5 * (x_maxL_i - mu)**2 / sig_sum_sq
            logL += log_coeff + exponent 
        return logL
    


"""
BINNED POPULATION MODEL
"""

def binned_population_model(x, bin_heights, bin_edges):
    # bin_heights: (K,) or (N, K)
    bin_heights = np.atleast_2d(bin_heights)  # (N, K)
    N, K = bin_heights.shape
    
    ys = np.zeros((N, len(x)))
    for k in range(K):
        mask = (x >= bin_edges[k]) & (x < bin_edges[k+1])
        ys[:, mask] = bin_heights[:, k:k+1]
    
    norm = np.trapz(ys, x, axis=1)        # (N,)
    return ys / norm[:, None]             # (N, len(x))

def precompute_alpha_matrix(x_maxLs, sigma_meas, x_bin_edges):
    """
    Compute alpha[i,k] = P(event i's posterior mass in bin k)
    Assumes Gaussian single-event posteriors. Assumes no selection effects!

    Args:
        x_maxLs : (float or array-like)
            The maximum likelihood value(s) for the catalog.
        sigma_meas : (float)
            The individual-event measurement uncertainty (std dev).
        x_bin_edges : (float or array-like)
            Edges of bins to use in the histogram population model.
    """
    
    # If sigma_meas is a scalar (aka shared across all events) -> broadcast to (N,) array 
    sigma_meas = np.broadcast_to(np.asarray(sigma_meas, dtype=float), x_maxLs.shape)

    # (N, 1) and (1, K+1) broadcast to (N, K+1)
    z = (x_bin_edges[None, :] - x_maxLs[:, None]) / sigma_meas[:, None]
    cdf = ndtr(z)
    return np.diff(cdf, axis=1)  # (N, K)
    
def hierarchical_log_likelihood_binned(
    x_maxLs, sigma_meas, bin_heights, bin_edges, alpha_matrix=None
): 
    """
    Calculates hiearchical logL assuming both the population model and 
    individual event likelihoods are Gaussian. Assumes no selection effects.

    Args:
        x_maxLs : (float or array-like)
            The maximum likelihood value(s) for the catalog.
        sigma_meas (float or array-like) : The individual-event measurement uncertainty.
          If an array, must be same length as x_maxLs.
        bin_heights : (float or array-like)
            Heights of bins to use in the histogram population model.
        bin_edges : (float or array-like)
            Edges of bins to use in the histogram population model.

    Returns:
        float or array-like: log liklihood value for bin_heights hyper
          parameter. (NOT NORMALIZED!)
    """
    x_maxLs = np.asarray(x_maxLs)
    bin_heights = np.atleast_2d(bin_heights)  # (M, K)

    if alpha_matrix is None:
        alpha_matrix = precompute_alpha_matrix(
            x_maxLs, sigma_meas, bin_edges
        )  # (N, K)
    
    # (N, K) @ (M, K).T -> (N, M), then sum over events (axis 0)
    event_likelihoods = alpha_matrix @ bin_heights.T  # (N, M)

    logL = np.sum(np.log(event_likelihoods), axis=0)  # (M,)
    return logL


"""
MISC
"""

def Pdet_linear(x,a,m):
    # Linear selection function
    return m*(x-a)

def get_mean_std(x, y):
    # Get mean and standard deviation of the distribution y(x)
    x = np.asarray(x)
    y = np.asarray(y)
    Z = np.trapz(y, x=x, axis=-1)
    mu = np.trapz(x * y, x=x, axis=-1) / Z
    var = np.trapz((x - np.expand_dims(mu, -1))**2 * y, x=x, axis=-1) / Z
    std = np.sqrt(var)
    if len(mu)==1 and len(std)==1: 
        return float(mu[0]), float(std[0])
    return mu, std

def get_first_percentile(x, y):
    # Get x_{1%} of the distribution y(x)
    C = cumulative_trapezoid(y, x=x, axis=-1, initial=0) # cdf
    C = C / C[..., -1:]          # normalize each trace
    C = np.atleast_2d(C)
    out = np.array([np.interp(0.01, c, x) for c in C])
    return out if y.ndim > 1 else out[0]