import numpy as np
from scipy.stats import norm
from scipy.special import ndtr  # fast normal CDF
from scipy.integrate import cumulative_trapezoid
import corner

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
DIRICHLET BINNED POPULATION MODEL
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
2D STRONGLY PARAMETRIZED MODELS 
"""

def log_L_linear_correlation(hyperparams, catalog): 
    
    # unpack hyper-parameters
    mu_0, log_sigma_0, mu_1, log_sigma_1 = hyperparams

    # slopes
    delta_mu = mu_1 - mu_0
    delta_log_sigma = log_sigma_1 - log_sigma_0

    # linear correlation between y's gaussian hyper-parameters and x
    mu = mu_0 + catalog['x_grid'] * delta_mu
    sigma = 10**(log_sigma_0 + catalog['x_grid'] * delta_log_sigma)

    # calculate integrands for likelihood
    integrands = gaussian_pdf(
        catalog['x_grid'][:,None], 
        catalog['x_maxL'][None,:], 
        catalog['sig_meas']
    ) * gaussian_pdf(
        catalog['y_maxL'][None,:],
        mu[:,None], 
        np.sqrt(catalog['sig_meas']**2 + sigma**2)[:,None]
    ) 

    # integrate over x_grid 
    integrated = np.trapezoid(integrands.T, x=catalog['x_grid'])

    # sum log likelihoods for each event to get the total 
    logL = np.sum(np.log(integrated))

    return logL

def log_L_piecewise_correlation(hyperparams, catalog):

    # Unpack catalog
    x_grid = catalog['x_grid']
    x_maxL = catalog['x_maxL']
    y_maxL = catalog['y_maxL']
    sigma_meas = catalog['sig_meas']

    # mu stays linear; log_sigma is piecewise linear
    mu_0, mu_1, log_sigma_0, log_sigma_1, x_breakA, x_breakB = hyperparams

    x_break1 = min([x_breakA, x_breakB])
    x_break2 = max([x_breakA, x_breakB])

    # linear correlation for mu
    mu = mu_0 + x_grid * (mu_1 - mu_0)


    # piecewise linear log_sigma: constant, then changing, then constant
    log_sigma = np.interp(
        x_grid,
        [x_grid.min(), x_break1, x_break2, x_grid.max()],
        [log_sigma_0, log_sigma_0, log_sigma_1, log_sigma_1],
    )
    sigma = 10**log_sigma

    # integrands for likelihood
    integrands = gaussian_pdf(x_grid[:, None], x_maxL[None, :], sigma_meas) * \
                 gaussian_pdf(y_maxL[None, :], mu[:, None],
                                   np.sqrt(sigma_meas**2 + sigma**2)[:, None])

    # integrate over x_grid
    integrated = np.trapezoid(integrands.T, x=x_grid)

    # sum log likelihoods over events
    return np.sum(np.log(integrated))

    
def get_density_linear_corr(data): 
    nsamps = len(data['samples']['mu_0'])
    idxs_downsample = np.random.choice(nsamps, size=1000, replace=False)
    mu_0 = data['samples']['mu_0'][idxs_downsample]
    mu_1 = data['samples']['mu_1'][idxs_downsample]
    log_sigma_0 = data['samples']['log_sigma_0'][idxs_downsample]
    log_sigma_1 = data['samples']['log_sigma_1'][idxs_downsample]    
    delta_mu = mu_1 - mu_0
    delta_log_sigma = log_sigma_1 - log_sigma_0

    # linear correlation between y's gaussian hyper-parameters and x
    mu = mu_0[:, None] + data['x_grid'][None, :] * delta_mu[:, None]
    sigma = 10**(log_sigma_0[:, None] + data['x_grid'][None, :] * delta_log_sigma[:, None])

    density = norm.pdf(data['y_grid'][None, None, :],
                       loc=mu[:, :, None],
                       scale=sigma[:, :, None])

    return density

def get_density_piecewise_linear_corr(data): 
    nsamps = len(data['samples']['$\\mu_{x=0}$'])
    idxs_downsample = np.random.choice(nsamps, size=1000, replace=False)
    mu_0 = data['samples']['$\\mu_{x=0}$'][idxs_downsample]
    mu_1 = data['samples']['$\\mu_{x=1}$'][idxs_downsample]
    log_sigma_0 = data['samples']['$\\log\\sigma_{x=0}$'][idxs_downsample]
    log_sigma_1 = data['samples']['$\\log\\sigma_{x=1}$'][idxs_downsample]
    x_breakA = data['samples']['$x_{\\rm break, A}$'][idxs_downsample]
    x_breakB = data['samples']['$x_{\\rm break, B}$'][idxs_downsample]
    x_break1 = np.minimum(x_breakA, x_breakB)
    x_break2 = np.maximum(x_breakA, x_breakB)

    # Broadcasting shapes: (n_samples, 1) and (1, n_x) -> (n_samples, n_x)
    x = data['x_grid'][None, :]
    b1 = x_break1[:, None]
    b2 = x_break2[:, None]
    m0, m1 = mu_0[:, None], mu_1[:, None]
    ls0, ls1 = log_sigma_0[:, None], log_sigma_1[:, None]

    # linear mu
    mu = m0 + x * (m1 - m0)

    # piecewise log_sigma
    width = b2 - b1
    frac = np.where(width > 0,
                    np.clip((x - b1) / width, 0, 1),
                    (x >= b1).astype(float))
    log_sigma = ls0 + frac * (ls1 - ls0)
    sigma = 10**log_sigma

    density = norm.pdf(data['y_grid'][None, None, :],
                       loc=mu[:, :, None],
                       scale=sigma[:, :, None])

    return density

"""
PLOTTING
"""

def make_cornerplot(samples, labels, truths=None):

    if truths is None: 
        fig = corner.corner(
            samples,
            labels=labels,
            quantiles=[0.5, 0.5, 0.95],
            show_titles=True
        )
    else: 
        fig = corner.corner(
            samples,
            labels=labels,
            truths=truths,
            truth_color='C3',
            quantiles=[0.5, 0.5, 0.95],
            show_titles=True
        ) 
    return fig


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

    if np.ndim(mu) == 0:
        return float(mu), float(std)

    return mu, std

def get_first_percentile(x, y):
    # Get x_{1%} of the distribution y(x)
    C = cumulative_trapezoid(y, x=x, axis=-1, initial=0) # cdf
    C = C / C[..., -1:]          # normalize each trace
    C = np.atleast_2d(C)
    out = np.array([np.interp(0.01, c, x) for c in C])
    return out if y.ndim > 1 else out[0]

def truncated_sd(mu, sigma, a=-1.0, b=1.0):

    _INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)

    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    alpha = (a - mu) / sigma
    beta = (b - mu) / sigma

    # The std is symmetric under (alpha, beta) -> (-beta, -alpha).
    # Flip so alpha <= 0, which keeps ndtr differences numerically well-behaved
    # when the interval sits far in the upper tail.
    flip = alpha > 0
    al = np.where(flip, -beta, alpha)
    be = np.where(flip, -alpha, beta)

    pa = _INV_SQRT_2PI * np.exp(-0.5 * al * al)   # phi(alpha)
    pb = _INV_SQRT_2PI * np.exp(-0.5 * be * be)   # phi(beta)
    Z = ndtr(be) - ndtr(al)

    var = 1.0 + (al * pa - be * pb) / Z - ((pa - pb) / Z) ** 2
    return sigma * np.sqrt(np.maximum(var, 0.0))

def log_prior_uniform(hyperparams, priorDict):
    """
    Uniform prior on every parameter in `hyperparams`.
    !! Note: `hyperparams` must be in the same order priorDict !!
    """
    for i, (param, bounds) in enumerate(priorDict.items()):
        lower, upper = bounds
        # rejecty points outside of the prior bounds by assigning
        # a log likelihood if -infinity (likelihood = 0)
        if not (lower < hyperparams[i] < upper):
            return -np.inf
    return 0.0