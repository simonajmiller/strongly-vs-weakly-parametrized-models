import numpy as np
import jax
import jax.numpy as jnp
import numpyro
from jax.scipy.special import logsumexp as LSE
from scipy.special import ndtr

"""
PIXELPOP: MATERN GAUSSIAN-PROCESS FIELD ON A GRID OF BINS

The log density of the population in each bin is a Matern Gaussian random field, written in the
eigenbasis of the nearest-neighbour graph Laplacian of the grid (as in
pixelpop.experimental.car.MaternSPDETransform with pin_dc=True). Hyperparameters:
    log_nu      ~ N(0, 0.5)            Matern smoothness
    log_ranges  ~ U(0, ln n_bins)      correlation length, in units of bins (one per axis in 2D)
    log_sigma   ~ N(0, 2)              ln of the field's marginal standard deviation
The constant (DC) mode of the field is pinned to 0; the normalization fixes it instead.
"""

def laplacian_eigensystem(nbins):
    """Eigenvalues and eigenvectors of the graph Laplacian of a 1D chain of nbins bins."""
    adj = np.diag(np.ones(nbins - 1), 1) + np.diag(np.ones(nbins - 1), -1)
    eigvals, eigvecs = np.linalg.eigh(np.diag(adj.sum(axis=1)) - adj)
    eigvals[0] = 0.
    return jnp.asarray(eigvals), jnp.asarray(eigvecs)


def matern_field(sites, log_sigma, log_ranges, log_nu, eigvals, eigvecs):
    """
    1D Matern field from standard-normal eigenbasis coefficients ``sites``: spectrum
    (1 + rho^2 lambda / 8 nu)^(-(nu + 1/2)/2), scaled so the bin-averaged marginal std is exp(log_sigma).
    """
    nu = jnp.exp(log_nu)
    g = jnp.exp(2 * jnp.squeeze(log_ranges)) / (8 * nu)
    spectrum = (1. + g * eigvals) ** (-(nu + 0.5) / 2)
    spectrum = spectrum.at[0].set(0.)
    scaling = jnp.exp(log_sigma) * jnp.sqrt(spectrum.size / jnp.sum(spectrum ** 2)) * spectrum
    return eigvecs @ (sites * scaling)


def matern_field_2d(sites, log_sigma, log_ranges, log_nu, eig):
    """
    2D Matern field with one correlation length per axis: spectrum
    (1 + g_x lambda_x + g_y lambda_y)^(-(nu + 1)/2), g_i = rho_i^2 / 8 nu. ``eig`` = ((lx, Vx), (ly, Vy)).
    """
    (lx, Vx), (ly, Vy) = eig
    nu = jnp.exp(log_nu)
    g = jnp.exp(2 * log_ranges) / (8 * nu)
    spectrum = (1. + g[0] * lx[:, None] + g[1] * ly[None, :]) ** (-(nu + 1.) / 2)
    spectrum = spectrum.at[0, 0].set(0.)
    scaling = jnp.exp(log_sigma) * jnp.sqrt(spectrum.size / jnp.sum(spectrum ** 2)) * spectrum
    return Vx @ (sites * scaling) @ Vy.T


def box_probabilities(obs, sigma, edges):
    """
    (N, K) probability that each event's Gaussian likelihood (centred on its maxL value ``obs``,
    std ``sigma``: a scalar or one per event) falls in each bin. Assumes no selection effects.
    """
    sigma = jnp.reshape(jnp.asarray(sigma), (-1, 1))
    cdf = jax.scipy.special.ndtr((jnp.asarray(edges)[None, :] - jnp.asarray(obs)[:, None]) / sigma)
    return jnp.diff(cdf, axis=1)


def _run_nuts(model, init, num_warmup, num_samples, thinning, target_accept_prob, max_tree_depth, seed,
              progress_bar):
    kernel = numpyro.infer.NUTS(model, max_tree_depth=max_tree_depth, target_accept_prob=target_accept_prob,
                                init_strategy=numpyro.infer.init_to_value(values=init))
    mcmc = numpyro.infer.MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples, thinning=thinning,
                              progress_bar=progress_bar)
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=('diverging',))
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    samples['divergences'] = int(np.sum(mcmc.get_extra_fields()['diverging']))
    return samples


"""
1D PIXELPOP
"""

def fit_pixelpop_1d(x_maxLs, sigma_meas, x_range=(-1., 1.), nbins=50, num_warmup=10_000, num_samples=5_000,
                    thinning=5, target_accept_prob=0.98, max_tree_depth=10, seed=0, progress_bar=True):
    """
    1D PixelPop with nbins equal bins on x_range, sampled with NUTS.

    Returns a dict of posterior samples: 'bin_heights' (S, nbins) is the log population density in each bin
    (normalized: sum(exp(bin_heights)) * bin width = 1), plus the hyperparameters 'log_sigma', 'log_ranges',
    'log_nu', the eigenbasis coefficients '_eigenbasis_sites', and the number of divergent transitions.
    """
    xbins = jnp.linspace(*x_range, nbins + 1)
    dx = xbins[1] - xbins[0]
    eigvals, eigvecs = laplacian_eigensystem(nbins)
    alpha_matrix = box_probabilities(x_maxLs, sigma_meas, xbins)  # (N, nbins)

    def model():
        log_nu = numpyro.sample('log_nu', numpyro.distributions.Normal(0, 0.5))
        log_ranges = numpyro.sample('log_ranges', numpyro.distributions.Uniform(0, jnp.log(nbins)))
        log_sigma = numpyro.sample('log_sigma', numpyro.distributions.Normal(0, 2))
        _sites = numpyro.sample('_eigenbasis_sites', numpyro.distributions.Normal(0., 1.).expand((nbins,)))
        field = matern_field(_sites.at[0].set(0.), log_sigma, log_ranges, log_nu, eigvals, eigvecs)
        bin_heights = numpyro.deterministic('bin_heights', field - LSE(field) - jnp.log(dx))
        numpyro.factor('log_likelihood', jnp.sum(jnp.log(alpha_matrix @ jnp.exp(bin_heights))))

    init = {'log_nu': 0.0, 'log_ranges': jnp.log(nbins / 2), 'log_sigma': 0.0, '_eigenbasis_sites': jnp.zeros(nbins)}
    return _run_nuts(model, init, num_warmup, num_samples, thinning, target_accept_prob, max_tree_depth, seed,
                     progress_bar)


"""
2D PIXELPOP
"""

def fit_pixelpop_2d(x_obs, y_obs, sigma_meas, x_range=(0., 1.), y_range=(-1., 1.), nbins=(200, 200),
                    num_warmup=2000, num_samples=1000, thinning=1, target_accept_prob=0.9, max_tree_depth=10,
                    seed=1, progress_bar=True, fixed_log_ranges=None, fixed_log_sigma=None, fixed_log_nu=None):
    """
    2D PixelPop on an nbins = (nx, ny) grid over x_range x y_range, sampled with NUTS. Measurement errors
    are independent Gaussians in x and y, sigma_meas = (sigma_x, sigma_y).

    ``fixed_log_ranges=(lx, ly)``, ``fixed_log_sigma``, ``fixed_log_nu``: fix those hyperparameters to the given
    values instead of sampling them (they are still returned, as constants).

    Returns a dict of posterior samples: 'log_density' (S, nx, ny), the normalized log population density in
    each bin; 'log_ranges' (S, 2), 'log_sigma', 'log_nu'; '_eigenbasis_sites'; and the number of divergences.
    """
    nx, ny = nbins
    xedges = np.linspace(*x_range, nx + 1)
    yedges = np.linspace(*y_range, ny + 1)
    dA = (xedges[1] - xedges[0]) * (yedges[1] - yedges[0])
    eig = (laplacian_eigensystem(nx), laplacian_eigensystem(ny))
    Px = box_probabilities(x_obs, sigma_meas[0], xedges)  # (N, nx)
    Py = box_probabilities(y_obs, sigma_meas[1], yedges)  # (N, ny)

    def model():
        if fixed_log_nu is None:
            log_nu = numpyro.sample('log_nu', numpyro.distributions.Normal(0, 0.5))
        else:
            log_nu = numpyro.deterministic('log_nu', jnp.asarray(fixed_log_nu, dtype=float))
        if fixed_log_ranges is None:
            log_ranges = numpyro.sample('log_ranges', numpyro.distributions.Uniform(
                jnp.zeros(2), jnp.log(jnp.array([nx, ny], dtype=float))))
        else:
            log_ranges = numpyro.deterministic('log_ranges', jnp.asarray(fixed_log_ranges, dtype=float))
        if fixed_log_sigma is None:
            log_sigma = numpyro.sample('log_sigma', numpyro.distributions.Normal(0, 2))
        else:
            log_sigma = numpyro.deterministic('log_sigma', jnp.asarray(fixed_log_sigma, dtype=float))
        _sites = numpyro.sample('_eigenbasis_sites', numpyro.distributions.Normal(0., 1.).expand((nx, ny)))
        field = matern_field_2d(_sites.at[0, 0].set(0.), log_sigma, log_ranges, log_nu, eig)
        log_rho = numpyro.deterministic('log_density', field - LSE(field) - jnp.log(dA))
        # event likelihood: sum_ab Px[i, a] rho_ab Py[i, b]
        like = jnp.sum((Px @ jnp.exp(log_rho)) * Py, axis=1)
        numpyro.factor('log_likelihood', jnp.sum(jnp.log(like)))

    init = {'_eigenbasis_sites': jnp.zeros((nx, ny))}
    if fixed_log_nu is None:
        init['log_nu'] = 0.0
    if fixed_log_sigma is None:
        init['log_sigma'] = 0.0
    if fixed_log_ranges is None:
        init['log_ranges'] = jnp.log(jnp.array([nx, ny], dtype=float) / 2)
    return _run_nuts(model, init, num_warmup, num_samples, thinning, target_accept_prob, max_tree_depth, seed,
                     progress_bar)


"""
HYBRID GAUSSIAN-PIXELPOP: y | x ~ N(mu(x), sd(x)) truncated to y_range, with mu(x) and ln sd(x) PixelPop fields in x
"""

def _log_cond_gaussian_like(y_obs, sigma_y, mu, sd, y_range):
    """
    (N, nx) log of int dy N_[y_range](y; mu_a, sd_a) N(y_obs_i; y, sigma_y), in closed form:
    N(y_obs; mu, S) [Phi((hi - m)/s) - Phi((lo - m)/s)] / Z, with S^2 = sd^2 + sigma_y^2 and
    (m, s) the mean and std of y given y_obs.
    """
    ndtr_ = jax.scipy.special.ndtr
    lo, hi = y_range
    y = jnp.asarray(y_obs)[:, None]
    S2 = sd**2 + sigma_y**2
    m = (mu * sigma_y**2 + y * sd**2) / S2
    s = sd * sigma_y / jnp.sqrt(S2)
    log_Z = jnp.log(jnp.clip(ndtr_((hi - mu) / sd) - ndtr_((lo - mu) / sd), 1e-300))
    log_inside = jnp.log(jnp.clip(ndtr_((hi - m) / s) - ndtr_((lo - m) / s), 1e-300))
    return jax.scipy.stats.norm.logpdf(y, mu, jnp.sqrt(S2)) + log_inside - log_Z


def fit_hybrid_gaussian_pixelpop(x_obs, y_obs, sigma_meas, x_range=(0., 1.), y_range=(-1., 1.), nx=200,
                                 num_warmup=2000, num_samples=1000, target_accept_prob=0.9, max_tree_depth=10,
                                 seed=1, progress_bar=True, sd0_prior=(float(np.log(0.1)), 1.),
                                 sd_amp_prior=(-1., 1.)):
    """
    Hybrid model, parametric in y and nonparametric in x: x ~ U(x_range) (fixed), and
    y | x ~ N(mu(x), sd(x)) truncated to y_range, with mu(x) and ln sd(x) piecewise constant on nx x-bins:
        mu(x)    = mu0 + field_mu(x),       mu0 ~ N(0, 1)
        ln sd(x) = ln sd0 + field_sd(x),    ln sd0 ~ N(*sd0_prior)
    Each field is an independent 1D PixelPop (Matern) field with its own hyperparameters; field_mu has the
    PixelPop amplitude prior ln sigma ~ N(0, 2), field_sd has ln sigma ~ N(*sd_amp_prior). The y-measurement
    error is integrated analytically; the x-measurement error by summing over the x-bins.

    Returns a dict of posterior samples: 'mu' (S, nx), 'log_sd' (S, nx), 'mu0', 'log_sd0', the field
    hyperparameters ('log_nu_mu', 'log_range_mu', 'log_sigma_mu', and the same with _sd), and the number of
    divergences.
    """
    xedges = np.linspace(*x_range, nx + 1)
    eigvals, eigvecs = laplacian_eigensystem(nx)
    sigma_x, sigma_y = sigma_meas
    x_obs = np.asarray(x_obs)
    # each event only overlaps the K x-bins within +-5 sigma_x of its x_obs: evaluate those alone
    dx = xedges[1] - xedges[0]
    K = min(nx, int(np.ceil(10 * sigma_x / dx)) + 2)
    start = np.clip(np.floor((x_obs - 5 * sigma_x - xedges[0]) / dx).astype(int), 0, nx - K)
    idx = start[:, None] + np.arange(K)[None, :]                                    # (N, K)
    Px = np.diff(ndtr((xedges[np.c_[idx, idx[:, -1] + 1]] - x_obs[:, None]) / sigma_x), axis=1)
    log_Px = jnp.log(np.clip(Px, 1e-300, None)) - np.log(np.diff(x_range)[0])

    def field(name, amp_prior=(0., 2.)):
        log_nu = numpyro.sample(f'log_nu_{name}', numpyro.distributions.Normal(0, 0.5))
        log_range = numpyro.sample(f'log_range_{name}', numpyro.distributions.Uniform(0., jnp.log(float(nx))))
        log_sigma = numpyro.sample(f'log_sigma_{name}', numpyro.distributions.Normal(*amp_prior))
        sites = numpyro.sample(f'_sites_{name}', numpyro.distributions.Normal(0., 1.).expand((nx,)))
        return matern_field(sites.at[0].set(0.), log_sigma, log_range, log_nu, eigvals, eigvecs)

    def model():
        mu0 = numpyro.sample('mu0', numpyro.distributions.Normal(0., 1.))
        mu = numpyro.deterministic('mu', mu0 + field('mu'))
        log_sd0 = numpyro.sample('log_sd0', numpyro.distributions.Normal(*sd0_prior))
        log_sd = numpyro.deterministic('log_sd', log_sd0 + field('sd', sd_amp_prior))
        log_g = _log_cond_gaussian_like(y_obs, sigma_y, mu[idx], jnp.exp(log_sd[idx]), y_range)
        numpyro.factor('log_likelihood', jnp.sum(LSE(log_Px + log_g, axis=1)))

    init = {'mu0': 0., '_sites_mu': jnp.zeros(nx), '_sites_sd': jnp.zeros(nx), 'log_sd0': sd0_prior[0]}
    for name in ('mu', 'sd'):
        init.update({f'log_nu_{name}': 0., f'log_range_{name}': np.log(nx / 2.), f'log_sigma_{name}': -1.})
    return _run_nuts(model, init, num_warmup, num_samples, 1, target_accept_prob, max_tree_depth, seed,
                     progress_bar)


"""
POSTERIOR SUMMARIES
"""

def conditional_mean_std_binned(density, yedges):
    """Mean and std of y within each x-column of piecewise-constant densities: (..., nx, ny) -> (..., nx) each."""
    yc = 0.5 * (yedges[1:] + yedges[:-1])
    dy = yedges[1] - yedges[0]
    w = density / density.sum(axis=-1, keepdims=True)
    m = np.sum(w * yc, axis=-1)
    second = np.sum(w * (yc**2 + dy**2 / 12), axis=-1)
    return m, np.sqrt(second - m**2)


def truncnorm_mean_std(mu, sd, y_range, sd_uniform=100.):
    """
    Mean and std of N(mu, sd) truncated to y_range, in closed form (any shape). Where sd > sd_uniform the
    closed form cancels catastrophically; the distribution is then uniform on y_range to relative accuracy
    ~(range / sd)^2, and the uniform's values are returned.
    """
    phi = lambda z: np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    a, b = (y_range[0] - mu) / sd, (y_range[1] - mu) / sd
    with np.errstate(all='ignore'):
        Z = ndtr(b) - ndtr(a)
        r = (phi(a) - phi(b)) / Z
        mean = mu + sd * r
        var = sd**2 * (1 + (np.where(np.isfinite(a), a, 0.) * phi(a) - np.where(np.isfinite(b), b, 0.) * phi(b)) / Z
                       - r**2)
    wide = sd > sd_uniform
    mean = np.where(wide, 0.5 * (y_range[0] + y_range[1]), mean)
    std = np.where(wide, (y_range[1] - y_range[0]) / np.sqrt(12), np.sqrt(np.clip(var, 0., None)))
    return mean, std


def truncnorm_pdf(y, mu, sd, y_range, sd_uniform=100.):
    """pdf of N(mu, sd) truncated to y_range (uniform on y_range where sd > sd_uniform, as above)."""
    a, b = (y_range[0] - mu) / sd, (y_range[1] - mu) / sd
    with np.errstate(all='ignore'):
        pdf = np.exp(-0.5 * ((y - mu) / sd)**2) / (np.sqrt(2 * np.pi) * sd * (ndtr(b) - ndtr(a)))
    inside = (y >= y_range[0]) & (y <= y_range[1])
    return np.where(inside, np.where(sd > sd_uniform, 1 / (y_range[1] - y_range[0]), pdf), 0.)
