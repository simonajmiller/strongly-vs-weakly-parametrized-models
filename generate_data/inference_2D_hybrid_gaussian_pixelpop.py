"""
Inference with the Hybrid Gaussian-PixelPop model for 2D populations: y | x is a Gaussian, truncated to
y in [-1, 1], whose mean mu(x) and log width ln sd(x) are 1D PixelPop fields in x (200 bins on x in [0, 1]).
See pixelpop_functions.fit_hybrid_gaussian_pixelpop for the model and its priors.

    python inference_2D_hybrid_gaussian_pixelpop.py              # every run in RUNS
    python inference_2D_hybrid_gaussian_pixelpop.py s0.15_N300   # only runs whose population key contains this

Loads ./data/2D_true_pop_<key>.h5 (from generate_2D_true_pops.ipynb) and saves
./data/inference_2D_hybrid_gaussian_pixelpop_<key>.h5. Runs whose output file exists are skipped.

Each fit is one NUTS chain, 2000 warmup steps and 1000 draws; ~5-15 minutes on a GPU. Mind thread limits on
shared machines: set OMP_NUM_THREADS=1.
"""
import os
import sys

import h5ify
import numpy as np

import pixelpop_functions as ppf
import true_pops

DATAFOLDER = './data/'
NX = 200
MCMC_SETTINGS = dict(num_warmup=2000, num_samples=1000, target_accept_prob=0.9, seed=1)
# width priors: ln sd0 ~ N(ln 0.1, 1); ln marginal std of the ln sd(x) field ~ N(-1, 1)
PRIORS = dict(sd0_prior=(float(np.log(0.1)), 1.), sd_amp_prior=(-1., 1.))

RUNS = [
    'Uniform_x_Gaussian_marginal_y_s0.15_N300',
    'Uniform_x_Gaussian_marginal_y_s0.01_N1000',
    'Uniform_x_Uniform_marginal_y_s0.15_N300',
]


def summarize(samples, settings, ny_grid=801):
    """Posterior summaries of a hybrid Gaussian-PixelPop fit."""
    y_range = true_pops.Y_RANGE_2D
    x_edges = np.linspace(*true_pops.X_RANGE_2D, NX + 1)
    y_grid = np.linspace(*y_range, ny_grid)
    mu, sd = np.asarray(samples['mu'], dtype=float), np.exp(np.asarray(samples['log_sd'], dtype=float))  # (S, NX)

    # mean and std of y | x (after truncation to y_range)
    mu_y, sigma_y = ppf.truncnorm_mean_std(mu, sd, y_range)

    # p(y | x) on y_grid in each x-column; p(x, y) = p(y | x) / (x range) = p(y | x), since x ~ U(0, 1)
    quantiles = (0.05, 0.5, 0.95)
    py_given_x_quantiles = np.stack([
        np.quantile(ppf.truncnorm_pdf(y_grid[None, :], mu[:, i, None], sd[:, i, None], y_range), quantiles, axis=0)
        for i in range(NX)
    ], axis=1)  # (3, NX, ny_grid)

    out = {
        'x_edges': x_edges,
        'y_grid': y_grid,
        'py_given_x_quantiles': py_given_x_quantiles.astype(np.float32),
        'mu_y_samples': mu_y,        # (S, NX)
        'sigma_y_samples': sigma_y,  # (S, NX)
        'mu_y_quantiles': np.quantile(mu_y, quantiles, axis=0),
        'sigma_y_quantiles': np.quantile(sigma_y, quantiles, axis=0),
        # model parameters: location and log scale of the (untruncated) Gaussian in each x-bin
        'mu': np.asarray(samples['mu']),
        'log_sd': np.asarray(samples['log_sd']),
        'mcmc_settings': settings,
    }
    # offsets and field hyperparameters
    for k in ('mu0', 'log_sd0', 'log_nu_mu', 'log_range_mu', 'log_sigma_mu', 'log_nu_sd', 'log_range_sd',
              'log_sigma_sd', 'divergences'):
        if k in samples:
            out[k] = samples[k]
    return out


def savename(key):
    return f'inference_2D_hybrid_gaussian_pixelpop_{key}.h5'


if __name__ == '__main__':
    only = sys.argv[1:]
    for key in RUNS:
        if only and not any(o in key for o in only):
            continue
        if os.path.exists(DATAFOLDER + savename(key)):
            print(f'{savename(key)} exists; skipping')
            continue

        print(f'Conducting inference on: {key}...', flush=True)
        data = h5ify.load(DATAFOLDER + f'2D_true_pop_{key}.h5')

        samples = ppf.fit_hybrid_gaussian_pixelpop(
            data['x_maxL'], data['y_maxL'], (data['sig_meas'], data['sig_meas']),
            x_range=true_pops.X_RANGE_2D, y_range=true_pops.Y_RANGE_2D, nx=NX, **MCMC_SETTINGS, **PRIORS
        )

        h5ify.save(DATAFOLDER + savename(key), summarize(samples, dict(MCMC_SETTINGS, **PRIORS)))
