"""
Inference with the 2D PixelPop model for 2D populations.

    python inference_2D_pixelpop.py              # every run in RUNS, in order
    python inference_2D_pixelpop.py s0.15_N300   # only runs whose output name contains this

Loads ./data/2D_true_pop_<key>.h5 (from generate_2D_true_pops.ipynb) and saves
./data/inference_2D_pixelpop_<key>.h5 (fixed-kernel runs: inference_2D_pixelpop_fixed_kernel_<key>.h5).
Runs whose output file exists are skipped. The full posterior draws of the 200 x 200 log density (~160 MB per
fit, too large for the data release) are also saved to ./pixelpop_samples/, for any further post-processing.

Bins: 200 x 200 on x in [0, 1], y in [-1, 1]. Each fit is one NUTS chain, 2000 warmup steps and 1000 draws.
Run on a GPU: a fit takes ~10 minutes to 2 hours there, and is impractically slow on a CPU. Mind thread limits on shared
machines: set OMP_NUM_THREADS=1.

"Fixed kernel" runs (Figure 11) fit the uncorrelated population with every field hyperparameter (both correlation
lengths, the marginal std and the smoothness) fixed to its posterior median from the fit to the correlated
(piecewise-linear) population with the same N_obs and sigma_meas, which must be run first.
"""
import os
import sys

import h5ify
import numpy as np

import pixelpop_functions as ppf
import true_pops

DATAFOLDER = './data/'
SAMPLESFOLDER = './pixelpop_samples/'
NBINS = (200, 200)
MCMC_SETTINGS = dict(num_warmup=2000, num_samples=1000, target_accept_prob=0.9, seed=1)

# (output name, population key, key of the fit whose hyperparameter medians are used, or None to sample them)
RUNS = [
    ('Uniform_x_Gaussian_marginal_y_s0.15_N300', 'Uniform_x_Gaussian_marginal_y_s0.15_N300', None),
    ('Uniform_x_Gaussian_marginal_y_s0.01_N1000', 'Uniform_x_Gaussian_marginal_y_s0.01_N1000', None),
    ('Uniform_x_Uniform_marginal_y_s0.15_N300', 'Uniform_x_Uniform_marginal_y_s0.15_N300', None),
    ('Uniform_x_Gaussian_marginal_y_uncorrelated_s0.15_N300',
     'Uniform_x_Gaussian_marginal_y_uncorrelated_s0.15_N300', None),
    ('Uniform_x_Gaussian_marginal_y_uncorrelated_s0.01_N1000',
     'Uniform_x_Gaussian_marginal_y_uncorrelated_s0.01_N1000', None),
    ('fixed_kernel_Uniform_x_Gaussian_marginal_y_uncorrelated_s0.15_N300',
     'Uniform_x_Gaussian_marginal_y_uncorrelated_s0.15_N300', 'Uniform_x_Gaussian_marginal_y_s0.15_N300'),
    ('fixed_kernel_Uniform_x_Gaussian_marginal_y_uncorrelated_s0.01_N1000',
     'Uniform_x_Gaussian_marginal_y_uncorrelated_s0.01_N1000', 'Uniform_x_Gaussian_marginal_y_s0.01_N1000'),
]


def savename(name):
    return f'inference_2D_pixelpop_{name}.h5'


def fixed_kernel_from(name):
    """Every field hyperparameter fixed to its posterior median in the saved fit ``name``."""
    path = DATAFOLDER + savename(name)
    if not os.path.exists(path):
        raise SystemExit(f'{path} not found: run that fit first')
    fit = h5ify.load(path)
    return dict(fixed_log_ranges=(float(np.median(fit['log_ranges'][:, 0])), float(np.median(fit['log_ranges'][:, 1]))),
                fixed_log_sigma=float(np.median(fit['log_sigma'])), fixed_log_nu=float(np.median(fit['log_nu'])))


def summarize(samples, settings):
    """Posterior summaries of a 2D PixelPop fit."""
    nx, ny = NBINS
    x_edges = np.linspace(*true_pops.X_RANGE_2D, nx + 1)
    y_edges = np.linspace(*true_pops.Y_RANGE_2D, ny + 1)
    density = np.exp(np.asarray(samples['log_density'], dtype=float))  # (S, nx, ny), p(x, y) in each bin

    # p(y | x) in each x-column: each column normalized in y
    py_given_x = density / (density.sum(axis=-1, keepdims=True) * np.diff(y_edges))

    # mean and std of y | x in each x-column (density uniform within each bin)
    mu_y, sigma_y = ppf.conditional_mean_std_binned(density, y_edges)

    quantiles = (0.05, 0.5, 0.95)
    out = {
        'x_edges': x_edges,
        'y_edges': y_edges,
        'density_quantiles': np.quantile(density, quantiles, axis=0).astype(np.float32),        # (3, nx, ny)
        'py_given_x_quantiles': np.quantile(py_given_x, quantiles, axis=0).astype(np.float32),  # (3, nx, ny)
        'mu_y_samples': mu_y,                                                                   # (S, nx)
        'sigma_y_samples': sigma_y,                                                             # (S, nx)
        'mu_y_quantiles': np.quantile(mu_y, quantiles, axis=0),
        'sigma_y_quantiles': np.quantile(sigma_y, quantiles, axis=0),
        # field hyperparameters (constant if fixed)
        'log_ranges': np.asarray(samples['log_ranges']),  # (S, 2): x and y correlation lengths, ln(number of bins)
        'log_sigma': np.asarray(samples['log_sigma']),
        'log_nu': np.asarray(samples['log_nu']),
        'mcmc_settings': settings,
    }
    if 'divergences' in samples:
        out['divergences'] = samples['divergences']
    return out


if __name__ == '__main__':
    only = sys.argv[1:]
    os.makedirs(SAMPLESFOLDER, exist_ok=True)
    for name, key, fixed_from in RUNS:
        if only and not any(o in name for o in only):
            continue
        if os.path.exists(DATAFOLDER + savename(name)):
            print(f'{savename(name)} exists; skipping')
            continue

        print(f'Conducting inference: {name}...', flush=True)
        data = h5ify.load(DATAFOLDER + f'2D_true_pop_{key}.h5')
        settings = dict(MCMC_SETTINGS, **({} if fixed_from is None else fixed_kernel_from(fixed_from)))

        samples = ppf.fit_pixelpop_2d(
            data['x_maxL'], data['y_maxL'], (data['sig_meas'], data['sig_meas']),
            x_range=true_pops.X_RANGE_2D, y_range=true_pops.Y_RANGE_2D, nbins=NBINS, **settings
        )

        np.savez(SAMPLESFOLDER + f'pixelpop_2D_{name}.npz', **samples)
        h5ify.save(DATAFOLDER + savename(name), summarize(samples, settings))
