"""
Inference with the 1D PixelPop model for 1D populations.

    python inference_1D_pixelpop.py              # every run in RUNS
    python inference_1D_pixelpop.py Gaussian     # only runs whose population key contains this

Loads ./data/1D_true_pop_<key>.h5 (from generate_1D_true_pops.ipynb) and saves
./data/inference_1D_pixelpop_<nbins>bins_<key>.h5. Runs whose output file exists are skipped.

PixelPop bins span the domain x in [-1, 1]. Each fit is one NUTS chain: 10000 warmup steps, then 5000 steps
thinned by 5 (1000 posterior draws). On a GPU a fit takes minutes to a few hours (the Gaussian population, the
slowest, took ~6 hours); on a CPU, longer. Mind thread limits on shared machines: set OMP_NUM_THREADS=1.
"""
import os
import sys

import h5ify
import numpy as np
from scipy.integrate import cumulative_trapezoid

import functions as func
import pixelpop_functions as ppf

DATAFOLDER = './data/'
X_RANGE = (-1., 1.)

# (population key, number of bins, MCMC settings that differ from fit_pixelpop_1d's defaults)
HIGH_INFO = dict(target_accept_prob=0.8, max_tree_depth=8)  # sigma_meas = 0.01: shorter trajectories suffice
RUNS = [
    ('Skewnormal_s0.15_N300', 50, {}),
    ('Skewnormal_s0.15_N300', 100, {}),
    ('Skewnormal_s0.15_N300', 200, {}),
    ('Skewnormal_s0.01_N1000', 50, HIGH_INFO),
    ('Skewnormal_s0.01_N1000', 200, HIGH_INFO),
    ('Gaussian_s0.15_N300', 50, {}),
    ('Uniform_s0.15_N300', 50, {}),
    ('Bimodal_s0.15_N300', 50, {}),
]


def summarize(samples, nbins, x_grid, settings):
    """Posterior summaries of a 1D PixelPop fit, in the format of inference_1D_dirichlet_binned.ipynb."""
    bin_edges = np.linspace(*X_RANGE, nbins + 1)
    bin_densities = np.exp(np.asarray(samples['bin_heights'], dtype=float))  # (S, nbins), normalized densities

    # population traces
    pixelpop_population = func.binned_population_model(x_grid, bin_densities, bin_edges)

    # get moments
    mu_hist, sigma_hist = func.get_mean_std(x_grid, pixelpop_population)

    # distribution quantiles
    lower, med, upper = np.quantile(pixelpop_population, (0.05, 0.5, 0.95), axis=0)

    # cdfs
    _cdf = cumulative_trapezoid(pixelpop_population, x_grid, axis=-1)
    cdf = np.pad(_cdf, ((0, 0), (1, 0)), mode='constant', constant_values=0)
    lower_cdf, med_cdf, upper_cdf = np.quantile(cdf, (0.05, 0.5, 0.95), axis=0)

    # 1st percentiles of the traces
    min_hist = func.get_first_percentile(x_grid, pixelpop_population)

    out = {
        'mu_hist': mu_hist,
        'sigma_hist': sigma_hist,
        'min_hist': min_hist,
        'pop_quantiles': [lower, med, upper],
        'cdf_quantiles': [lower_cdf, med_cdf, upper_cdf],
        'x_grid': x_grid,
        # PixelPop posterior draws: population density in each bin, and the field's hyperparameters
        'bin_edges': bin_edges,
        'bin_densities': bin_densities,
        'log_sigma': np.asarray(samples['log_sigma']),
        'log_range': np.asarray(samples['log_ranges']),  # correlation length, ln(number of bins)
        'log_nu': np.asarray(samples['log_nu']),
        'mcmc_settings': settings,
    }
    if 'divergences' in samples:
        out['divergences'] = samples['divergences']
    return out


def savename(key, nbins):
    return f'inference_1D_pixelpop_{nbins}bins_{key}.h5'


if __name__ == '__main__':
    only = sys.argv[1:]
    for key, nbins, mcmc_settings in RUNS:
        if only and not any(o in key for o in only):
            continue
        if os.path.exists(DATAFOLDER + savename(key, nbins)):
            print(f'{savename(key, nbins)} exists; skipping')
            continue

        print(f'Conducting inference on: {key}, {nbins} bins...', flush=True)
        data = h5ify.load(DATAFOLDER + f'1D_true_pop_{key}.h5')

        samples = ppf.fit_pixelpop_1d(
            data['x_maxL'], data['sigma_meas_per_event'], x_range=X_RANGE, nbins=nbins, **mcmc_settings
        )

        h5ify.save(DATAFOLDER + savename(key, nbins), summarize(samples, nbins, data['x_grid'], mcmc_settings))
