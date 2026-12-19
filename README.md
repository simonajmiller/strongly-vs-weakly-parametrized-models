_Presently the figure genertation folder in this repository is a work in progress; please email `simona.miller@ligo.org` with any questions._

[![Static Badge](https://img.shields.io/badge/arXiv-2612.18010-%23B31B1B)](https://doi.org/10.48550/arXiv.2612.18010)

# Strongly- vs. Weakly-Parametrized Models for Gravitational-wave Population Analyses: Toy models

This repository accompanies the paper _**Put priors on what you want to measure: strongly- versus weakly-parametrized models in gravitational-wave population analyses**_ by S. J. Miller, J. Heinzel, A. M. Farah, and S. Alvarez-Lopez (2026).

The repository is organizes as follows: 
- `generate_data`: contains notebooks and scripts to generate all data used in the paper, including conducting hierarchical inference; the data are saved in `generate_data/data` as `.h5` files
- `make_figures`: contains notebooks and scripts to generate all figures in the paper, using the above data; figures are saved in `make_figures/figures` 

If you use any of the code or data herein, we request that you cite Miller et. al. 2026: 

```bibtex
@article{Miller:2026jvo,
    author = "Miller, Simona J. and Heinzel, Jack and Farah, Amanda M. and {\'A}lvarez-L{\'o}pez, Sof{\'\i}a",
    title = "{Put priors on what you want to measure: strongly- versus weakly-parametrized models in gravitational-wave population analyses}",
    eprint = "2612.18010",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    reportNumber = "LIGO-P2600610",
    month = "12",
    year = "2026"
}
```
