# The null mean of inverse-variance weighted meta-analysis statistics and its dependence on heterogeneity

Yitzchak Shmalo

## Abstract

Genome-wide meta-analyses weight cohort estimates by their inverse estimated variances. For binary and time-to-event traits estimate and variance are correlated, so the combined statistic can have a non-zero mean under no effect. We show that to first order it exceeds the stratified score statistic by rQ/(2√S). Here Q is Cochran's heterogeneity statistic, S the total information and r a skewness constant shared by the cohorts, close to 1-2p for Cox regression on an allele of frequency p. The mean of the score statistic does not depend on Q, so that of the weighted statistic rises linearly in Q. Simulations agree. In public Parkinson's disease results on motor progression and mortality the mean Z over variants in all cohorts is 0.119 and 0.156, against 0.109 and 0.160 from the heterogeneity term. Correcting each of six published lead variants by its own Q takes three, all rare, below genome-wide significance, only an indication at such frequencies.

Paper: [meta_null_mean.pdf](meta_null_mean.pdf)

DOI: [10.5281/zenodo.25718196](https://doi.org/10.5281/zenodo.25718196)

Programs for the simulations, tables and figures are in `code/` (see `code/README.md`); `logs/` holds their outputs.
