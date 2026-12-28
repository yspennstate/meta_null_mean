# The null mean of inverse-variance weighted meta-analysis statistics

Programs for the simulations, tables and figures of the paper.

Requirements: Python 3 with NumPy and Matplotlib.

Data: the public summary statistics of Tan and Morris, doi 10.5281/zenodo.8017385
(CC BY 4.0). Download `summary_stats.zip` from that record; the programs read it
without unpacking.

To run:

    sh run.sh path/to/summary_stats.zip

The outputs are written to `logs/`, and the figures to this folder.

| Program | Output | Used for |
|---|---|---|
| `ivw_check.py logistic`, `events`, `cox` | `logs/sim_*.log` | mean of the difference of the statistics |
| `ivw_check.py pathwise` | `logs/sim_pathwise.log` | variant-by-variant accuracy |
| `ivw_check.py cond` | `logs/sim_cond.log`, `logs/sim_cond.json` | means given Q |
| `sim_score.py` | `logs/sim_score.log` | mean of the score statistic |
| `pd_formula.py` | `logs/pd/formula.log` | mean Z by allele frequency |
| `pd_meanz.py` | `logs/pd_meanz.log` | tail counts |
| `pd_q2.py` | `logs/pd_q2.log` | slope on the predicted term |
| `pd_jack.py` | `logs/pd_jack.log` | jackknife standard errors |
| `pd_hits2.py` | `logs/pd_hits2.log` | published lead variants |
| `pd_i2.py` | `logs/pd_i2.log` | recovered Q against the reported I^2 |
| `make_fig.py` | `fig_conditional.pdf`, `fig_mean.pdf` | figures |

`pd_sets.py` holds the cohort sizes and event counts of the study.
Random seeds are fixed in the programs.
