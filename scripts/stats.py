from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests
from scipy.stats import binomtest

def wilson(k, n):
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return float(lo), float(hi)

def mcnemar_exact(only_a, only_b):
    if (only_a == 0 and only_b == 0):
        return 1.0
    else:
        return binomtest(only_a, only_a + only_b, 0.5).pvalue

def holm(pvals):
    return multipletests(pvals, method="holm")[1]
