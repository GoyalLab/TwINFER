"""Shared helpers: protein at 20 h of the 6,000-clone (12,000-cell) design, and the bimodality call of one gene.

Cells: synthetic = every cell at time_step 20 of the 6k-clone simulation (6,000 clones x 2 sisters); real = the same number of cells, the first 6,000 clones of
RandomState-free permutation default_rng(101010) of the clone ids in order of appearance (as real_network/analysis_code/run_twinfer.py), both sisters, 20 h after the division
(200 h; EMT 600 h).
Gene class (three classes, chosen by eye on EMT and the cycle-chain networks, 2026-11-10):
  bimodal   Hartigan dip test significant (p < DIP_P and dip statistic >= DIP_MIN, the floor avoids trivial dips at n = 12,000) on log10(1 + protein) OR on the raw protein
  shoulder  not bimodal, but the 2-component Gaussian mixture of the raw protein (divided by its SD) has separation D >= D_SHOULDER: a main peak with a shelf / plateau on one side
  unimodal  everything else
D = |mu1 - mu2| / sqrt((sd1^2 + sd2^2) / 2). Raw protein is used for the shoulder call because the log hides shelves; log is kept for the dip test because it finds Cdh1-like small humps.
"""
# %% Imports
import io
import subprocess

import diptest
from sklearn.mixture import GaussianMixture
import numpy as np
import pandas as pd

# %% Settings
T2, SEED, N_CLONES = 20, 101010, 6000
DIP_P, DIP_MIN, D_SHOULDER = 0.01, 0.005, 2.4


# %% Functions
def read_protein(path, n_genes, t=T2, mrna=False, n_clones=N_CLONES):
    """DataFrame of the protein (and mRNA if mrna) of every gene at time_step t (awk selects first: the files are large); clone_id / replicate present for real files only."""
    header = open(path).readline().strip().split(",")
    keep = ["time_step"] + [c for c in ("clone_id", "replicate") if c in header] + [f"gene_{g + 1}_protein" for g in range(n_genes)] + ([f"gene_{g + 1}_mRNA" for g in range(n_genes)] if mrna else [])
    fields = ",".join(f"${header.index(c) + 1}" for c in keep)
    out = subprocess.run(["awk", "-F,", "-v", "OFS=,", f"NR>1 && ${header.index('time_step') + 1}=={t} {{print {fields}}}", str(path)], capture_output=True, text=True, check=True).stdout
    d = pd.read_csv(io.StringIO(out), header=None, names=keep)
    if "clone_id" in d.columns:                                   # real networks: keep the first 6,000 clones of the seed-101010 permutation
        order = np.random.default_rng(SEED).permutation(d.clone_id.unique())[:n_clones]
        d = d[d.clone_id.isin(order)]
    return d


def bimodality(protein):
    """dip, dip_p, bimodal call of one gene (protein counts of all cells)."""
    y = np.log10(1.0 + np.asarray(protein, float))
    if y.std() == 0:
        return dict(dip=np.nan, dip_p=np.nan, bimodal=False)
    dip, p = diptest.diptest(y)
    return dict(dip=dip, dip_p=p, bimodal=bool(p < DIP_P and dip >= DIP_MIN))


def separation_D(x):
    """Ashman-type separation of a 2-component Gaussian mixture fitted to x (divided by its SD)."""
    x = np.asarray(x, float)
    z = (x / x.std())[:, None]
    m = GaussianMixture(2, n_init=3, random_state=0).fit(z)
    mu, sd = m.means_.ravel(), np.sqrt(m.covariances_.ravel())
    return abs(mu[0] - mu[1]) / np.sqrt((sd[0] ** 2 + sd[1] ** 2) / 2)


def classify_gene(protein):
    """dict: dip_log, p_log, dip_raw, p_raw, D_raw (NaN when bimodal), state in {bimodal, shoulder, unimodal}; a gene with no variance is unimodal."""
    x = np.asarray(protein, float)
    if x.std() == 0:
        return dict(dip_log=np.nan, p_log=np.nan, dip_raw=np.nan, p_raw=np.nan, D_raw=np.nan, state="unimodal")
    dl, pl = diptest.diptest(np.log10(1.0 + x))
    dr, pr = diptest.diptest(x / x.std())
    bimodal = bool((pl < DIP_P and dl >= DIP_MIN) or (pr < DIP_P and dr >= DIP_MIN))
    D = np.nan if bimodal else separation_D(x)
    state = "bimodal" if bimodal else ("shoulder" if D >= D_SHOULDER else "unimodal")
    return dict(dip_log=dl, p_log=pl, dip_raw=dr, p_raw=pr, D_raw=D, state=state)
