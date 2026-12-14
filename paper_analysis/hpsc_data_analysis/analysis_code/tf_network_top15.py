#!/usr/bin/env python3
"""Pair table of the network of the 15 most co-expressed TFs (hPSC endoderm, 15 h).

Figure  : tf_network_top15 (plotted by plot_code/plot_tf_network_top15.py).
TFs     : first 15 distinct TFs down the ranking of all TF-TF pairs by |rho| at 15 h; all 105 pairs among them.
Rules   : co-expression edge = Stage I pair. TwINFER edge = Stage I and |z_rho_Delta| > 1.96. Shared (dashed) = z_rho_s significant, Benjamini-Hochberg
          q <= 0.05 over the Stage I pairs of the 15. Direction head = raw p_dir <= 0.05 (no multiple-testing correction); a direction x -> y is tested only
          when the target y has heritability > 0 at 0 h.
Inputs  : final_figure_data/hpsc_data_analysis/input_folder (made by link_inputs.py).
Output  : plot_data/tf_network_top15_plot_data.csv
Usage   : python tf_network_top15.py      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires: numpy, pandas, scipy.      Runtime: seconds."""
# %% Imports
import os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

# %% Settings
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
DATA = ROOT / "final_figure_data/hpsc_data_analysis"
IN = DATA / "input_folder"
Z_DELTA, Q_SHARED, P_DIR = 1.96, 0.05, 0.05


# %% Functions
def bh(p):
    """Benjamini-Hochberg adjusted p-values (q-values) of ``p``."""
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(r, 1)
    return q


# %% Main
if __name__ == "__main__":
    tfs = pd.read_csv(IN / "tf_top15_list.csv").tf.tolist()
    a = pd.read_csv(IN / "tf_top15_pairs_statistics.csv.gz")
    a = a[a.x.isin(tfs) & a.y.isin(tfs)].reset_index(drop=True)
    assert len(tfs) == 15 and len(a) == 105
    a = a.merge(pd.read_csv(IN / "tf_top15_pairs_direction.csv.gz", usecols=["x", "y", "p_dir_fw", "p_dir_rv"]), on=["x", "y"], how="left", validate="1:1")
    a["call_fw"], a["call_rv"] = a.p_dir_fw <= P_DIR, a.p_dir_rv <= P_DIR
    s = a.pass_stage1_15h.values.astype(bool)
    a["q_rho_s"] = np.nan
    a.loc[s, "q_rho_s"] = bh(2 * norm.sf(a.tw15_z_rho_s[s].abs()))
    a["shared"] = a.q_rho_s <= Q_SHARED
    a["twinfer_edge"] = s & (a.tw15_z_rho_Delta.abs() > Z_DELTA)
    out = a[["x", "y", "s15_rho", "s15_z_rho", "pass_stage1_15h", "tw15_rho_s", "tw15_z_rho_s", "q_rho_s", "shared", "tw15_rho_Delta", "tw15_z_rho_Delta",
             "twinfer_edge", "p_dir_fw", "p_dir_rv", "call_fw", "call_rv"]]
    (DATA / "plot_data").mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA / "plot_data/tf_network_top15_plot_data.csv", index=False)
    e = a[a.twinfer_edge]
    print("Stage I", int(s.sum()), "| TwINFER edges", len(e), "| shared", int(e.shared.sum()), "| with a direction head", int((e.call_fw | e.call_rv).sum()))
