#!/usr/bin/env python3
"""Edge table of the network of TwINFER's direction calls (hESC endoderm, 15 h).

Figure  : twinfer_calls_network (plotted by plot_code/plot_twinfer_calls_network.py).
Calls   : TF-target pairs that pass Stage I with heritability > 0 at 0 h in both genes; Benjamini-Hochberg (FDR 0.1) over both directions of all pairs
          (the TwINFER calls of direction_vs_standins.py).
Columns : regulator, target (called direction), rho_dagger of the called direction (edge colour and head), z_rho_s of the pair and its q value from a
          Benjamini-Hochberg over the called pairs only (dashed edge if q <= 0.05), plus p_dir, Stage I rho and z_rho_Delta.
Inputs  : final_figure_data/hesc_data_analysis/input_folder (made by link_inputs.py).
Output  : plot_data/twinfer_calls_network_plot_data.csv
Usage   : python twinfer_calls_network.py      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires: numpy, pandas, scipy.      Runtime: about 2 minutes."""
# %% Imports
import os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

# %% Settings
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
DATA = ROOT / "final_figure_data/hesc_data_analysis"
IN = DATA / "input_folder"
FDR_CALLS, Q_SHARED = 0.1, 0.05


# %% Functions
def bh(p):
    """Benjamini-Hochberg adjusted p-values (q-values) of ``p``."""
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = p[o] * n / np.arange(1, n + 1); r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty(n); q[o] = np.minimum(r, 1)
    return q


# %% Main
if __name__ == "__main__":
    a = pd.read_csv(IN / "tf_pairs.csv.gz", usecols=["x", "y", "p_dir_fw", "p_dir_rv", "rho_dag_fw", "rho_dag_rv", "s15_rho", "tw15_z_rho_s", "tw15_z_rho_Delta"])
    q = bh(np.r_[a.p_dir_fw.fillna(1).values, a.p_dir_rv.fillna(1).values])
    fw, rv = q[:len(a)] <= FDR_CALLS, q[len(a):] <= FDR_CALLS
    assert not (fw & rv).any()
    c = a[fw | rv].copy()
    c["dir"] = np.where(fw[fw | rv], "fw", "rv")
    for new, old in (("rho_dagger", "rho_dag"), ("p_dir", "p_dir")):
        c[new] = np.where(c.dir == "fw", c[f"{old}_fw"], c[f"{old}_rv"])
    c["regulator"], c["target"] = np.where(c.dir == "fw", c.x, c.y), np.where(c.dir == "fw", c.y, c.x)
    assert c.tw15_z_rho_s.notna().all()
    c["q_rho_s"] = bh(2 * norm.sf(c.tw15_z_rho_s.abs()))
    c["shared"] = c.q_rho_s <= Q_SHARED
    out = c[["x", "y", "dir", "regulator", "target", "rho_dagger", "p_dir", "s15_rho", "tw15_z_rho_s", "q_rho_s", "shared", "tw15_z_rho_Delta"]].sort_values(["x", "y"])
    (DATA / "plot_data").mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA / "plot_data/twinfer_calls_network_plot_data.csv", index=False)
    print(len(out), "calls |", int((out.dir == "fw").sum()), "TF -> target |", int(out.shared.sum()), "shared")
