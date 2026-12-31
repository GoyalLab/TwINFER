#!/usr/bin/env python3
"""Edge table of the network of TwINFER's direction calls (hESC endoderm, 15 h).

Figure  : twinfer_calls_network (plotted by plot_code/plot_twinfer_calls_network.py).
Calls   : TF-target pairs that pass Stage I with heritability > 0 at 0 h in both genes; Benjamini-Hochberg (FDR 0.05) over both directions of all pairs
          (the TwINFER calls of direction_vs_standins.py).
Columns : regulator, target (called direction), rho_dag of the called direction (edge colour and head), z_rho_s of the pair and its q value from a
          Benjamini-Hochberg over the called pairs only (dashed edge if q <= 0.05), plus p_dir, Stage I rho and z_rho_Delta.
Inputs  : final_figure_data/hesc_data_analysis/input_folder (made by link_inputs.py).
Output  : plot_data/twinfer_calls_network_plot_data.csv
Usage   : python3 twinfer_calls_network.py      Root = env TWINFER_PROJECT_ROOT, else five levels above the code folder.
Requires: numpy, pandas, scipy, twinfer (package/).      Runtime: about 2 minutes."""
# %% Imports
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

# %% Settings
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "package"))        # REMINDER: replace with the pip-installed twinfer at release
from twinfer.inference.coexpression_decomposition_z_scores import benjamini_hochberg

ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", HERE.parents[5]))
DATA = ROOT / "final_figure_data/hesc_data_analysis"
IN = DATA / "input_folder"
FDR_CALLS, Q_SHARED = 0.05, 0.05


# %% Main
if __name__ == "__main__":
    a = pd.read_csv(IN / "tf_pairs.csv.gz", usecols=["x", "y", "p_dir_fw", "p_dir_rv", "rho_dag_fw", "rho_dag_rv", "s15_rho", "tw15_z_rho_s", "tw15_z_rho_Delta"])
    q = benjamini_hochberg(np.r_[a.p_dir_fw.fillna(1).values, a.p_dir_rv.fillna(1).values])
    fw, rv = q[:len(a)] <= FDR_CALLS, q[len(a):] <= FDR_CALLS
    assert not (fw & rv).any()
    c = a[fw | rv].copy()
    c["dir"] = np.where(fw[fw | rv], "fw", "rv")
    for name in ("rho_dag", "p_dir"):
        c[name] = np.where(c.dir == "fw", c[f"{name}_fw"], c[f"{name}_rv"])
    c["regulator"], c["target"] = np.where(c.dir == "fw", c.x, c.y), np.where(c.dir == "fw", c.y, c.x)
    assert c.tw15_z_rho_s.notna().all()
    c["q_rho_s"] = benjamini_hochberg(2 * norm.sf(c.tw15_z_rho_s.abs()))
    c["shared"] = c.q_rho_s <= Q_SHARED
    out = c[["x", "y", "dir", "regulator", "target", "rho_dag", "p_dir", "s15_rho", "tw15_z_rho_s", "q_rho_s", "shared", "tw15_z_rho_Delta"]].sort_values(["x", "y"])
    (DATA / "plot_data").mkdir(parents=True, exist_ok=True)
    out.to_csv(DATA / "plot_data/twinfer_calls_network_plot_data.csv", index=False)
    print(len(out), "calls |", int((out.dir == "fw").sum()), "TF -> target |", int(out.shared.sum()), "shared")
