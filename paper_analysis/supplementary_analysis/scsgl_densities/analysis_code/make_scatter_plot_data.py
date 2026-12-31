"""Plot data of the SCSGL density scatter plots.
Input: analysis_data/replicates.csv (score.py).
Output: scsgl_density_scatter_plot_data.csv, one row per network and design (all networks).
Networks in which the resampling approach of the scSGL paper (columns *_procedure) ran: mean over the
replicates in which it ran, the same replicates for both settings. Networks in which it never ran: mean of the
default over all replicates, no procedure value.
Also prints the paired comparison (difference = procedure - default over networks).
Usage: python3 make_scatter_plot_data.py"""

import os
import pathlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t as student, wilcoxon

H = (
    pathlib.Path(os.environ["TWINFER_PROJECT_ROOT"])
    / "final_figure_data/supplementary_analysis/scsgl_densities"
)
d = pd.read_csv(H / "analysis_data/replicates.csv")
rows = []
# cycle_g3, undirected: base rate 1, so AUPRC / base rate = 1 for any ranking, as in the benchmark tables
every_pair_true = ~d.scorable
d.loc[every_pair_true, ["auprc_x_default", "topk_f1_default"]] = 1.0
d.loc[every_pair_true & (d.status == "ran"), "topk_f1_procedure"] = 1.0
d.loc[every_pair_true & (d.status == "ran"), "auprc_x_procedure"] = 1.0
for (design, net), g in d.groupby(["design", "network"]):
    ran = g[g.auprc_x_procedure.notna()]
    use = ran if len(ran) else g
    rows.append(
        dict(
            time_points=design.split("_", 1)[1],
            network_set=design.split("_")[0].capitalize(),
            network=net,
            replicates=len(g),
            replicates_ran=len(ran),
            auprc_over_base_default=use.auprc_x_default.mean(),
            auprc_over_base_procedure=ran.auprc_x_procedure.mean() if len(ran) else np.nan,
            topk_f1_default=use.topk_f1_default.mean(),
            topk_f1_procedure=ran.topk_f1_procedure.mean() if len(ran) else np.nan,
        )
    )
r = pd.DataFrame(rows)
r.to_csv(H / "plot_data/scsgl_density_scatter_plot_data.csv", index=False)
for k, g in r.groupby(["network_set", "time_points"]):
    x = g.dropna()
    v = x.auprc_over_base_procedure - x.auprc_over_base_default
    h = student.ppf(0.975, len(v) - 1) * v.sem()
    print(
        k,
        "ran",
        len(x),
        "never ran",
        len(g) - len(x),
        "| mean difference %+.3f, 95%% CI %+.3f to %+.3f | median |difference| %.3f, max %.2f "
        "| procedure higher %d, lower %d | Pearson r %.2f | Wilcoxon p %.2f"
        % (
            v.mean(),
            v.mean() - h,
            v.mean() + h,
            v.abs().median(),
            v.abs().max(),
            (v > 1e-9).sum(),
            (v < -1e-9).sum(),
            pearsonr(x.auprc_over_base_default, x.auprc_over_base_procedure)[0],
            wilcoxon(v).pvalue,
        ),
    )
