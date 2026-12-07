"""One figure per network set (synthetic, real) with two panels from the saved plot data of the nonedge_correlated figures:
  left   fraction of the correlated non-edge pairs (Spearman p < 0.01, no edge; all classes) of the SPEARMAN top-k that each call corrects = 1 - (number in the call / number in the SPEARMAN top-k) of the same replicate set (SPEARMAN is the reference, no bar);
         TwINFER regulation (pairs with scenario 2 or 3) and the top-k of TwINFER and the BEELINE methods
  right  the directed outcomes of the top-k calls of TwINFER, GENIE3, GRNBoost2 and SCODE as a fraction of the edge pairs of the type (one-sided: exactly one direction is an edge; two-sided: both are):
         three bars per method: true negatives (light orange; no-edge pairs with neither orientation called), true both edges inferred (medium orange; two-sided edge pairs with both true edges called),
         correct direction inferred, no additional edge (dark orange; one-sided edge pairs with the true direction called and the reverse not)
Bars = mean over the 10 replicate sets, dots = each replicate set.
Inputs  : <plot_data>/<set>_nonedge_correlated_counts_by_replicate.csv (plot_nonedge_correlated_by_replicate.py) and <set>_directed_errors_by_pair_type.csv (plot_directed_errors_by_pair_type.py)
Outputs : final_plots/benchmarks/<set>_network/nonedge_correlated/<set>_nonedge_and_direction.pdf  (no new plot data: it is drawn from the two csv files above)
Usage   : source env.sh; python plot_nonedge_and_direction.py
Requires: numpy, pandas, matplotlib
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# from paper_analysis.benchmarks.compute_spearman_baseline import FIGURE, ROOT      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code.compute_spearman_baseline import FIGURE, ROOT
# from paper_analysis.benchmarks.plot_nonedge_correlated_by_replicate import RNG, save      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_by_replicate import RNG, save
# from paper_analysis.benchmarks.plot_nonedge_correlated_paths import SCRATCH, bracket      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.plot_code.plot_nonedge_correlated_paths import SCRATCH, bracket

GREY = "#8C8C8C"
# ORDER_LEFT = ["SPEARMAN top-k", "TwINFER regulation", ...)      [2026-11-12 replaced: SPEARMAN is the reference (0 corrected), no bar]
ORDER_LEFT = ["TwINFER regulation", "TwINFER top-k", "GENIE3 top-k", "GRNBoost2 top-k", "PIDC top-k", "PPCOR top-k", "SCODE top-k", "SCSGL top-k"]
ORDER_RIGHT = ["TwINFER", "GENIE3", "GRNBoost2", "SCODE"]
# RIGHT = (..., ("no edge inferred", "no_edge_inferred_rate"))      [2026-11-12 removed: the grey bar is not shown]
# RIGHT = (("correct direction inferred", "correct_direction_inferred_rate"), ("both directions inferred", "both_directions_inferred_two_sided_rate"))
# [2026-11-12 replaced: correct direction inferred / both directions inferred (two-sided pairs); now the two bars below, both on the one-sided edge pairs]
# RIGHT = (("correct edge inferred", "#E8C29C"), ("correct edge inferred, no additional edge", "#C97B2E"))
# [2026-11-12 replaced: two bars (correct edge inferred / + no additional edge); one bar is enough, extra counting is simply not counted as correct]
# RIGHT = (("correct edge inferred, no additional edge", "#C97B2E"),)      [2026-11-12 replaced: both bars again, as asked]
# RIGHT = (("correct direction inferred", "#E8C29C", "any"), ("correct direction inferred, no additional edge", "#C97B2E", "strict"))      [2026-11-12 replaced: + true both edges inferred]
# RIGHT = (... three bars without the true negatives)      [2026-11-12 replaced: + true negatives]
# RIGHT = (... + the light "correct direction inferred" bar)      [2026-11-12 replaced: three bars in this order]
# RIGHT = (("true negatives", "#8C8C8C", ...), ("true both edges inferred", "#285C9A", ...), ("correct direction inferred, no additional edge", "#C97B2E", "strict"))      [2026-11-12 replaced: three shades of orange]
RIGHT = (("true negatives", "#EBCBA5", "no_edge_inferred_rate"), ("true both edges inferred", "#D9964E", "both_directions_inferred_two_sided_rate"),
         ("correct direction inferred, no additional edge", "#A9611F", "strict"))


def main():
    for name, folder in (("synthetic", "synthetic_network"), ("real", "real_network")):
        plot_data = FIGURE / folder / "plot_data"
        counts = pd.read_csv(plot_data / f"{name}_nonedge_correlated_counts_by_replicate.csv")
        counts = counts[counts.cls == "all"]
        spearman_n = counts[counts.group == "SPEARMAN top-k"].set_index("rep").n
        errors = pd.read_csv(plot_data / f"{name}_directed_errors_by_pair_type.csv")
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 2.8), gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.28})
        for i, g in enumerate(ORDER_LEFT):
            # v = 1 - counts[counts.group == g].fraction.to_numpy()                          # [2026-11-12 replaced: excluded = 1 - the fraction of the correlated non-edge pairs the call contains]
            # v = (counts[counts.group == g].set_index("rep").n / spearman_n).to_numpy()       [2026-11-12 replaced: the call / SPEARMAN fraction itself]
            v = 1 - (counts[counts.group == g].set_index("rep").n / spearman_n).to_numpy()   # corrected = 1 - (correlated non-edge pairs in the call / those in the SPEARMAN top-k of the same replicate set)
            a1.bar(i, v.mean(), width=0.7, color=GREY)
            a1.scatter(i + RNG.uniform(-0.15, 0.15, len(v)), v, s=2.5, color="black", linewidths=0, zorder=3)
        a1.set_xticks(range(len(ORDER_LEFT)))
        a1.set_xticklabels([g.replace(" top-k", "").replace("TwINFER regulation", "TwINFER\nregulation") for g in ORDER_LEFT], rotation=0, ha="center", fontsize=5.5)
        bracket(a1, 0.6, len(ORDER_LEFT) - 1 + 0.4)
        # a1.set_ylabel("fraction of SPEARMAN top-k correlated\nnon-edge pairs corrected", fontsize=7, color="black")      [2026-11-25 replaced]
        a1.set_ylabel("fraction of co-expression top-k correlated\nnon-edge pairs corrected", fontsize=7, color="black")
        w = 0.27
        errors["any"] = (errors["correct direction inferred"] + errors["both directions inferred"]) / errors["one-sided"]      # true direction called (the reverse may be called too)
        errors["strict"] = errors["correct direction inferred"] / errors["one-sided"]                                           # true direction called and the reverse not (no additional edge)
        for k, (lab, colour, col) in enumerate(RIGHT):
            for mi, m in enumerate(ORDER_RIGHT):
                v = errors[errors.method == m][col].to_numpy()
                x = mi + (k - 1) * w
                a2.bar(x, v.mean(), width=w, color=colour, label=lab if mi == 0 else None)
                a2.scatter(x + RNG.uniform(-w / 4, w / 4, len(v)), v, s=2.5, color="black", linewidths=0, zorder=3)
        a2.set_xticks(range(len(ORDER_RIGHT)))
        a2.set_xticklabels(ORDER_RIGHT, rotation=0, ha="center", fontsize=6)
        bracket(a2, -0.4, len(ORDER_RIGHT) - 1 + 0.4)
        a2.set_ylabel("fraction of edge pairs of the type", fontsize=7, color="black")
        a2.legend(frameon=False, fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=0.9, handlelength=1.0)
        for a in (a1, a2):
            a.set_ylim(0, 1.05)
            a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            a.tick_params(labelsize=6)
        save(fig, ROOT / "final_plots" / "benchmarks" / folder / "nonedge_correlated", name, "nonedge_and_direction")
        print(name, "ok")


if __name__ == "__main__":
    main()
