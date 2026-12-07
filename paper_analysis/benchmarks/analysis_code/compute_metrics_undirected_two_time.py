"""UNDIRECTED pairs scored on the TWO-TIME-POINT runs (1 h and 20 h; the 12,000-clone split of run_twinfer.py): unsigned and signed AUPRC / AUPRC x base rate and top-k F1, synthetic and real networks.

The other undirected tables (compute_metrics.py scheme t20_all / design same_time) use ONE time point (20 h, TwINFER |z_rho_Delta|); this script gives every method the two-time-point cells instead, so that the
undirected axes of plot_radar_metric_means.py --variant two_time use the same two time points as the directed axes.
  TwINFER  per unordered pair {X, Y} the stronger of the two cross-correlations, |rho_cross| = max(|rho_cross(X -> Y)|, |rho_cross(Y -> X)|)   (no |rho_s| subtraction: that term is a directed correction)
           signed: each direction's |rho_cross| counts at its OWN sign (a pair can be + one way and - the other), the best score per (pair, sign) position
  BEELINE  the runs on the same cells (synthetic <analysis_data>/beeline_output/t1_t20, real .../cross_12000); the two directions of a pair collapse to the stronger one (compute_metrics.strongest_per_pair);
           signed: each ordered row at the sign of its weight, best score per (pair, sign); GENIE3 / GRNBoost2 / PIDC / SCODE take the sign of the Spearman correlation of the pair (signed_scoring.py)
True pairs: the undirected pairs of the ground truth (self-loops ignored); signed: (pair, sign) positions, a pair with opposite signs in its two directions has both positions true, and every method can score both
(per-position scoring: top-k uses k = number of true positions, AUPRC runs over all (pair, sign) positions).
Inputs  : synthetic  <analysis_data>/twinfer_scores/directed/<set>/<network>_rep<k>.csv, <analysis_data>/beeline_output/t1_t20/<set>/<network>/simrep<k>/<METHOD>/rankedEdges.csv, <input_folder>/<set>/<network>.txt
          real       <analysis_data>/twinfer_scores/cross_12000/<net>/*_rep<k>.csv, <analysis_data>/beeline_output/cross_12000/<net>/simrep<k>/<METHOD>/rankedEdges.csv, <simulation_folder>/<net>/{GroundTruthNetwork.csv,gene_order.txt}
Outputs : <plot_data>/replicates_undirected_two_time.csv and replicates_signed_undirected_two_time.csv   (design = undirected_two_time; one row per run and method; columns as replicates.csv)
Usage   : source env.sh; python compute_metrics_undirected_two_time.py [--set synthetic|real|both]
"""
import argparse
import importlib.util
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

# from paper_analysis.benchmarks.signed_scoring import SIGNLESS, beeline_items, score_signed, spearman_signs      [2026-12-06 replaced: moved into analysis_code / plot_code of benchmarks]
from paper_analysis.benchmarks.analysis_code.signed_scoring import SIGNLESS, beeline_items, score_signed, spearman_signs
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
# BENCH = Path(__file__).resolve().parent      [2026-12-06 replaced: moved into analysis_code / plot_code]
BENCH = Path(__file__).resolve().parent.parent
BEELINE = ["GENIE3", "GRNBOOST2", "SPEARMAN", "PIDC", "PPCOR", "SCODE", "SCSGL"]
SYN_SETS = ("six_gene_random_networks", "cycle_chain_autoreg_networks", "cycle_networks")
REAL_NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
DESIGN = "undirected_two_time"

_spec = importlib.util.spec_from_file_location("syn_compute_metrics", BENCH / "synthetic_network" / "analysis_code" / "compute_metrics.py")
_cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cm)                                            # score(ranked, genes, true_pairs): unsigned undirected AUPRC / top-k, collapses the two directions


def twinfer_tables(z):
    """unsigned ranked table and signed items from a directed score file (rho_cross_12 / rho_cross_21)."""
    a, b = z.rho_cross_12.to_numpy(float), z.rho_cross_21.to_numpy(float)
    strong = np.where(np.abs(a) >= np.abs(b), a, b)
    score = np.abs(strong)
    ranked = pd.DataFrame({"Gene1": z.gene_1, "Gene2": z.gene_2, "EdgeWeight": score})
    items = {frozenset((g1, g2)): (abs(s), 1 if s >= 0 else -1) for g1, g2, s in zip(z.gene_1, z.gene_2, strong) if np.isfinite(s)}
    return ranked, items


def positions_twinfer(z):
    """{(pair, sign): score}: every direction's |rho_cross| goes to the position of ITS OWN sign (a pair can be + in one direction and - in the other); the best score per (pair, sign)."""
    out = {}
    for g1, g2, a, b in zip(z.gene_1, z.gene_2, z.rho_cross_12, z.rho_cross_21):
        for r in (a, b):
            if np.isfinite(r):
                key = (frozenset((g1, g2)), 1 if r >= 0 else -1)
                out[key] = max(out.get(key, -np.inf), abs(r))
    return out


def positions_beeline(ranked, signs):
    """{(pair, sign): |weight|} from a rankedEdges table: each ordered row at the sign of its weight (signs: {pair: +-1} of the Spearman baseline for the methods whose weights are all positive)."""
    ranked = ranked[ranked.Gene1 != ranked.Gene2]
    out = {}
    for g1, g2, w in zip(ranked.Gene1, ranked.Gene2, ranked.EdgeWeight.fillna(0.0).to_numpy(float)):
        pair = frozenset((g1, g2))
        key = (pair, signs.get(pair, 1) if signs is not None else (1 if w >= 0 else -1))
        out[key] = max(out.get(key, -np.inf), abs(w))
    return out


def score_positions(scored, genes, true_positions, nonneg):
    """Signed undirected scoring with one score per (pair, sign) POSITION (so a pair that is + one way and - the other can earn both positions): AUPRC over all (pair, sign) positions,
    top-k with k = number of true positions (ties with the k-th score kept; nonneg: zero scores never selected, unscored = 0, as in signed_scoring.score_signed)."""
    positions = [(frozenset(p), s) for p in combinations(genes, 2) for s in (1, -1)]
    values = [v for v in scored.values() if np.isfinite(v)]
    floor = 0.0 if nonneg else (min(values) - 1.0 if values else -1.0)
    labels = np.array([pos in true_positions for pos in positions], int)
    scores = np.array([scored[pos] if (pos in scored and np.isfinite(scored[pos])) else floor for pos in positions], float)
    base = labels.mean()
    precision, recall, _ = precision_recall_curve(labels, scores)
    auprc = float(auc(recall, precision))
    k = len(true_positions)
    ranked = sorted((pos for pos in scored if np.isfinite(scored[pos])), key=lambda q: -scored[q])
    selected = set()
    if ranked:
        kth = scored[ranked[min(k, len(ranked)) - 1]]
        threshold = max(min((scored[q] for q in ranked if scored[q] > 0), default=np.inf), kth) if nonneg else kth
        selected = {q for q in ranked if scored[q] >= threshold}
    tp = len(selected & true_positions)
    p = tp / len(selected) if selected else 0.0
    r = tp / k
    return dict(auprc=auprc, base_rate=base, auprc_x=auprc / base, topk_precision=p, topk_recall=r, topk_f1=(2 * p * r / (p + r) if p + r > 0 else 0.0), k=k, n_selected=len(selected))


def score_run(twinfer_z, beeline_dir, genes, true_pairs, true_positions, meta, rows_u, rows_s):
    ranked, items = twinfer_tables(twinfer_z)
    rows_u.append(dict(meta, method="TwINFER", **_cm.score(ranked, genes, true_pairs)))
    # rows_s.append(dict(meta, method="TwINFER", **score_signed(items, genes, true_positions, False, False)))      [2026-11-12 replaced: one sign per pair (the stronger direction) cannot earn a pair that is + one way and - the other]
    rows_s.append(dict(meta, method="TwINFER", **score_positions(positions_twinfer(twinfer_z), genes, true_positions, False)))
    sp = beeline_dir / "SPEARMAN" / "rankedEdges.csv"
    signs = spearman_signs(pd.read_csv(sp, sep="\t"), False) if sp.exists() else None
    for m in BEELINE:
        g = beeline_dir / m / "rankedEdges.csv"
        if not g.exists():
            continue
        e = pd.read_csv(g, sep="\t")
        rows_u.append(dict(meta, method=m, **_cm.score(e, genes, true_pairs)))
        # rows_s.append(dict(meta, method=m, **score_signed(beeline_items(e, False, signs=(signs if m in SIGNLESS else None)), genes, true_positions, False, True)))      [2026-11-12 replaced, see TwINFER above]
        rows_s.append(dict(meta, method=m, **score_positions(positions_beeline(e, signs if m in SIGNLESS else None), genes, true_positions, True)))


# def synthetic(rows_u, rows_s):      [2026-12-03 replaced: analysis_data / plot_data as arguments (12k-clone set: synthetic_network/analysis_code/run_analysis_12k_clones.py); defaults unchanged]
#     fig = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
def synthetic(rows_u, rows_s, analysis_data=None, plot_data=None):
    fig = ROOT / "final_figure_data" / "benchmarks" / "synthetic_network"
    analysis_data = Path(analysis_data) if analysis_data else fig / "analysis_data"
    for name in SYN_SETS:
        # for f in sorted((fig / "analysis_data" / "twinfer_scores" / "directed" / name).glob("*.csv")):      [2026-12-03 replaced: analysis_data argument]
        for f in sorted((analysis_data / "twinfer_scores" / "directed" / name).glob("*.csv")):
            network, rep = re.match(r"(.+)_rep(\d+)$", f.stem).groups()
            matrix = pd.read_csv(fig / "input_folder" / name / f"{network}.txt", header=None).to_numpy()
            genes = [f"gene_{i + 1}" for i in range(len(matrix))]
            true_pairs = {frozenset((genes[i], genes[j])) for i in range(len(matrix)) for j in range(len(matrix)) if i != j and matrix[i, j] != 0}
            true_positions = {(frozenset((genes[i], genes[j])), 1 if matrix[i, j] > 0 else -1) for i in range(len(matrix)) for j in range(len(matrix)) if i != j and matrix[i, j] != 0}
            meta = dict(design=DESIGN, set=name, network_type=re.sub(r"_rep\d+$", "", network), network=network, sim_rep=int(rep))
            # score_run(pd.read_csv(f), fig / "analysis_data" / "beeline_output" / "t1_t20" / name / network / f"simrep{rep}", genes, true_pairs, true_positions, meta, rows_u, rows_s)      [2026-12-03 replaced: analysis_data argument]
            score_run(pd.read_csv(f), analysis_data / "beeline_output" / "t1_t20" / name / network / f"simrep{rep}", genes, true_pairs, true_positions, meta, rows_u, rows_s)
    # return fig / "plot_data"      [2026-12-03 replaced: plot_data argument]
    return Path(plot_data) if plot_data else fig / "plot_data"


def real(rows_u, rows_s):
    fig = ROOT / "final_figure_data" / "benchmarks" / "real_network"
    # sim = ROOT / "simulation_data" / "real_networks_rule_model_12k"   # [2026-11-17 replaced: final simulation folder, no links]
    sim = ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"
    for net in REAL_NETWORKS:
        n_genes = len(pd.read_csv(sim / net / "gene_order.txt", sep="\t"))
        genes = [f"gene_{i + 1}" for i in range(n_genes)]
        gt = pd.read_csv(sim / net / "GroundTruthNetwork.csv")
        gt = gt[gt.Gene1 != gt.Gene2]
        true_pairs = {frozenset((a, b)) for a, b in zip(gt.Gene1, gt.Gene2)}
        true_positions = {(frozenset((a, b)), 1 if t == "+" else -1) for a, b, t in zip(gt.Gene1, gt.Gene2, gt.Type)}
        for f in sorted((fig / "analysis_data" / "twinfer_scores" / "cross_12000" / net).glob("*.csv")):
            rep = int(re.search(r"_rep(\d+)$", f.stem).group(1))
            meta = dict(design=DESIGN, network=net, rep=rep)
            score_run(pd.read_csv(f), fig / "analysis_data" / "beeline_output" / "cross_12000" / net / f"simrep{rep}", genes, true_pairs, true_positions, meta, rows_u, rows_s)
    return fig / "plot_data"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="both", choices=["synthetic", "real", "both"])
    # [2026-12-03 added] other synthetic folders (12k-clone set); default = the final 6k folders
    parser.add_argument("--synthetic_analysis_data", default=None, help="default <final_figure_data>/benchmarks/synthetic_network/analysis_data")
    parser.add_argument("--synthetic_plot_data", default=None, help="default <final_figure_data>/benchmarks/synthetic_network/plot_data")
    args = parser.parse_args()
    for name, fn in (("synthetic", synthetic), ("real", real)):
        if args.set not in (name, "both"):
            continue
        rows_u, rows_s = [], []
        # out = fn(rows_u, rows_s)      [2026-12-03 replaced: synthetic folders as arguments]
        out = synthetic(rows_u, rows_s, args.synthetic_analysis_data, args.synthetic_plot_data) if name == "synthetic" else real(rows_u, rows_s)
        pd.DataFrame(rows_u).to_csv(out / "replicates_undirected_two_time.csv", index=False)
        pd.DataFrame(rows_s).to_csv(out / "replicates_signed_undirected_two_time.csv", index=False)
        for label, rows in (("unsigned", rows_u), ("signed", rows_s)):
            d = pd.DataFrame(rows)
            print(name, label, len(d), "rows"); print(d.groupby("method")[["auprc", "topk_f1"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
