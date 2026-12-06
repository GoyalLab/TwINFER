"""Does a real-network population occupy more than one state, which genes and pairs does the state axis carry, and is it inherited and persistent?

Cells    : the protein of all genes at 20 h after the 200 h division (EMT 600 h) in both sisters of all 12,000 clones, log10(1 + protein). One value per clone = the mean of its two sisters (this removes the
           noise within a clone); genes without variance are dropped; every gene is standardised.
State test (per network and replicate)
           A two-component Gaussian mixture is fitted to the clone means; D = Mahalanobis distance between the two components (pooled covariance), w_min = weight of the smaller component.
           Null: draws with the same marginals and the same rank correlation as the data but no joint clusters (Gaussian copula: normal scores -> correlated normal draws -> the data's own quantiles); the same mixture is fitted to
           --null_draws draws of every --null_reps replicate of the network, and the p-value of a replicate is the share of null D at least as large as its D (with +1 in numerator and denominator).
           The network "has states" when p <= --alpha.
Inheritance and persistence (the fitted mixture is applied to cells)
           sister agreement : share of clones whose two sisters fall in the same component (chance = sum_k p_k^2 for the component shares p_k)
           time agreement   : share of clones in the same component at 20 h and at --later_time h (chance from the two sets of shares)
Pairs (per gene pair, with the clone's component as the state)
           eta2_1, eta2_2 : share of the variance of each gene (clone means) that lies between the two components
           rho_all        : Spearman correlation of the pair over all cells; rho_within : mean of the Spearman correlations inside the two components, weighted by their sizes
           state_carried  : 1 - rho_within / rho_all (only for |rho_all| >= 0.05, else NaN); the part of the correlation that disappears within a state
           state_driven   : the network has states (p <= alpha), both eta2 >= --eta2_min and state_carried >= --carried_min

Inputs  : <simulation_folder>/<network>/<network>_rep<k>_div<T>_twins.csv
Outputs : <plot_data>/real_network_states_<label>.csv (one row per network and replicate), <plot_data>/real_pair_state_involvement_<label>.csv (one row per network, replicate and gene pair)
Usage   : source env.sh; python classify_network_states.py --label n12000 [--networks ...] [--reps 0 ... 9] [--null_reps 0 1 2] [--null_draws 10]
Requires: numpy, pandas, scipy, scikit-learn
"""
import argparse
import itertools
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.mixture import GaussianMixture

from states_common import read_protein
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
BENCH = ROOT / "final_figure_data" / "benchmarks"
NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]
DIVISION = {"EMT": 600}


def cells_and_clones(path, n_genes, time, n_clones):
    """log10(1 + protein) of the cells (2N x genes, rows 2i and 2i+1 = sisters of clone i) and of the clone means (N x genes)."""
    d = read_protein(path, n_genes, t=time, n_clones=n_clones).sort_values(["clone_id", "replicate"])
    X = np.log10(1 + d[[f"gene_{g + 1}_protein" for g in range(n_genes)]].to_numpy(float))
    return X, X.reshape(-1, 2, n_genes).mean(1)


def separation(Z, seed=0):
    """(fitted two-component mixture, D, smaller weight)."""
    m = GaussianMixture(2, n_init=3, random_state=seed).fit(Z)
    diff = m.means_[0] - m.means_[1]
    pooled = m.weights_[0] * m.covariances_[0] + m.weights_[1] * m.covariances_[1]
    return m, float(np.sqrt(diff @ np.linalg.solve(pooled, diff))), float(m.weights_.min())


def copula_draw(Zc, rng):
    """Same marginals and rank correlation as Zc (N x genes), no joint clusters."""
    n = len(Zc)
    scores = norm.ppf((np.apply_along_axis(rankdata, 0, Zc)) / (n + 1))
    draw = rng.multivariate_normal(np.zeros(Zc.shape[1]), np.corrcoef(scores.T), size=n)
    ranks = np.apply_along_axis(rankdata, 0, draw).astype(int) - 1
    return np.column_stack([np.sort(Zc[:, j])[ranks[:, j]] for j in range(Zc.shape[1])])


def prepare(path, n_genes, n_clones, time=20):
    X, Xc = cells_and_clones(path, n_genes, time, n_clones)
    keep = Xc.std(0) > 0
    mean, sd = Xc[:, keep].mean(0), Xc[:, keep].std(0)
    return X[:, keep], Xc[:, keep], keep, mean, sd


def spearman_matrix(X):
    R = np.apply_along_axis(rankdata, 0, X)
    return np.corrcoef(R.T)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="n12000")
    parser.add_argument("--networks", nargs="+", default=NETWORKS)
    parser.add_argument("--reps", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--null_reps", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--null_draws", type=int, default=10)
    parser.add_argument("--n_clones", type=int, default=12000)
    parser.add_argument("--later_time", type=int, default=48)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--eta2_min", type=float, default=0.10)
    parser.add_argument("--carried_min", type=float, default=0.30)
    # parser.add_argument("--simulation_folder", default=str(ROOT / "simulation_data" / "real_networks_rule_model_12k"))   # [2026-11-17 replaced: final simulation folder, no links]
    parser.add_argument("--simulation_folder", default=str(ROOT / "final_figure_data" / "benchmarks" / "real_network" / "simulation_data" / "real_networks_rule_model_ssa_or_12k"))
    args = parser.parse_args()
    plot_data = BENCH / "real_network" / "plot_data"
    rng = np.random.default_rng(101010)
    network_rows, pair_rows = [], []
    for net in args.networks:
        folder = Path(args.simulation_folder) / net
        names = pd.read_csv(folder / "gene_order.txt", sep="\t").gene.tolist()
        n_genes = len(names)
        path = lambda rep: folder / f"{net}_rep{rep}_div{DIVISION.get(net, 200)}_twins.csv"
        null = []
        for rep in [r for r in args.null_reps if r in args.reps]:
            _, Xc, _, mean, sd = prepare(path(rep), n_genes, args.n_clones)
            Zc = (Xc - mean) / sd
            null += [separation(copula_draw(Zc, rng))[1] for _ in range(args.null_draws)]
            print(net, "null replicate", rep, "done", flush=True)
        null = np.array(null)
        for rep in args.reps:
            X, Xc, keep, mean, sd = prepare(path(rep), n_genes, args.n_clones)
            Zc, Zcell = (Xc - mean) / sd, (X - mean) / sd
            model, D, w = separation(Zc)
            order = np.argsort(model.weights_)[::-1]                              # component 0 = the larger one
            labels_clone = (model.predict(Zc) == order[1]).astype(int)
            labels_cell = (model.predict(Zcell) == order[1]).astype(int).reshape(-1, 2)
            share = np.array([1 - labels_clone.mean(), labels_clone.mean()])
            p_value = (1 + int((null >= D).sum())) / (1 + len(null))
            sister_agree = float((labels_cell[:, 0] == labels_cell[:, 1]).mean())
            _, Xc_later = cells_and_clones(path(rep), n_genes, args.later_time, args.n_clones)
            later = (model.predict((Xc_later[:, keep] - mean) / sd) == order[1]).astype(int)
            later_share = np.array([1 - later.mean(), later.mean()])
            has_states = p_value <= args.alpha
            network_rows.append(dict(network=net, rep=rep, genes_used=int(keep.sum()), D=D, smaller_component=w, null_D_median=float(np.median(null)), null_D_95th=float(np.percentile(null, 95)), null_draws=len(null),
                                     p_value=p_value, has_states=has_states, sister_agreement=sister_agree, sister_chance=float((share ** 2).sum()),
                                     time_agreement=float((labels_clone == later).mean()), time_chance=float((share * later_share).sum())))
            # pairs
            gi = np.where(keep)[0]
            total = ((Xc - Xc.mean(0)) ** 2).sum(0)
            between = np.array([sum((labels_clone == c).sum() * (Xc[labels_clone == c, j].mean() - Xc[:, j].mean()) ** 2 for c in (0, 1)) for j in range(Xc.shape[1])])
            eta2 = between / total
            cell_label = np.repeat(labels_clone, 2)
            R_all = spearman_matrix(X)
            R_within = [spearman_matrix(X[cell_label == c]) for c in (0, 1)]
            sizes = np.array([(cell_label == c).sum() for c in (0, 1)])
            for a, b in itertools.combinations(range(Xc.shape[1]), 2):
                rho_all = R_all[a, b]
                rho_within = float((sizes[0] * R_within[0][a, b] + sizes[1] * R_within[1][a, b]) / sizes.sum())
                carried = 1 - rho_within / rho_all if abs(rho_all) >= 0.05 else np.nan
                pair_rows.append(dict(network=net, rep=rep, gene_1=names[gi[a]], gene_2=names[gi[b]], eta2_1=eta2[a], eta2_2=eta2[b], rho_all=rho_all, rho_within=rho_within, state_carried=carried,
                                      state_driven=bool(has_states and eta2[a] >= args.eta2_min and eta2[b] >= args.eta2_min and carried >= args.carried_min)))
            print(net, "replicate", rep, "D %.2f p %.3f" % (D, p_value), "sister agreement %.2f (chance %.2f)" % (sister_agree, (share ** 2).sum()), "| 20 h -> %d h agreement %.2f" % (args.later_time, (labels_clone == later).mean()), flush=True)
    pd.DataFrame(network_rows).to_csv(plot_data / f"real_network_states_{args.label}.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(plot_data / f"real_pair_state_involvement_{args.label}.csv", index=False)


if __name__ == "__main__":
    main()
