"""EMT network with miRNAs for the rule-model simulator: 17 genes (promoter, mRNA, protein) + 9 miRNAs (promoter and RNA, no protein). Model and mean-field analysis only; no cell simulation.

Input   : input_data/real_world_networks/EMT_with_miRNA_edges.tsv (Source, Target, Type: 1 activation, 2 inhibition; the 100-edge, 26-node list of the EMT paper figure).
Edges   : TF -> gene and TF -> miRNA edges act on the target's promoter (rule model: activators OR-ed, repressors AND-NOT, k_on = 0.66 + 6 * f). miRNA -> gene edges act post-transcriptionally:
          the target's mRNA degradation rate is multiplied by (1 + C * mean over its miRNAs of H_miRNA), so with every miRNA at half-max the multiplier is 1 + C / 2.
Hill    : H = (X/K)^n / (1 + (X/K)^n), X = protein of a gene or RNA of a miRNA; n is a parameter (the rule model used 4).
K       : each node's own steady state at half-maximal regulation (package convention): k_on_eff = 3.66 (0.66 if the node has no TF regulator), burst probability k_on_eff / (k_on_eff + k_off),
          gene: protein = k_prod_mRNA * bp / (k_deg_mRNA * (1 + C/2 if it has a miRNA regulator)) * k_prod_protein / k_deg_protein; miRNA: RNA = k_prod * bp / k_deg_miRNA.
Rules   : rescaled so that f = 0.5 when every Hill value is 0.5 (f' = f ** gamma), as in simulate_real_networks_rule_model.py, of which this module reuses the rule loader and k_on.
miRNA   : promoter parameters as every gene (k_on 0.66 + 6 f, k_off 8.6); RNA production 2 per h x prod_mult (1 = like an mRNA; more copies = less noise on the miRNA loops); RNA half-life HALF_LIFE_MIRNA_H (the mean-field fixed points do not depend on it).
"""
import numpy as np
import pandas as pd

from benchmarks.network_benchmarks.simulate import simulate_real_networks_rule_model as base
from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
EDGES = ROOT / "input_data/real_world_networks/EMT_with_miRNA_edges.tsv"
RULES = ROOT / "code/BoolODE/twins/custom_networks/EMT_with_miRNA_rules.txt"
C_MIRNA = 2.0
HALF_LIFE_MIRNA_H = 12.0
GENE_ORDER = ["Cdh1", "Cldn7", "Foxc2", "Grhl2", "Gsc", "Klf8", "Np63a", "Ovol2", "Snai1", "Snai2", "Tcf3", "Tgfbeta", "Twist1", "Twist2", "Vim", "Zeb1", "Zeb2"]
MIRNA_ORDER = ["miR9", "miR30c", "miR34a", "miR101", "miR141", "miR200a", "miR200b", "miR200c", "miR205"]


def load_edges():
    e = pd.read_csv(EDGES, sep="\t")
    e["mirna_source"] = e.Source.str.startswith("miR")
    return e


def write_rules(path=RULES):
    """Rules of all 26 nodes from the TF edges (miRNA-source edges are post-transcriptional and not part of any rule); nodes without TF regulator get the self rule."""
    e = load_edges(); tf = e[~e.mirna_source]
    with open(path, "w") as out:
        out.write("Gene\tRule\n")
        for node in GENE_ORDER + MIRNA_ORDER:
            sub = tf[tf.Target == node]
            act = list(dict.fromkeys(sub[sub.Type == 1].Source)); rep = list(dict.fromkeys(sub[sub.Type == 2].Source))
            a = "(" + " or ".join(act) + ")" if act else ""; r = "not (" + " or ".join(rep) + ")" if rep else ""
            out.write(f"{node}\t{a + ' and ' + r if a and r else a or r or node}\n")


class EMTmiRNA:
    def __init__(self, C=C_MIRNA, half_life=HALF_LIFE_MIRNA_H, hill=4.0, prod_mult=1.0):
        self.prod_mirna = base.PROD_MRNA * prod_mult        # miRNA RNA production while the promoter is on (mRNA: 2 per h); K scales with it, the mean-field states do not change
        write_rules()
        self.names, self.code, self.edges = base.load_rules(RULES)
        assert self.names == GENE_ORDER + MIRNA_ORDER
        self.n_all, self.n_gene = len(self.names), len(GENE_ORDER)
        self.gene_idx, self.mir_idx = np.arange(self.n_gene), np.arange(self.n_gene, self.n_all)
        self.C, self.hill = C, hill
        self.dr = np.log(2) / half_life
        self.L_prot = base.PROD_MRNA / base.DEG_MRNA * base.PROD_PROTEIN / base.DEG_PROTEIN
        self.L_mir = self.prod_mirna / self.dr
        self.gamma = base.rule_exponents(self.code, self.n_all)
        self.unreg = base.unregulated_genes(self.names, self.edges)
        e = load_edges(); m = e[e.mirna_source]
        self.W = np.zeros((len(MIRNA_ORDER), self.n_gene))                      # W[m, j] = 1 / (number of miRNAs of gene j) for each miRNA -> gene edge
        for t in GENE_ORDER:
            srcs = list(dict.fromkeys(m[m.Target == t].Source))
            for s in srcs:
                self.W[MIRNA_ORDER.index(s), GENE_ORDER.index(t)] = 1.0 / len(srcs)
        self.has_mir = self.W.sum(0) > 0
        bp = lambda k: k / (k + base.K_OFF)
        k_half = np.where(self.unreg, base.K_ON_LOW, base.K_HALF_MAX)
        self.K = np.empty(self.n_all)
        self.K[self.gene_idx] = self.L_prot * bp(k_half[self.gene_idx]) / (1 + self.C * 0.5 * self.has_mir)
        self.K[self.mir_idx] = self.L_mir * bp(k_half[self.mir_idx])
        self.X_max = np.r_[np.full(self.n_gene, self.L_prot * bp(base.K_ON_HIGH)), np.full(len(MIRNA_ORDER), self.L_mir * bp(base.K_ON_HIGH))]

    def hill_values(self, X):
        x = (X / self.K) ** self.hill
        return x / (1 + x)

    def k_on(self, X):
        base.HILL = self.hill                                    # the shared k_on reads the module's Hill exponent
        return base.k_on(X, self.code, self.K, self.gamma, self.unreg)

    def degradation_factor(self, X):
        """Multiplier of the mRNA degradation rate of every gene: 1 + C * mean H of its miRNAs."""
        return 1 + self.C * (self.hill_values(X)[:, self.mir_idx] @ self.W)

    def mean_field(self, X):
        """Steady state implied by X: promoter occupancy for the current k_on, degradation factor for the current miRNAs."""
        k = self.k_on(X); bp = k / (k + base.K_OFF)
        out = np.empty_like(X)
        out[:, self.gene_idx] = self.L_prot * bp[:, self.gene_idx] / self.degradation_factor(X)
        out[:, self.mir_idx] = self.L_mir * bp[:, self.mir_idx]
        return out

    def stable_states(self, n_starts=3000, iters=3000, seed=0):
        rng = np.random.default_rng(seed); X = rng.uniform(0, 1, size=(n_starts, self.n_all)) * self.X_max
        for _ in range(iters):
            X = X + 0.2 * (self.mean_field(X) - X)
        resid = np.abs(self.mean_field(X) - X).max(1) / self.X_max.max(); X = X[resid < 1e-3]
        uniq = []
        for p in X:
            if not any(np.abs(p - q).max() / self.X_max.max() < 0.02 for q in uniq):
                uniq.append(p)

        def stable(p):
            J = np.zeros((self.n_all, self.n_all)); e = 1e-3 * self.X_max
            for j in range(self.n_all):
                d = np.zeros(self.n_all); d[j] = e[j]
                J[:, j] = (self.mean_field((p + d)[None])[0] - self.mean_field((p - d)[None])[0]) / (2 * e[j])
            return np.linalg.eigvals(J - np.eye(self.n_all)).real.max() < 0
        return [p for p in uniq if stable(p)], len(X), len(uniq)


    # ---- stochastic simulation (tau-leap, same step as simulate_real_networks_rule_model.py) ----
    def start_state(self, n_cells, rng, start="symmetric"):
        """start 'symmetric': every node at its own K (the all-half-max point); 'zero': everything 0. Promoters start at their half-max occupancy (symmetric) or off (zero)."""
        n_g = self.n_gene
        if start == "zero":
            return np.zeros((n_cells, self.n_all)), np.zeros((n_cells, n_g)), np.zeros((n_cells, self.n_all))
        X = np.tile(np.round(self.K), (n_cells, 1))
        bp = lambda k: k / (k + base.K_OFF)
        k_half = np.where(self.unreg, base.K_ON_LOW, base.K_HALF_MAX)
        A = (rng.random((n_cells, self.n_all)) < bp(k_half)).astype(float)
        M = rng.poisson(X[:, :n_g] * base.DEG_PROTEIN / base.PROD_PROTEIN).astype(float)
        return A, M, X

    def one_hour(self, A, M, X, rng):
        g, m, dt = self.gene_idx, self.mir_idx, base.DT
        for s in range(base.STEPS_PER_HOUR):
            if s % 2 == 0:
                k = self.k_on(X); degf = self.degradation_factor(X)
            total = k + base.K_OFF; decay = np.exp(-total * dt)
            p_on = np.where(A == 1, k / total + base.K_OFF / total * decay, k / total * (1 - decay))
            A_new = (rng.random(A.shape) < p_on).astype(float)
            M_new = M + rng.poisson(base.PROD_MRNA * 0.5 * (A[:, g] + A_new[:, g]) * dt) - rng.binomial(M.astype(np.int64), 1 - np.exp(-base.DEG_MRNA * degf * dt))
            P = X[:, g]; P_new = P + rng.poisson(base.PROD_PROTEIN * 0.5 * (M + M_new) * dt) - rng.binomial(P.astype(np.int64), 1 - np.exp(-base.DEG_PROTEIN * dt))
            R = X[:, m]; R_new = R + rng.poisson(self.prod_mirna * 0.5 * (A[:, m] + A_new[:, m]) * dt) - rng.binomial(R.astype(np.int64), 1 - np.exp(-self.dr * dt))
            X = np.concatenate([P_new, R_new], axis=1); A, M = A_new, M_new
        return A, M, X

    def simulate(self, n_cells, hours, start="symmetric", seed=0, record_every=2):
        """Returns times (T,) and X/K of every node for every cell (T, cells, nodes), float32."""
        rng = np.random.default_rng(seed); A, M, X = self.start_state(n_cells, rng, start)
        times, rec = [0], [(X / self.K).astype(np.float32)]
        for h in range(1, hours + 1):
            A, M, X = self.one_hour(A, M, X, rng)
            if h % record_every == 0:
                times.append(h); rec.append((X / self.K).astype(np.float32))
        return np.array(times), np.stack(rec)


if __name__ == "__main__":
    import sys
    markers_E = ["Cdh1", "Cldn7", "Grhl2", "Ovol2", "Np63a", "miR200a", "miR200b", "miR200c", "miR34a", "miR141"]
    markers_M = ["Zeb1", "Zeb2", "Snai1", "Snai2", "Vim", "Twist1", "Foxc2"]
    for hill in [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["4", "6", "8"])]:
        model = EMTmiRNA(hill=hill)
        states, n_conv, n_fix = model.stable_states()
        print(f"\nHill n = {hill:g}, C = {model.C:g}: {len(states)} stable state(s) (fixed points found {n_fix}, {n_conv} of 3000 starts converged)", flush=True)
        for p in states:
            r = p / model.K
            print("   E: " + " ".join(f"{m} {r[model.names.index(m)]:.2f}" for m in markers_E) + " | M: " + " ".join(f"{m} {r[model.names.index(m)]:.2f}" for m in markers_M))
