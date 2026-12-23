"""Exact Gillespie SSA version of the baseline ('or' promoter) real-network simulation, simulate_real_networks_rule_model.py (tau-leap). Same model, same rules, same K, same start states,
same output files; only the time stepping differs: every reaction is simulated one by one and all propensities are recomputed after every event (no dt).

Model    : defined in this file (PromoterModel / rule files / K / start state / rates; copied unchanged on 2026-11-17 from the former tau-leap
           script simulate_real_networks_rule_model.py, now archived). Rule files: <input_folder>/rules/<net>_rules.txt (make_rule_files.py). Per gene the reactions are
           I -> A at k_on_eff(P), A -> I at k_off, mRNA +1 at 2 * A, mRNA -1 at k_deg_mRNA * mRNA, protein +1 at 560 * mRNA, protein -1 at k_deg_protein * protein.
           k_on_eff = (k_on + k_add_max a)(1 - r) + k_floor r with k_on 2.64 (resting rate; an unregulated gene stays at k_on), k_add_max 5.28, k_floor 0.66 (fully repressed)
           (constants RESTING_RATE, ACTIVATION_AMPLITUDE, REPRESSED_RATE); a = the rule with every repressor of the gene at activity 0, r = 1 - the rule with every
           activator at activity 1 (and = product, or = 1 - (1-x)(1-y), not = 1 - x); activity H = (P/K)^4 / (1 + (P/K)^4); K of a gene = its protein when every regulator has activity 0.5.
Design   : n_cells cells (clones) run --burn_hours from the start state (default = the division used for inference: 200 h, EMT 600 h); all cells then divide into identical sisters
           (n_cells twin pairs) and both sisters run --twin_hours (default 48, as the tau-leap twin files) with independent noise. One division only. Saved every hour 0 .. twin_hours (hour 0 = the state at the division).
Networks : all seven. EMT = the 26-node model of the tau-leap script (17 genes + 9 miRNAs; miRNA promoter + RNA, RNA production 10 /h, half-life 12 h; the mRNA degradation of a gene is
           multiplied by 1 + 2 * mean H of its miRNAs); start: every node at its K, promoter on with probability k_half/(k_half + k_off). miRNA columns mirna_<name>_{A,I,RNA} as in the tau-leap files.
Output   : <output_root>/<net>/<net>_rep<k>_div<burn_hours>_twins.csv  (cell_id, time_step, clone_id, replicate, gene_N_{A,I,mRNA,protein}: the columns of the tau-leap twin files),
           <net>_rep<k>_metadata.json (written last), gene_order.txt, GroundTruthNetwork.csv.
Random   : every cell has its own seed (replicate, burn-in / sister, cell), so the result does not depend on the number of threads (NUMBA_NUM_THREADS).
Usage    : source env.sh; NUMBA_NUM_THREADS=16 python simulate_real_networks_rule_model_ssa.py --network mCAD --rep 0 --output_root DIR [--n_cells 12000] [--burn_hours H] [--twin_hours 48]
Requires : numpy, pandas, numba, twinfer (project root only)
"""
# %% Imports
import argparse
import ast
import json
import os
import re
import sys
import time

import numba
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- model (rules, promoter, K, EMT miRNAs, start state, file helpers)
from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
RULES = FIGURE / "input_folder" / "rules"
EDGE_SOURCES = FIGURE / "input_folder" / "edge_sources"
NETWORKS = ["mCAD", "VSC", "HSC", "GSD", "B_cell_activation", "EMT", "Pluripotent"]

HILL = 4.0
K_OFF = 8.6
DEG_MRNA, DEG_PROTEIN, PROD_MRNA, PROD_PROTEIN = np.log(2) / 4, np.log(2) / 45, 2.0, 560.0
RESTING_RATE, REPRESSED_RATE, ACTIVATION_AMPLITUDE = 2.64, 0.66, 5.28          # k_on, k_floor, k_add_max
START_ON_K_ON = 6.66                                                           # promoter rate that defines the protein level of a gene that starts on
P_ON = PROD_MRNA / DEG_MRNA * PROD_PROTEIN / DEG_PROTEIN * START_ON_K_ON / (START_ON_K_ON + K_OFF)
TOKEN = r"[\w\-\.]+"
WORDS = {"and": "&", "or": "|", "not": "~"}

# %% EMT with miRNAs
# EMT with miRNAs
EMT_GENES = ["Cdh1", "Cldn7", "Foxc2", "Grhl2", "Gsc", "Klf8", "Np63a", "Ovol2", "Snai1", "Snai2", "Tcf3", "Tgfbeta", "Twist1", "Twist2", "Vim", "Zeb1", "Zeb2"]
EMT_MIRNAS = ["miR9", "miR30c", "miR34a", "miR101", "miR141", "miR200a", "miR200b", "miR200c", "miR205"]
MIRNA_C, MIRNA_PRODUCTION_FACTOR, MIRNA_HALF_LIFE = 2.0, 5.0, 12.0

# %% Functions
class Fuzzy:
    """Continuous logic: the rules are evaluated on Hill values instead of True / False."""
    __slots__ = ("v",)

    def __init__(self, v):
        """Wrap a fuzzy truth value ``v`` between 0 and 1."""
        self.v = v

    def __and__(self, other):
        """Fuzzy AND: product of the two truth values."""
        return Fuzzy(self.v * other.v)

    def __or__(self, other):
        """Fuzzy OR: 1 - (1 - a)(1 - b)."""
        return Fuzzy(1 - (1 - self.v) * (1 - other.v))

    def __invert__(self):
        """Fuzzy NOT: 1 - v."""
        return Fuzzy(1 - self.v)

def compile_rules(table):
    """Gene names (row order = gene_1, gene_2, ...), one compiled rule per gene, and the signed edges (regulator index, target index, sign) of a table with columns gene, rule."""
    genes = list(table.gene)
    index = {g: i for i, g in enumerate(genes)}
    code, edges = [], []
    for target, rule in enumerate(table.rule.astype(str)):
        code.append(compile(re.sub(TOKEN, lambda m: WORDS[m.group(0)] if m.group(0) in WORDS else f"H[{index[m.group(0)]}]", rule), "rule", "eval"))
        negative = set(re.findall(rf"not\s+({TOKEN})", rule))
        for group in re.findall(r"not\s*\(([^()]*)\)", rule):
            negative |= set(re.findall(TOKEN, group))
        for name in sorted(set(re.findall(TOKEN, rule)) - set(WORDS)):
            edges.append((index[name], target, "-" if name in negative else "+"))
    return genes, code, edges

def load_rules(path):
    """Read a rule table (gene, rule) and compile it; returns gene names, compiled rules and signed edges."""
    table = pd.read_csv(path, sep="\t").iloc[:, :2]
    table.columns = ["gene", "rule"]
    return compile_rules(table)

def emt_rule_table():
    """Rules of the 26 EMT nodes from the transcription-factor edges (activators OR-ed, repressors AND-NOT; a node without a regulator gets its own name as rule), and the miRNA -> gene edges."""
    edges = pd.read_csv(EDGE_SOURCES / "EMT_with_miRNA_edges.tsv", sep="\t")
    from_mirna = edges.Source.str.startswith("miR")
    tf = edges[~from_mirna]
    rows = []
    for node in EMT_GENES + EMT_MIRNAS:
        sub = tf[tf.Target == node]
        activators, repressors = list(dict.fromkeys(sub[sub.Type == 1].Source)), list(dict.fromkeys(sub[sub.Type == 2].Source))
        a = "(" + " or ".join(activators) + ")" if activators else ""
        r = "not (" + " or ".join(repressors) + ")" if repressors else ""
        rows.append((node, f"{a} and {r}" if a and r else a or r or node))
    return pd.DataFrame(rows, columns=["gene", "rule"]), edges[from_mirna]

def unregulated_genes(n_genes, edges):
    """True for a gene without any regulator other than itself (its rule is just itself)."""
    has_regulator = {b for a, b, s in edges if a != b}
    return np.array([j not in has_regulator for j in range(n_genes)])

class PromoterModel:
    """Turns the Hill values of all regulators into the promoter rate k_on of every gene, and gives the K of every gene."""

    def __init__(self, gene_names, code, edges, n_genes=None):
        """Promoter model of the network: compiled rules, signed edges, activators and repressors of every node, and the unregulated genes."""
        self.gene_names, self.compiled_rules, self.signed_edges = gene_names, code, edges
        self.n_nodes = len(gene_names)
        self.n_genes = n_genes if n_genes is not None else self.n_nodes       # EMT: 17 genes + 9 miRNAs
        self.is_unregulated = unregulated_genes(self.n_nodes, edges)
        self.activators_of = [{a for a, b, s in edges if b == j and s == "+"} for j in range(self.n_nodes)]       # a regulator of itself is included
        self.repressors_of = [{a for a, b, s in edges if b == j and s == "-"} for j in range(self.n_nodes)]

    def activation_and_repression(self, hill_values):
        """hill_values: list (one entry per node) of Fuzzy objects holding the Hill value of every cell. Returns the activation a and the repression r of every node (arrays over cells)."""
        activation, repression, zeros = [], [], np.zeros_like(hill_values[0].v)
        for j in range(self.n_nodes):
            repressors_off = [Fuzzy(np.zeros_like(h.v)) if i in self.repressors_of[j] else h for i, h in enumerate(hill_values)]
            activation.append(eval(self.compiled_rules[j], {"H": repressors_off}).v if self.activators_of[j] else zeros)
            activators_on = [Fuzzy(np.ones_like(h.v)) if i in self.activators_of[j] else h for i, h in enumerate(hill_values)]
            repression.append(1 - eval(self.compiled_rules[j], {"H": activators_on}).v if self.repressors_of[j] else zeros)
        return activation, repression

    def promoter_rate(self, hill_matrix):
        """hill_matrix: cells x nodes array of Hill values. Returns k_on of every cell and node."""
        activation, repression = self.activation_and_repression([Fuzzy(hill_matrix[:, j]) for j in range(self.n_nodes)])
        k_on = np.empty_like(hill_matrix, dtype=float)
        for j in range(self.n_nodes):
            if self.is_unregulated[j]:
                k_on[:, j] = RESTING_RATE
            else:
                a, r = activation[j], repression[j]
                k_on[:, j] = (RESTING_RATE + ACTIVATION_AMPLITUDE * a) * (1 - r) + REPRESSED_RATE * r
        return k_on

    def k_on_at_half_max(self):
        """k_on of every node when every Hill value is 0.5."""
        return self.promoter_rate(np.full((1, self.n_nodes), 0.5))[0]

def on_fraction(k_on):
    """Steady-state fraction of time a promoter with switching-on rate k_on is on."""
    return k_on / (k_on + K_OFF)

def protein_at_k_on(k_on):
    """Steady-state protein of a gene whose promoter has the constant rate k_on."""
    return PROD_MRNA * k_on / (k_on + K_OFF) / DEG_MRNA * PROD_PROTEIN / DEG_PROTEIN


def hill_values(P, K):
    """Hill function P^h / (K^h + P^h) with the Hill coefficient HILL."""
    x = (P / K) ** HILL
    return x / (1 + x)

class EMTmiRNA:
    """EMT network with miRNAs: 17 genes (promoter, mRNA, protein) + 9 miRNAs (promoter and RNA)."""

    def __init__(self):
        """EMT model: genes plus miRNAs with their promoter model, sizes and rates."""
        table, mirna_edges = emt_rule_table()
        names, code, edges = compile_rules(table)
        assert names == EMT_GENES + EMT_MIRNAS
        self.promoter = PromoterModel(names, code, edges, n_genes=len(EMT_GENES))
        self.names, self.edges = names, edges
        self.n_all, self.n_gene = len(names), len(EMT_GENES)
        self.gene_idx, self.mir_idx = np.arange(self.n_gene), np.arange(self.n_gene, self.n_all)
        self.prod_mirna = PROD_MRNA * MIRNA_PRODUCTION_FACTOR
        self.dr = np.log(2) / MIRNA_HALF_LIFE
        self.L_prot = PROD_MRNA / DEG_MRNA * PROD_PROTEIN / DEG_PROTEIN
        self.L_mir = self.prod_mirna / self.dr
        self.W = np.zeros((len(EMT_MIRNAS), self.n_gene))                      # W[m, j] = 1 / (number of miRNAs of gene j) for each miRNA -> gene edge
        for target in EMT_GENES:
            sources = list(dict.fromkeys(mirna_edges[mirna_edges.Target == target].Source))
            for s in sources:
                self.W[EMT_MIRNAS.index(s), EMT_GENES.index(target)] = 1.0 / len(sources)
        self.has_mir = self.W.sum(0) > 0
        k_half = self.promoter.k_on_at_half_max()
        self.k_half = k_half
        self.K = np.empty(self.n_all)
        self.K[:self.n_gene] = self.L_prot * on_fraction(k_half[:self.n_gene]) / (1 + MIRNA_C * 0.5 * self.has_mir)
        self.K[self.n_gene:] = self.L_mir * on_fraction(k_half[self.n_gene:])

    def hill(self, X):
        """Hill activation of the amounts ``X`` with the thresholds K."""
        x = (X / self.K) ** HILL
        return x / (1 + x)

    def degradation_factor(self, X):
        """Multiplier of the mRNA degradation rate of every gene: 1 + C * mean H of its miRNAs."""
        return 1 + MIRNA_C * (self.hill(X)[:, self.mir_idx] @ self.W)

def gene_columns(n_genes):
    """Column names of the output table: A, I, mRNA and protein of every gene."""
    return [f"gene_{g + 1}_{species}" for g in range(n_genes) for species in ("A", "I", "mRNA", "protein")]

def emt_columns(n_genes):
    """17 genes in the standard format, then the miRNAs as mirna_<name>_{A,I,RNA}."""
    return gene_columns(n_genes) + [f"mirna_{m}_{s}" for m in EMT_MIRNAS for s in ("A", "I", "RNA")]

def gene_values(A, M, P):
    """Interleave promoter active, inactive, mRNA and protein counts into the column order of ``gene_columns``."""
    out = np.empty((A.shape[0], 4 * A.shape[1]), dtype=np.int64)
    out[:, 0::4], out[:, 1::4], out[:, 2::4], out[:, 3::4] = A, 1 - A, M, P
    return out

def emt_values(model, A, M, X):
    """Output values of the EMT model: genes as in ``gene_values``, miRNAs with active, inactive and miRNA counts."""
    g = model.n_gene
    mir = np.empty((A.shape[0], 3 * len(EMT_MIRNAS)), dtype=np.int64)
    mir[:, 0::3], mir[:, 1::3], mir[:, 2::3] = A[:, g:], 1 - A[:, g:], X[:, g:]
    return np.concatenate([gene_values(A[:, :g], M, X[:, :g]), mir], axis=1)

def write_rows(handle, ids, values):
    """Append rows (cell and time ids followed by the values) to the open output file."""
    np.savetxt(handle, np.column_stack(ids + [values]), fmt="%d", delimiter=",")

def start_state_standard(net, genes, n_cells):
    """Promoter, mRNA and protein at time 0, and the names of the genes that start on."""
    A, M, P = np.zeros((n_cells, len(genes))), np.zeros((n_cells, len(genes))), np.zeros((n_cells, len(genes)))
    on = []
    path = RULES / f"{net}_ics.txt"
    if path.exists():
        on = eval(pd.read_csv(path, sep="\t").iloc[0, 0])
        for name in on:
            P[:, genes.index(name)] = P_ON
            M[:, genes.index(name)] = P_ON * DEG_PROTEIN / PROD_PROTEIN
    return A, M, P, on

def write_network_files(folder, gene_names, edges):
    """Write gene_order.txt and GroundTruthNetwork.csv of a network."""
    pd.DataFrame({"gene": [f"gene_{g + 1}" for g in range(len(gene_names))], "name": gene_names}).to_csv(os.path.join(folder, "gene_order.txt"), sep="\t", index=False)
    pd.DataFrame([(f"gene_{a + 1}", f"gene_{b + 1}", s) for a, b, s in edges], columns=["Gene1", "Gene2", "Type"]).to_csv(os.path.join(folder, "GroundTruthNetwork.csv"), index=False)

def rule_expression(rule, index, constants):
    """Numeric expression of a rule in the Hill values h<i>; regulators listed in `constants` (index -> '0.0' / '1.0') are replaced by that value. and = product, or = 1-(1-x)(1-y), not = 1-x."""
    text = re.sub(TOKEN, lambda m: m.group(0) if m.group(0) in WORDS else f"g{index[m.group(0)]}", rule.strip())

    def walk(node):
        """Translate a node of the rule expression into Python source (``h<i>`` for regulator i, products for AND, complements for OR)."""
        if isinstance(node, ast.Name):
            i = int(node.id[1:])
            return constants.get(i, f"h{i}")
        if isinstance(node, ast.BoolOp):
            parts = [walk(v) for v in node.values]
            return "(" + "*".join(parts) + ")" if isinstance(node.op, ast.And) else "(1.0-" + "*".join(f"(1.0-{p})" for p in parts) + ")"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return f"(1.0-{walk(node.operand)})"
        raise ValueError(f"unsupported element in rule {rule!r}")
    return walk(ast.parse(text, mode="eval").body)

def compile_k_on(genes, rules, promoter):
    """numba function kon(P, K, out): out[j] = k_on of gene j for the protein vector P (K: one value per gene) under the 'or' promoter."""
    index = {g: i for i, g in enumerate(genes)}
    n = len(genes)
    lines = ["def kon(P, K, out):"]
    for j in range(n):
        lines.append(f"    h{j} = (P[{j}] / K[{j}]) ** {HILL}; h{j} = h{j} / (1.0 + h{j})")
    for j in range(n):
        if promoter.is_unregulated[j]:
            lines.append(f"    out[{j}] = {RESTING_RATE}")
            continue
        activators, repressors = promoter.activators_of[j], promoter.repressors_of[j]
        a = rule_expression(rules[j], index, {i: "0.0" for i in repressors}) if activators else "0.0"
        r = f"(1.0-{rule_expression(rules[j], index, {i: '1.0' for i in activators})})" if repressors else "0.0"
        lines.append(f"    out[{j}] = ({RESTING_RATE} + {ACTIVATION_AMPLITUDE} * {a}) * (1.0 - {r}) + {REPRESSED_RATE} * {r}")
    namespace = {}
    exec("import numba\n@numba.njit\n" + "\n".join(lines), {"numba": numba}, namespace)
    return namespace["kon"]

# %% Run
K_OFF, PROD_MRNA, PROD_PROTEIN, DEG_MRNA, DEG_PROTEIN = float(K_OFF), float(PROD_MRNA), float(PROD_PROTEIN), float(DEG_MRNA), float(DEG_PROTEIN)


@numba.njit
def ssa_cell(A, M, P, K, times, kon, seed):
    """Exact Gillespie run of one cell; returns the state (A, M, P of every gene) at each time of `times` (the state just before the first event after that time)."""
    np.random.seed(seed)
    n = A.shape[0]
    out = np.zeros((len(times), 3, n), dtype=np.int32)
    k_on = np.zeros(n)
    rates = np.zeros(6 * n)
    t = 0.0
    it = 0
    while True:
        kon(P, K, k_on)
        total = 0.0
        for j in range(n):
            rates[6 * j] = k_on[j] * (1 - A[j])
            rates[6 * j + 1] = K_OFF * A[j]
            rates[6 * j + 2] = PROD_MRNA * A[j]
            rates[6 * j + 3] = DEG_MRNA * M[j]
            rates[6 * j + 4] = PROD_PROTEIN * M[j]
            rates[6 * j + 5] = DEG_PROTEIN * P[j]
        for r in range(6 * n):
            total += rates[r]
        t += np.random.exponential(1.0 / total)
        while it < len(times) and t >= times[it]:
            for j in range(n):
                out[it, 0, j], out[it, 1, j], out[it, 2, j] = A[j], M[j], P[j]
            it += 1
        if it >= len(times):
            return out
        u = np.random.random() * total
        c = 0.0
        pick = 6 * n - 1
        for r in range(6 * n):
            c += rates[r]
            if u < c:
                pick = r
                break
        j, s = pick // 6, pick % 6
        if s == 0:
            A[j] = 1
        elif s == 1:
            A[j] = 0
        elif s == 2:
            M[j] += 1
        elif s == 3:
            M[j] -= 1
        elif s == 4:
            P[j] += 1
        else:
            P[j] -= 1

@numba.njit(parallel=True)
def ssa_cells(A0, M0, P0, K, times, kon, seeds):
    """A0, M0, P0: cells x genes (int64). Returns cells x times x 3 x genes (A, M, P)."""
    n_cells, n = A0.shape
    out = np.zeros((n_cells, len(times), 3, n), dtype=np.int32)
    for c in numba.prange(n_cells):
        out[c] = ssa_cell(A0[c].copy(), M0[c].copy(), P0[c].copy(), K, times, kon, seeds[c])
    return out

@numba.njit
def ssa_cell_emt(A, M, X, K, W, times, kon, n_gene, prod_mirna, deg_mirna, mirna_c, seed):
    """Exact Gillespie run of one EMT cell. Nodes 0..n_gene-1 are genes (promoter A, mRNA M, protein X), nodes n_gene.. are miRNAs (promoter A, RNA X).
    The mRNA degradation rate of gene j is k_deg_mRNA * (1 + mirna_c * sum_m W[m, j] H(miRNA m)). Returns (A, X) of every node and M of every gene at each time of `times`."""
    np.random.seed(seed)
    n = A.shape[0]
    n_mir = n - n_gene
    outA = np.zeros((len(times), n), dtype=np.int32)
    outX = np.zeros((len(times), n), dtype=np.int32)
    outM = np.zeros((len(times), n_gene), dtype=np.int32)
    k_on = np.zeros(n)
    hm = np.zeros(n_mir)
    n_rates = 6 * n_gene + 4 * n_mir
    rates = np.zeros(n_rates)
    t = 0.0
    it = 0
    while True:
        kon(X, K, k_on)
        for m in range(n_mir):
            x = (X[n_gene + m] / K[n_gene + m]) ** 4.0
            hm[m] = x / (1.0 + x)
        for j in range(n_gene):
            degf = 1.0
            for m in range(n_mir):
                degf += mirna_c * W[m, j] * hm[m]
            rates[6 * j] = k_on[j] * (1 - A[j])
            rates[6 * j + 1] = K_OFF * A[j]
            rates[6 * j + 2] = PROD_MRNA * A[j]
            rates[6 * j + 3] = DEG_MRNA * degf * M[j]
            rates[6 * j + 4] = PROD_PROTEIN * M[j]
            rates[6 * j + 5] = DEG_PROTEIN * X[j]
        for m in range(n_mir):
            i = n_gene + m
            rates[6 * n_gene + 4 * m] = k_on[i] * (1 - A[i])
            rates[6 * n_gene + 4 * m + 1] = K_OFF * A[i]
            rates[6 * n_gene + 4 * m + 2] = prod_mirna * A[i]
            rates[6 * n_gene + 4 * m + 3] = deg_mirna * X[i]
        total = 0.0
        for r in range(n_rates):
            total += rates[r]
        t += np.random.exponential(1.0 / total)
        while it < len(times) and t >= times[it]:
            for i in range(n):
                outA[it, i], outX[it, i] = A[i], X[i]
            for j in range(n_gene):
                outM[it, j] = M[j]
            it += 1
        if it >= len(times):
            return outA, outM, outX
        u = np.random.random() * total
        c = 0.0
        pick = n_rates - 1
        for r in range(n_rates):
            c += rates[r]
            if u < c:
                pick = r
                break
        if pick < 6 * n_gene:
            j, s = pick // 6, pick % 6
            if s == 0:
                A[j] = 1
            elif s == 1:
                A[j] = 0
            elif s == 2:
                M[j] += 1
            elif s == 3:
                M[j] -= 1
            elif s == 4:
                X[j] += 1
            else:
                X[j] -= 1
        else:
            m, s = (pick - 6 * n_gene) // 4, (pick - 6 * n_gene) % 4
            i = n_gene + m
            if s == 0:
                A[i] = 1
            elif s == 1:
                A[i] = 0
            elif s == 2:
                X[i] += 1
            else:
                X[i] -= 1

@numba.njit(parallel=True)
def ssa_cells_emt(A0, M0, X0, K, W, times, kon, n_gene, prod_mirna, deg_mirna, mirna_c, seeds):
    """A0, X0: cells x nodes, M0: cells x genes (int64). Returns A (cells x times x nodes), M (cells x times x genes), X (cells x times x nodes)."""
    n_cells, n = A0.shape
    outA = np.zeros((n_cells, len(times), n), dtype=np.int32)
    outM = np.zeros((n_cells, len(times), n_gene), dtype=np.int32)
    outX = np.zeros((n_cells, len(times), n), dtype=np.int32)
    for c in numba.prange(n_cells):
        a, m, x = ssa_cell_emt(A0[c].copy(), M0[c].copy(), X0[c].copy(), K, W, times, kon, n_gene, prod_mirna, deg_mirna, mirna_c, seeds[c])
        outA[c], outM[c], outX[c] = a, m, x
    return outA, outM, outX

def emt_model():
    """The tau-leap EMT model object and the numba k_on function of its 26 nodes."""
    model = EMTmiRNA()
    table, _ = emt_rule_table()
    kon = compile_k_on(model.names, table.rule.astype(str).tolist(), model.promoter)
    return model, kon

def write_twin_file(path, n_cells, hours, columns, values):
    """values(t) -> cells x columns int array of the twin cells at hour t; rows 2i and 2i+1 are the sisters of clone i."""
    n2 = 2 * n_cells
    clone_id, replicate = np.repeat(np.arange(n_cells), 2), np.tile([1, 2], n_cells)
    with open(path + ".tmp", "w") as handle:
        handle.write(",".join(["cell_id", "time_step", "clone_id", "replicate"] + columns) + "\n")
        for t in range(hours + 1):
            write_rows(handle, [np.arange(n2), np.full(n2, t), clone_id, replicate], values(t))
    os.replace(path + ".tmp", path)

def run_standard(net, rep, n_cells, burn_hours, twin_hours, folder, started):
    """Standard run of one network replicate: burn in for ``burn_hours``, then simulate the twin cells for ``twin_hours`` and write the tables."""
    rules_path = RULES / f"{net}_rules.txt"
    genes, code, edges = load_rules(rules_path)
    n_genes = len(genes)
    write_network_files(folder, genes, edges)
    rules = pd.read_csv(rules_path, sep="\t").iloc[:, 1].astype(str).tolist()
    promoter = PromoterModel(genes, code, edges)
    k_half = promoter.k_on_at_half_max()
    K = np.array([protein_at_k_on(k) for k in k_half])
    kon = compile_k_on(genes, rules, promoter)

    A, M, P, on = start_state_standard(net, genes, n_cells)
    seeds = 1_000_000 * (rep + 1) + np.arange(n_cells)
    chain = ssa_cells(A.astype(np.int64), M.astype(np.int64), P.astype(np.int64), K, np.array([float(burn_hours)]), kon, seeds)[:, 0]        # cells x 3 x genes at the division
    print(f"{net} rep{rep}: {n_cells} cells run {burn_hours} h, {time.time() - started:.0f} s", flush=True)

    state = np.repeat(chain, 2, axis=0).astype(np.int64)                 # rows 2i and 2i+1 are the sisters of clone i, identical at the division
    sister_seeds = 100_000_000 + 10_000_000 * (rep + 1) + np.arange(2 * n_cells)
    twins = ssa_cells(state[:, 0, :].copy(), state[:, 1, :].copy(), state[:, 2, :].copy(), K, np.arange(twin_hours + 1, dtype=float), kon, sister_seeds)   # cells x hours x 3 x genes
    print(f"{net} rep{rep}: sisters run {twin_hours} h, {time.time() - started:.0f} s", flush=True)
    write_twin_file(os.path.join(folder, f"{net}_rep{rep}_div{burn_hours}_twins.csv"), n_cells, twin_hours, gene_columns(n_genes),
                    lambda t: gene_values(twins[:, t, 0, :], twins[:, t, 1, :], twins[:, t, 2, :]))
    return dict(start_on=on, K_per_gene={genes[j]: float(K[j]) for j in range(n_genes)}, k_on_at_half_max={genes[j]: float(k_half[j]) for j in range(n_genes)},
                unregulated_genes=[genes[j] for j in range(n_genes) if promoter.is_unregulated[j]], rules=str(rules_path))

def run_emt(net, rep, n_cells, burn_hours, twin_hours, folder, started):
    """EMT with 9 miRNAs; start state as the tau-leap script (every node at its K, promoter on with probability k_half/(k_half + k_off), mRNA Poisson around the level of K)."""
    model, kon = emt_model()
    g = model.n_gene
    write_network_files(folder, EMT_GENES, [e for e in model.edges if e[0] < g and e[1] < g])
    rng = np.random.default_rng(rep)
    X = np.tile(np.round(model.K), (n_cells, 1))
    A = (rng.random((n_cells, model.n_all)) < on_fraction(model.k_half)).astype(float)
    M = rng.poisson(X[:, :g] * DEG_PROTEIN / PROD_PROTEIN).astype(float)
    args = (model.K.astype(float), model.W.astype(float))
    consts = (g, float(model.prod_mirna), float(model.dr), float(MIRNA_C))
    seeds = 1_000_000 * (rep + 1) + np.arange(n_cells)
    cA, cM, cX = ssa_cells_emt(A.astype(np.int64), M.astype(np.int64), X.astype(np.int64), *args, np.array([float(burn_hours)]), kon, *consts, seeds)
    print(f"{net} rep{rep}: {n_cells} cells run {burn_hours} h, {time.time() - started:.0f} s", flush=True)

    sA, sM, sX = (np.repeat(z[:, 0], 2, axis=0).astype(np.int64) for z in (cA, cM, cX))      # rows 2i and 2i+1 are the sisters of clone i
    sister_seeds = 100_000_000 + 10_000_000 * (rep + 1) + np.arange(2 * n_cells)
    tA, tM, tX = ssa_cells_emt(sA, sM, sX, *args, np.arange(twin_hours + 1, dtype=float), kon, *consts, sister_seeds)
    print(f"{net} rep{rep}: sisters run {twin_hours} h, {time.time() - started:.0f} s", flush=True)
    write_twin_file(os.path.join(folder, f"{net}_rep{rep}_div{burn_hours}_twins.csv"), n_cells, twin_hours, emt_columns(g),
                    lambda t: emt_values(model, tA[:, t], tM[:, t], tX[:, t]))
    return dict(model="26 nodes: 17 genes + 9 miRNAs (miRNAs recorded as mirna_* columns)", C=MIRNA_C, mirna_prod_mult=MIRNA_PRODUCTION_FACTOR,
                mirna_half_life_h=MIRNA_HALF_LIFE, K_per_node={model.names[j]: float(model.K[j]) for j in range(model.n_all)},
                k_on_at_half_max={model.names[j]: float(model.k_half[j]) for j in range(model.n_all)}, start="all nodes at K, promoters ON with probability k_half/(k_half + k_off)",
                rules=str(EDGE_SOURCES / "EMT_with_miRNA_edges.tsv"))

DIVISION = {"EMT": 600}           # division hour used for inference (run_twinfer.py, BEELINE inputs); every other network: 200

def main():
    """Command line entry point of the script: exact Gillespie SSA version of the baseline ('or' promoter) real-network simulation, simulate_real_networks_rule_model.py (tau-leap)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", required=True, choices=NETWORKS)
    parser.add_argument("--rep", type=int, required=True)
    parser.add_argument("--n_cells", type=int, default=12000)
    parser.add_argument("--burn_hours", type=int, default=None, help="default: the division hour used for inference, 200 h (EMT 600 h)")
    parser.add_argument("--twin_hours", type=int, default=48)
    parser.add_argument("--output_root", required=True)
    args = parser.parse_args()

    net, rep = args.network, args.rep
    burn_hours = args.burn_hours if args.burn_hours is not None else DIVISION.get(net, 200)
    folder = os.path.join(args.output_root, net)
    meta_path = os.path.join(folder, f"{net}_rep{rep}_metadata.json")
    if os.path.exists(meta_path):
        print(f"{net} rep{rep}: exists, skipped", flush=True)
        return
    os.makedirs(folder, exist_ok=True)
    started = time.time()
    extra = (run_emt if net == "EMT" else run_standard)(net, rep, args.n_cells, burn_hours, args.twin_hours, folder, started)
    with open(meta_path + ".tmp", "w") as handle:
        json.dump(dict(network=net, replicate=rep, algorithm="exact Gillespie SSA (numba), baseline 'or' promoter", promoter="or: k_on_eff = (k_on + k_add_max a)(1 - r) + k_floor r",
                       basal_k_on=RESTING_RATE, repression_floor=REPRESSED_RATE, activation_amplitude=ACTIVATION_AMPLITUDE, k_off=K_OFF, hill=HILL,
                       K_rule="protein when every regulator has activity 0.5, no calibration", n_cells=args.n_cells, burn_hours=burn_hours, division=burn_hours,
                       twin_hours=args.twin_hours, seconds=time.time() - started, threads=int(numba.get_num_threads()), **extra), handle, indent=1)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"{net} rep{rep}: done, {time.time() - started:.0f} s", flush=True)

# %% Main
if __name__ == "__main__":
    main()
