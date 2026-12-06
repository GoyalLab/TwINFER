"""Simulate the 7 real networks under Boolean-rule regulation, saving every trajectory. Prototype of a rule mode: tau-leap (dt = 0.025 h), not the package's Gillespie code.

Step    : per step of dt the promoter takes the exact two-state transition probability for the current k_on (s = k_on + k_off: OFF -> ON with k_on/s * (1 - exp(-s dt)), ON stays ON with
          k_on/s + k_off/s * exp(-s dt)); mRNA is produced with the mean promoter state of the step, protein with the mean mRNA of the step; degradation is binomial. k_on is refreshed every
          second step (0.05 h). Checked against an exact Gillespie SSA (mCAD, VSC, HSC; 1000-2000 cells; 5 / 20 / 50 h): mean differences below 1%, no gene beyond 3 SE. The earlier
          step (promoter flips with probability 1 - exp(-rate dt), dt 0.05 h) made means 4-14% too high; it is kept commented out below.

Model   : promoter, mRNA and protein with the benchmark's parameter row 0 (k_off 8.6, mRNA half-life 4 h, protein half-life 45 h, k_prod_mRNA 2, k_prod_protein 560).
          k_on = 0.66 + 6 * f_rule(H_1, ..., H_n), H = (P/K)^n / (1 + (P/K)^n), n = 4; in f_rule AND = a*b, OR = 1 - (1-a)(1-b), NOT = 1 - a.
K       : one K per regulator gene, from its own steady state, as in the package (generate_K_from_steady_state_calc): the protein level the gene has when its regulation is half maximal,
          i.e. k_on_eff = 0.66 + 6 * 0.5 = 3.66, burst probability k_on_eff / (k_on_eff + k_off), mRNA = k_prod_mRNA * burst / k_deg_mRNA, protein = mRNA * k_prod_protein / k_deg_protein
          (= 125,265 for every regulated gene under the shared parameter row; 29,907 for an unregulated gene, k_on_eff = 0.66). No pilot run. All outgoing edges of gene i use K_i.
Rescale : every rule is rescaled so that its output is exactly 0.5 when all its Hill values are 0.5 (half-max regulation at steady state whatever the rule form): f' = f ** gamma with
          gamma = ln(0.5) / ln(f at all H = 0.5). AND of two: f = ab, gamma 0.5; OR of two: gamma 2.41; a single regulator or NOT: gamma 1. f' keeps 0 -> 0 and 1 -> 1, so Boolean inputs give the
          same 0 / 1 as before.
Inputs  : a gene whose rule only refers to itself (BoolODE's 'keep your state' rule for genes with no regulator) is simulated as unregulated, k_on = 0.66, as in the package, not as a
          self-activating loop.
Start   : GSD, HSC, mCAD: the genes of code/BoolODE/data/<net>_ics.txt start fully on. VSC, B cell, EMT, Pluripotent: all zero (no initial-condition file exists).
Rules   : GSD, HSC, mCAD, VSC: BEELINE's curated rules (code/BoolODE/data). B cell, EMT, Pluripotent: rules generated from the signed edges (code/BoolODE/twins/custom_networks),
          activators OR-ed, repressors AND-NOT; no curated rules exist for these gene sets (BoolODE's data/EMT.txt is a different, 61-node network).
Division: 12000 cells run to 600 h. A copy of all cells divides at 200 h and at 600 h into identical sisters (12000 twin pairs, the package's default division) and runs 48 h;
          the main chain carries on undisturbed.
Output  : simulation_data/real_networks_rule_model_12k/<net>/ (all columns at 1 h resolution)
          <net>_rep<k>_before_division.csv    cell_id, time_step, gene_N_A, gene_N_I, gene_N_mRNA, gene_N_protein; time_step 0-600
          <net>_rep<k>_div<T>_twins.csv       cell_id, time_step, clone_id, replicate, the same gene columns; time_step 0-48 after the division at T h
          <net>_rep<k>_metadata.json          settings, K, start genes; written last, so it marks a finished run
          gene_order.txt (gene_N, name), GroundTruthNetwork.csv (Gene1, Gene2, Type; gene_N names, signs from the rule)
Resuming: a replicate with a metadata file is skipped; unfinished files have the suffix .tmp.
Usage   : source env.sh; python simulate_real_networks_rule_model.py --config_index 0 [--n_cells 12000] [--burn_hours 600] [--divisions 200,600] [--output_root DIR]
          config_index = 10 * network + replicate, 70 simulations (network order mCAD, VSC, HSC, GSD, B_cell_activation, EMT, Pluripotent: indices 0-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69).
          Launcher: run_simulate_real_networks_rule_model_12k.sh
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

from twinfer.utils.paths import get_data_root

ROOT = get_data_root().parent
CURATED = ROOT / "code/BoolODE/data"
CUSTOM = ROOT / "code/BoolODE/twins/custom_networks"
# [2026-11-08 EMT rules file replaced: EMT_real_rules.txt has another gene order than the EMT miRNA simulation; EMT_sim_order_rules.txt = the 17 gene rows of EMT_with_miRNA_rules.txt in the simulation order]
NETWORKS = {"mCAD": CURATED / "mCAD.txt", "VSC": CURATED / "VSC.txt", "HSC": CURATED / "HSC.txt", "GSD": CURATED / "GSD.txt",
            "B_cell_activation": CUSTOM / "B_cell_activation_rules.txt", "EMT": CUSTOM / "EMT_sim_order_rules.txt", "Pluripotent": CUSTOM / "Pluripotent_real_rules.txt"}
# N_REPLICATES = 3      # [2026-11-07 replaced: 10 replicates per network]
N_REPLICATES = 10
# HILL, DT = 4.0, 0.05      # [2026-11-07 replaced: dt 0.05 with the plain flip probability overestimated the promoter ON fraction]
HILL, DT = 4.0, 0.025
K_OFF, K_ON_LOW, K_ON_HIGH = 8.6, 0.66, 6.66
DEG_MRNA, DEG_PROTEIN, PROD_MRNA, PROD_PROTEIN = np.log(2) / 4, np.log(2) / 45, 2.0, 560.0
P_ON = PROD_MRNA / DEG_MRNA * PROD_PROTEIN / DEG_PROTEIN * K_ON_HIGH / (K_ON_HIGH + K_OFF)     # protein level of a fully on gene
TOKEN = r"[\w\-\.]+"
WORDS = {"and": "&", "or": "|", "not": "~"}
TWIN_HOURS = 48
STEPS_PER_HOUR = int(round(1 / DT))


class Fuzzy:
    """Continuous logic: the rules are evaluated on Hill values instead of True / False."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __and__(self, other):
        return Fuzzy(self.v * other.v)

    def __or__(self, other):
        return Fuzzy(1 - (1 - self.v) * (1 - other.v))

    def __invert__(self):
        return Fuzzy(1 - self.v)


def load_rules(path):
    """Gene names (file order = gene_1, gene_2, ...), one compiled rule per gene, and the signed edges (regulator index, target index, sign)."""
    table = pd.read_csv(path, sep="\t").iloc[:, :2]
    table.columns = ["gene", "rule"]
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


def start_state(net, genes, n_cells):
    """Promoter, mRNA and protein at time 0, and the names of the genes that start on."""
    A, M, P = np.zeros((n_cells, len(genes))), np.zeros((n_cells, len(genes))), np.zeros((n_cells, len(genes)))
    on = []
    path = CURATED / f"{net}_ics.txt"
    if path.exists():
        on = eval(pd.read_csv(path, sep="\t").iloc[0, 0])
        for name in on:
            P[:, genes.index(name)] = P_ON
            M[:, genes.index(name)] = P_ON * DEG_PROTEIN / PROD_PROTEIN
    return A, M, P, on


def protein_at_half_max(k_on_eff):
    """Steady-state protein of a gene whose promoter has k_on_eff: the same chain as generate_K_from_steady_state_calc (burst probability, mRNA, protein)."""
    return PROD_MRNA * k_on_eff / (k_on_eff + K_OFF) / DEG_MRNA * PROD_PROTEIN / DEG_PROTEIN


K_HALF_MAX = K_ON_LOW + 0.5 * (K_ON_HIGH - K_ON_LOW)        # k_on_eff at half-maximal regulation


def rule_exponents(code, n_genes):
    """gamma per gene so that f ** gamma = 0.5 when every Hill value is 0.5 (the rule form then does not change the half-max point)."""
    H = [Fuzzy(np.array([0.5])) for _ in range(n_genes)]
    f0 = np.array([float(eval(c, {"H": H}).v[0]) for c in code])
    return np.where((f0 > 0) & (f0 < 1), np.log(0.5) / np.log(np.clip(f0, 1e-12, 1 - 1e-12)), 1.0)


def unregulated_genes(genes, edges):
    """True for a gene without any regulator other than itself (its generated rule is just itself)."""
    has_regulator = {b for a, b, s in edges if a != b}
    return np.array([j not in has_regulator for j in range(len(genes))])


def gene_K(unregulated):
    """K of every gene as a regulator: protein at half-maximal regulation (unregulated gene: protein at the basal k_on)."""
    return np.array([protein_at_half_max(K_ON_LOW if u else K_HALF_MAX) for u in unregulated])


# [2026-11-07 replaced: scalar K, no rescaling, self-rule genes simulated as self-activating loops]
# def k_on(P, code, K):
#     x = (P / K) ** HILL
#     h = x / (1 + x)
#     H = [Fuzzy(h[:, j]) for j in range(P.shape[1])]
#     k = np.empty_like(P, dtype=float)
#     for j in range(P.shape[1]):
#         k[:, j] = K_ON_LOW + (K_ON_HIGH - K_ON_LOW) * eval(code[j], {"H": H}).v
#     return k
def k_on(P, code, K, gamma=None, unregulated=None):
    """K: scalar or one value per gene (the regulator's own K). gamma: rule rescaling exponents. unregulated: genes held at the basal k_on."""
    x = (P / K) ** HILL
    h = x / (1 + x)
    H = [Fuzzy(h[:, j]) for j in range(P.shape[1])]
    k = np.empty_like(P, dtype=float)
    for j in range(P.shape[1]):
        if unregulated is not None and unregulated[j]:
            k[:, j] = K_ON_LOW
            continue
        f = eval(code[j], {"H": H}).v
        if gamma is not None:
            f = f ** gamma[j]
        k[:, j] = K_ON_LOW + (K_ON_HIGH - K_ON_LOW) * f
    return k


# [2026-11-07 replaced: the promoter flipped with probability 1 - exp(-rate dt) (one flip per step at most), which overestimated the ON fraction (0.085 vs 0.071 at k_on 0.66)]
# def one_hour(A, M, P, code, K, rng):
#     for s in range(STEPS_PER_HOUR):
#         if s % 2 == 0:
#             k = k_on(P, code, K)
#         u = rng.random(A.shape)
#         A = np.where(A == 1, u >= 1 - np.exp(-K_OFF * DT), u < 1 - np.exp(-k * DT)).astype(float)
#         M = M + rng.poisson(PROD_MRNA * A * DT) - rng.binomial(M.astype(np.int64), 1 - np.exp(-DEG_MRNA * DT))
#         P = P + rng.poisson(PROD_PROTEIN * M * DT) - rng.binomial(P.astype(np.int64), 1 - np.exp(-DEG_PROTEIN * DT))
#     return A, M, P
def one_hour(A, M, P, code, K, rng, reg=None):
    """reg = (gamma, unregulated) of the network, or None (scalar K, raw rules)."""
    for s in range(STEPS_PER_HOUR):
        if s % 2 == 0:
            k = k_on(P, code, K, *reg) if reg is not None else k_on(P, code, K)
        total = k + K_OFF
        decay = np.exp(-total * DT)
        p_on = np.where(A == 1, k / total + K_OFF / total * decay, k / total * (1 - decay))      # exact two-state promoter over dt
        A_new = (rng.random(A.shape) < p_on).astype(float)
        M_new = M + rng.poisson(PROD_MRNA * 0.5 * (A + A_new) * DT) - rng.binomial(M.astype(np.int64), 1 - np.exp(-DEG_MRNA * DT))
        P = P + rng.poisson(PROD_PROTEIN * 0.5 * (M + M_new) * DT) - rng.binomial(P.astype(np.int64), 1 - np.exp(-DEG_PROTEIN * DT))
        A, M = A_new, M_new
    return A, M, P


def gene_columns(n_genes):
    return [f"gene_{g + 1}_{species}" for g in range(n_genes) for species in ("A", "I", "mRNA", "protein")]


def gene_values(A, M, P):
    out = np.empty((A.shape[0], 4 * A.shape[1]), dtype=np.int64)
    out[:, 0::4], out[:, 1::4], out[:, 2::4], out[:, 3::4] = A, 1 - A, M, P
    return out


def write_rows(handle, ids, values):
    np.savetxt(handle, np.column_stack(ids + [values]), fmt="%d", delimiter=",")


def simulate_twins(A, M, P, code, K, rng, path, reg=None):
    n = A.shape[0]
    A, M, P = np.repeat(A, 2, 0), np.repeat(M, 2, 0), np.repeat(P, 2, 0)      # rows 2i and 2i+1 are the sisters of clone i, identical at division
    cell_id, clone_id, replicate = np.arange(2 * n), np.repeat(np.arange(n), 2), np.tile([1, 2], n)
    with open(path + ".tmp", "w") as handle:
        handle.write(",".join(["cell_id", "time_step", "clone_id", "replicate"] + gene_columns(A.shape[1])) + "\n")
        for t in range(TWIN_HOURS + 1):
            if t:
                A, M, P = one_hour(A, M, P, code, K, rng, reg)
            write_rows(handle, [cell_id, np.full(2 * n, t), clone_id, replicate], gene_values(A, M, P))
    os.replace(path + ".tmp", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config_index", type=int, required=True)
    # parser.add_argument("--n_cells", type=int, default=6000, help="test only")      # [2026-11-07 replaced: the twin-count test uses 12000 cells]
    parser.add_argument("--n_cells", type=int, default=12000, help="test only")
    parser.add_argument("--burn_hours", type=int, default=600, help="test only")
    parser.add_argument("--pilot_hours", type=int, default=600, help="unused: the pilot run was removed (K comes from the half-max steady state)")
    parser.add_argument("--divisions", default="200,600", help="test only")
    # parser.add_argument("--output_root", default=str(ROOT / "simulation_data/real_networks_rule_model"))      # [2026-11-07 replaced: 6000-cell, biased-step output folder]
    parser.add_argument("--output_root", default=str(ROOT / "simulation_data/real_networks_rule_model_12k"))
    args = parser.parse_args()

    names = list(NETWORKS)
    net, rep = names[args.config_index // N_REPLICATES], args.config_index % N_REPLICATES
    folder = os.path.join(args.output_root, net)
    meta_path = os.path.join(folder, f"{net}_rep{rep}_metadata.json")
    if os.path.exists(meta_path):
        print(f"{net} rep{rep}: exists, skipped", flush=True)
        return
    os.makedirs(folder, exist_ok=True)
    genes, code, edges = load_rules(NETWORKS[net])
    n_genes = len(genes)
    pd.DataFrame({"gene": [f"gene_{g + 1}" for g in range(n_genes)], "name": genes}).to_csv(os.path.join(folder, "gene_order.txt"), sep="\t", index=False)
    pd.DataFrame([(f"gene_{a + 1}", f"gene_{b + 1}", s) for a, b, s in edges], columns=["Gene1", "Gene2", "Type"]).to_csv(os.path.join(folder, "GroundTruthNetwork.csv"), index=False)

    # [2026-11-07 replaced: one K per network from a pilot run (half the mean protein over all genes and cells)]
    # pilot_rng = np.random.default_rng(1000 + names.index(net))
    # A, M, P, _ = start_state(net, genes, min(300, args.n_cells))
    # for _ in range(args.pilot_hours):
    #     A, M, P = one_hour(A, M, P, code, P_ON / 2, pilot_rng)
    # K = 0.5 * P.mean()
    gamma, unregulated = rule_exponents(code, n_genes), unregulated_genes(genes, edges)
    K, reg = gene_K(unregulated), (gamma, unregulated)
    print(f"{net} rep{rep}: K per gene = {sorted(set(K.round()))} ({', '.join(genes[j] for j in range(n_genes) if unregulated[j]) or 'none'} unregulated); rule exponents {sorted(set(gamma.round(2)))}", flush=True)

    divisions = [int(d) for d in args.divisions.split(",")]
    rng = np.random.default_rng(rep)
    A, M, P, on = start_state(net, genes, args.n_cells)
    cell_id = np.arange(args.n_cells)
    before = os.path.join(folder, f"{net}_rep{rep}_before_division.csv")
    with open(before + ".tmp", "w") as handle:
        handle.write(",".join(["cell_id", "time_step"] + gene_columns(n_genes)) + "\n")
        write_rows(handle, [cell_id, np.zeros(args.n_cells)], gene_values(A, M, P))
        for t in range(1, args.burn_hours + 1):
            A, M, P = one_hour(A, M, P, code, K, rng, reg)
            write_rows(handle, [cell_id, np.full(args.n_cells, t)], gene_values(A, M, P))
            if t in divisions:
                simulate_twins(A, M, P, code, K, np.random.default_rng(1000 * (rep + 1) + t), os.path.join(folder, f"{net}_rep{rep}_div{t}_twins.csv"), reg)
                print(f"{net} rep{rep}: twins of the {t} h division saved", flush=True)
    os.replace(before + ".tmp", before)
    with open(meta_path + ".tmp", "w") as handle:
        json.dump(dict(network=net, replicate=rep, seed=rep, rules=str(NETWORKS[net]), start_on=on, hill=HILL, K_per_gene={genes[j]: float(K[j]) for j in range(n_genes)},
                       K_rule="protein at half-maximal regulation of the gene itself (package convention), no pilot", rule_exponents={genes[j]: float(gamma[j]) for j in range(n_genes)},
                       unregulated_genes=[genes[j] for j in range(n_genes) if unregulated[j]], P_on=float(P_ON), dt=DT,
                       k_on_low=K_ON_LOW, k_on_high=K_ON_HIGH, k_off=K_OFF, n_cells=args.n_cells, burn_hours=args.burn_hours, divisions=divisions, twin_hours=TWIN_HOURS), handle, indent=1)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"{net} rep{rep}: done", flush=True)


if __name__ == "__main__":
    main()
