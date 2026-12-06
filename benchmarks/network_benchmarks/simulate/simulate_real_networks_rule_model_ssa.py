"""Simulate the 7 real networks under Boolean-rule regulation with the EXACT Gillespie algorithm (numba), saving the trajectories and the twin pairs.
Same model, networks, parameters, K rule, start states and division design as simulate_real_networks_rule_model.py (which uses tau-leaping, dt = 0.05 h, and overestimates the
promoter ON fraction by 3-19%); only the time stepping differs: every reaction is simulated one by one and the propensities are recomputed after every event.

Model   : promoter (A / I), mRNA and protein with the benchmark's parameter row 0 (k_off 8.6, mRNA half-life 4 h, protein half-life 45 h, k_prod_mRNA 2, k_prod_protein 560).
          k_on = 0.66 + 6 * f_rule(H_1, ..., H_n), H = (P/K)^n / (1 + (P/K)^n), n = 4; in f_rule AND = a*b, OR = 1 - (1-a)(1-b), NOT = 1 - a.
          Reactions per gene: I -> A at k_on (current proteins), A -> I at k_off, mRNA +1 at k_prod_mRNA * A, mRNA -1 at k_deg * mRNA, protein +1 at k_prod_protein * mRNA, protein -1.
K       : half the mean protein over genes and cells of a pilot (300 cells, 600 h, K = half the fully-on protein level), run with the same exact SSA. One K per network, same for every replicate.
Start   : as in simulate_real_networks_rule_model.py (GSD, HSC, mCAD: genes of code/BoolODE/data/<net>_ics.txt on; the others all zero).
Division: --n_cells cells run to --burn_hours. A copy of all cells divides at each hour in --divisions into identical sisters (n_cells twin pairs) and runs 48 h; the main chain carries on.
Output  : <output_root>/<net>/ with the file names and columns of simulate_real_networks_rule_model.py, except that <net>_rep<k>_before_division.csv has the time steps
          0, 10, 20, ... (and every division hour) only, to keep the files small; twin files have every hour 0-48. Metadata file written last (marks a finished run).
Random  : every cell has its own numba seed (replicate, division, cell, sister), so results do not depend on the number of threads.
Usage   : source env.sh; python simulate_real_networks_rule_model_ssa.py --config_index 0 [--n_cells 12000] [--burn_hours 600] [--divisions 200,600] [--output_root DIR]
          config_index = 3 * network + replicate, 21 simulations. Threads = NUMBA_NUM_THREADS. Launcher: run_simulate_real_networks_rule_model_ssa.sh
"""
import argparse
import ast
import json
import os
import re
import time

import numba
import numpy as np
import pandas as pd

from benchmarks.network_benchmarks.simulate.simulate_real_networks_rule_model import (DEG_MRNA, DEG_PROTEIN, HILL, K_OFF, K_ON_HIGH, K_ON_LOW, N_REPLICATES, NETWORKS, PROD_MRNA,
                                                                                      PROD_PROTEIN, P_ON, ROOT, TOKEN, TWIN_HOURS, WORDS, gene_columns, gene_values, load_rules,
                                                                                      start_state, write_rows)

SAVE_EVERY = 10


def rule_to_expression(rule, index):
    """Numeric expression of one rule in the Hill values h0, h1, ...: and = product, or = 1 - product of (1 - x), not = 1 - x."""
    text = re.sub(TOKEN, lambda m: m.group(0) if m.group(0) in WORDS else f"g{index[m.group(0)]}", rule.strip())

    def walk(node):
        if isinstance(node, ast.Name):
            return f"h{node.id[1:]}"
        if isinstance(node, ast.BoolOp):
            parts = [walk(v) for v in node.values]
            return "(" + "*".join(parts) + ")" if isinstance(node.op, ast.And) else "(1.0-" + "*".join(f"(1.0-{p})" for p in parts) + ")"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return f"(1.0-{walk(node.operand)})"
        raise ValueError(f"unsupported rule element in {rule!r}")
    return walk(ast.parse(text, mode="eval").body)


def compile_k_on(net):
    """numba function kon(P, K, out): out[j] = k_on of gene j for the protein vector P."""
    table = pd.read_csv(NETWORKS[net], sep="\t").iloc[:, :2]
    table.columns = ["gene", "rule"]
    index = {g: i for i, g in enumerate(table.gene)}
    lines = ["def kon(P, K, out):"]
    for j in range(len(table)):
        lines.append(f"    h{j} = (P[{j}] / K) ** {HILL}; h{j} = h{j} / (1.0 + h{j})")
    for j, rule in enumerate(table.rule.astype(str)):
        lines.append(f"    out[{j}] = {K_ON_LOW} + {K_ON_HIGH - K_ON_LOW} * {rule_to_expression(rule, index)}")
    namespace = {}
    exec("import numba\n@numba.njit\n" + "\n".join(lines), {"numba": numba}, namespace)
    return namespace["kon"]


@numba.njit
def ssa_cell(A, M, P, K, times, kon, seed):
    """Exact Gillespie run of one cell; returns the state (A, M, P of every gene) at each time of `times` (state just before the first event after that time)."""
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
    """A0, M0, P0: cells x genes (int64). Returns cells x times x 3 x genes."""
    n_cells, n = A0.shape
    out = np.zeros((n_cells, len(times), 3, n), dtype=np.int32)
    for c in numba.prange(n_cells):
        out[c] = ssa_cell(A0[c].copy(), M0[c].copy(), P0[c].copy(), K, times, kon, seeds[c])
    return out


def values_of(state):
    """cells x (3, genes) int array -> columns A, I, mRNA, protein per gene (as gene_values)."""
    return gene_values(state[:, 0, :], state[:, 1, :], state[:, 2, :])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config_index", type=int, required=True)
    parser.add_argument("--n_cells", type=int, default=12000, help="test only")
    parser.add_argument("--burn_hours", type=int, default=600, help="test only")
    parser.add_argument("--pilot_hours", type=int, default=600, help="test only")
    parser.add_argument("--divisions", default="200,600", help="test only")
    parser.add_argument("--output_root", default=str(ROOT / "simulation_data/real_networks_rule_model_ssa"))
    args = parser.parse_args()

    names = list(NETWORKS)
    net, rep = names[args.config_index // N_REPLICATES], args.config_index % N_REPLICATES
    folder = os.path.join(args.output_root, net)
    meta_path = os.path.join(folder, f"{net}_rep{rep}_metadata.json")
    if os.path.exists(meta_path):
        print(f"{net} rep{rep}: exists, skipped", flush=True)
        return
    os.makedirs(folder, exist_ok=True)
    genes, _, edges = load_rules(NETWORKS[net])
    n_genes = len(genes)
    pd.DataFrame({"gene": [f"gene_{g + 1}" for g in range(n_genes)], "name": genes}).to_csv(os.path.join(folder, "gene_order.txt"), sep="\t", index=False)
    pd.DataFrame([(f"gene_{a + 1}", f"gene_{b + 1}", s) for a, b, s in edges], columns=["Gene1", "Gene2", "Type"]).to_csv(os.path.join(folder, "GroundTruthNetwork.csv"), index=False)
    kon = compile_k_on(net)
    started = time.time()

    n_pilot = min(300, args.n_cells)
    A, M, P, _ = start_state(net, genes, n_pilot)
    seeds = 10_000_000 + 1000 * names.index(net) + np.arange(n_pilot)
    pilot = ssa_cells(A.astype(np.int64), M.astype(np.int64), P.astype(np.int64), P_ON / 2, np.array([float(args.pilot_hours)]), kon, seeds)
    K = 0.5 * float(pilot[:, 0, 2, :].mean())
    print(f"{net} rep{rep}: K = {K:.0f} ({K / P_ON:.3f} of the on level), pilot {time.time() - started:.0f} s", flush=True)

    divisions = [int(d) for d in args.divisions.split(",")]
    times = sorted(set(range(0, args.burn_hours + 1, SAVE_EVERY)) | set(divisions))
    A, M, P, on = start_state(net, genes, args.n_cells)
    seeds = 1_000_000 * (rep + 1) + np.arange(args.n_cells)
    chain = ssa_cells(A.astype(np.int64), M.astype(np.int64), P.astype(np.int64), K, np.array(times, float), kon, seeds)      # cells x times x 3 x genes
    print(f"{net} rep{rep}: main chain done, {time.time() - started:.0f} s", flush=True)

    cell_id = np.arange(args.n_cells)
    before = os.path.join(folder, f"{net}_rep{rep}_before_division.csv")
    with open(before + ".tmp", "w") as handle:
        handle.write(",".join(["cell_id", "time_step"] + gene_columns(n_genes)) + "\n")
        for i, t in enumerate(times):
            write_rows(handle, [cell_id, np.full(args.n_cells, t)], values_of(chain[:, i]))
    os.replace(before + ".tmp", before)

    for division in divisions:
        state = np.repeat(chain[:, times.index(division)], 2, axis=0).astype(np.int64)      # rows 2i and 2i+1 are the sisters of clone i, identical at division
        n2 = 2 * args.n_cells
        sister_seeds = 100_000_000 + 10_000_000 * (rep + 1) + 1_000_000 * (division // 100) + np.arange(n2)
        twins = ssa_cells(state[:, 0, :].copy(), state[:, 1, :].copy(), state[:, 2, :].copy(), K, np.arange(TWIN_HOURS + 1, dtype=float), kon, sister_seeds)
        clone_id, replicate = np.repeat(np.arange(args.n_cells), 2), np.tile([1, 2], args.n_cells)
        path = os.path.join(folder, f"{net}_rep{rep}_div{division}_twins.csv")
        with open(path + ".tmp", "w") as handle:
            handle.write(",".join(["cell_id", "time_step", "clone_id", "replicate"] + gene_columns(n_genes)) + "\n")
            for t in range(TWIN_HOURS + 1):
                write_rows(handle, [np.arange(n2), np.full(n2, t), clone_id, replicate], values_of(twins[:, t]))
        os.replace(path + ".tmp", path)
        print(f"{net} rep{rep}: twins of the {division} h division saved, {time.time() - started:.0f} s", flush=True)

    with open(meta_path + ".tmp", "w") as handle:
        json.dump(dict(network=net, replicate=rep, algorithm="exact Gillespie SSA (numba)", rules=str(NETWORKS[net]), start_on=on, hill=HILL, K=float(K), K_over_on=float(K / P_ON),
                       P_on=float(P_ON), k_on_low=K_ON_LOW, k_on_high=K_ON_HIGH, k_off=K_OFF, n_cells=args.n_cells, burn_hours=args.burn_hours, divisions=divisions,
                       saved_every_hours=SAVE_EVERY, twin_hours=TWIN_HOURS, pilot=dict(cells=n_pilot, hours=args.pilot_hours, K="half the on level"),
                       seconds=time.time() - started, threads=int(numba.get_num_threads())), handle, indent=1)
    os.replace(meta_path + ".tmp", meta_path)
    print(f"{net} rep{rep}: done, {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
