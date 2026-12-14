"""Build the Boolean rule files (BoolODE format, columns Gene<TAB>Rule) read by simulate_real_networks_rule_model_ssa.py.

Seven real networks, two origins:
  mCAD, VSC, HSC, GSD   Curated Boolean models that ship with BoolODE / BEELINE (https://github.com/Murali-group/BoolODE, data/, checkout at commit ba8884a).
                        The rule files and the initial conditions (<net>_ics.txt, none for VSC) are copied unchanged.
  B_cell_activation     Generated here from a signed adjacency matrix (edge_sources/B_cell.txt; Singh, Medina & Pongubala, PNAS 2005, Fig. 3, 20 edges)
  Pluripotent           Generated here from a signed adjacency matrix (edge_sources/Pluripotent.txt, 36 genes, 85 edges)
  EMT                   Generated here from the 100-edge EMT list with miRNAs (edge_sources/EMT_with_miRNA_edges.tsv; Type 1 = activation, 2 = inhibition)
No curated rules exist for the three generated networks (BoolODE's own data/EMT.txt is a different, 61-node network).

Convention of the generated rules (a signed edge list holds no information on AND / OR between regulators, so regulators are assumed independent):
    target = (activator_1 or activator_2 ...) and not (repressor_1 or repressor_2 ...)
A gene that is never a target gets the rule "its own name" (keep your state); the simulation treats such a gene as unregulated.
Gene names are made valid Python identifiers (every character outside [A-Za-z0-9_] becomes '_': IL-7R -> IL_7R), because BoolODE evaluates the rules as Python code.
Row order = gene numbering (gene_1, gene_2, ...) of the simulation:
  matrix networks   targets in order of first appearance in the edge list (scanned source by source), then genes that are only regulators (alphabetical), then genes without any edge
                    (Pluripotent: SALL2, TEAD2, ZBTB12, ZNF286A, ZNF286B), in the order of the gene list
  EMT               the 17 genes of edge_sources/EMT_genes.txt, in that order. Edges whose source is a miRNA are post-transcriptional and not part of any rule, so the miRNAs
                    do not appear (this is the 17 transcription-factor genes of the EMT-with-miRNA model).
B cell gene list: PAX5 is the matrix's Pax-5 (a name containing the substring 'x_' is misread by BoolODE's species classification).

Inputs  : <input_folder>/edge_sources/{B_cell.txt, B_cell_genes.txt, Pluripotent.txt, Pluripotent_genes.txt, EMT_with_miRNA_edges.tsv, EMT_genes.txt}
          --boolode_data: the data/ folder of the BoolODE checkout (default: code/BoolODE/data under the project root)
Outputs : <input_folder>/rules/{mCAD,VSC,HSC,GSD,B_cell_activation,EMT,Pluripotent}_rules.txt and {GSD,HSC,mCAD}_ics.txt
Usage   : source env.sh; python make_rule_files.py [--input_folder DIR] [--boolode_data DIR] [--output DIR] [--reference DIR]
          --reference DIR compares every written file with the file of the same name in DIR and reports identical / same regulators in another operand order / different.
Requires: numpy, pandas, twinfer (for the project root only)
Runtime : seconds
"""
# %% Imports
import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from twinfer.utils.paths import get_data_root

# %% Settings
ROOT = get_data_root().parent
BOOLODE_NETWORKS = ["mCAD", "VSC", "HSC", "GSD"]
BOOLODE_INITIAL_CONDITIONS = ["GSD", "HSC", "mCAD"]


# %% Functions
def sanitize(name):
    """Valid Python identifier: characters outside [A-Za-z0-9_] become '_', a leading digit gets a '_' in front."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return "_" + name if name[:1].isdigit() else name


def read_names(path):
    """Non-empty stripped lines of a text file."""
    return [line.strip() for line in open(path) if line.strip()]


def matrix_edges(matrix_path, genes):
    """Signed edges (regulator, target, sign) of a matrix with rows = regulators and columns = targets, scanned row by row."""
    matrix = np.loadtxt(matrix_path, delimiter=",")
    assert matrix.shape == (len(genes), len(genes)), f"{matrix_path}: shape {matrix.shape} does not match {len(genes)} genes"
    return [(genes[i], genes[j], "+" if matrix[i, j] > 0 else "-") for i in range(len(genes)) for j in range(len(genes)) if matrix[i, j] != 0]


def rule_text(activators, repressors, gene):
    """Rule of a gene from its activators and repressors: (A or ...) and not (R or ...), or the gene itself if it has none."""
    act = "(" + " or ".join(activators) + ")" if activators else ""
    rep = "not (" + " or ".join(repressors) + ")" if repressors else ""
    return f"{act} and {rep}" if act and rep else act or rep or gene


# %% Run
# B cell: the operand order of two rules differs from the order of the matrix scan. The simulations use this order; the order matters for a rule with three or more operands
# because the continuous OR 1 - (1 - a)(1 - b)(1 - c) is rounded in the order of the operands.
OPERAND_ORDER = {"B_cell_activation": {"EBF": {"+": ["PU_1", "E2A", "IL_7R"]}, "E2A": {"-": ["Notch_1", "C_EBPa"]}}}


def rules_from_edges(edges, genes, order=None, operand_order=None):
    """Rows (gene, rule). order=None: targets by first appearance, then regulator-only genes (alphabetical), then genes without an edge in the order of `genes`;
    otherwise the rows follow `order`. operand_order {gene: {sign: [regulators]}} sets the order of the operands of a rule (same regulators)."""
    activators, repressors, targets = {}, {}, []
    for source, target, sign in edges:
        if target not in activators:
            activators[target], repressors[target] = [], []
            targets.append(target)
        group = activators[target] if sign == "+" else repressors[target]
        if source not in group:
            group.append(source)
    for gene, signs in (operand_order or {}).items():
        for sign, names in signs.items():
            group = activators[gene] if sign == "+" else repressors[gene]
            assert sorted(group) == sorted(names), f"{gene}: operand order {names} does not match the regulators {group}"
            group[:] = names
    if order is None:
        sources = {source for source, _, _ in edges}
        order = targets + sorted(sources - set(targets)) + [g for g in genes if g not in sources and g not in targets]
    return [(gene, rule_text(activators.get(gene, []), repressors.get(gene, []), gene)) for gene in order]


def write_rules(path, rows):
    """Write the table of gene rules (columns Gene, Rule) to ``path``."""
    with open(path, "w") as out:
        out.write("Gene\tRule\n")
        for gene, rule in rows:
            out.write(f"{gene}\t{rule}\n")


def compare(written, reference):
    """identical / same regulators in another operand order / different."""
    if not reference.exists():
        return "no reference file"
    a, b = written.read_text(), reference.read_text()
    if a == b:
        return "identical"
    rows_a, rows_b = [r.split("\t", 1) for r in a.splitlines()[1:]], [r.split("\t", 1) for r in b.splitlines()[1:]]
    if [g for g, _ in rows_a] == [g for g, _ in rows_b] and all(sorted(re.findall(r"\w+|[()]", x)) == sorted(re.findall(r"\w+|[()]", y)) for (_, x), (_, y) in zip(rows_a, rows_b)):
        return "same genes, same order, same regulators (other operand order in " + str(sum(x != y for (_, x), (_, y) in zip(rows_a, rows_b))) + " rules)"
    return "DIFFERENT"


def main():
    """Command line entry point of the script: build the Boolean rule files (BoolODE format, columns Gene<TAB>Rule) read by simulate_real_networks_rule_model_ssa.py."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_folder", default=str(ROOT / "final_figure_data/benchmarks/real_network/input_folder"))
    parser.add_argument("--boolode_data", default=str(ROOT / "code/BoolODE/data"))
    parser.add_argument("--output", default=None, help="default: <input_folder>/rules")
    parser.add_argument("--reference", default=None)
    args = parser.parse_args()
    source_dir = Path(args.input_folder) / "edge_sources"
    out_dir = Path(args.output) if args.output else Path(args.input_folder) / "rules"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    for net in BOOLODE_NETWORKS:                                      # curated BoolODE / BEELINE models: copied unchanged
        shutil.copyfile(Path(args.boolode_data) / f"{net}.txt", out_dir / f"{net}_rules.txt")
        written.append(out_dir / f"{net}_rules.txt")
    for net in BOOLODE_INITIAL_CONDITIONS:
        shutil.copyfile(Path(args.boolode_data) / f"{net}_ics.txt", out_dir / f"{net}_ics.txt")
        written.append(out_dir / f"{net}_ics.txt")

    for net, stem in (("B_cell_activation", "B_cell"), ("Pluripotent", "Pluripotent")):      # generated from a signed matrix
        genes = read_names(source_dir / f"{stem}_genes.txt")
        edges = [(sanitize(a), sanitize(b), s) for a, b, s in matrix_edges(source_dir / f"{stem}.txt", genes)]
        write_rules(out_dir / f"{net}_rules.txt", rules_from_edges(edges, [sanitize(g) for g in genes], operand_order=OPERAND_ORDER.get(net)))
        written.append(out_dir / f"{net}_rules.txt")

    table = pd.read_csv(source_dir / "EMT_with_miRNA_edges.tsv", sep="\t")      # EMT: transcription-factor edges only
    table = table[~table.Source.str.startswith("miR")]
    edges = [(a, b, "+" if t == 1 else "-") for a, b, t in zip(table.Source, table.Target, table.Type)]
    genes = read_names(source_dir / "EMT_genes.txt")
    write_rules(out_dir / "EMT_rules.txt", rules_from_edges(edges, genes, order=genes))
    written.append(out_dir / "EMT_rules.txt")

    for path in written:
        print(f"{path.name:28s}" + (compare(path, Path(args.reference) / path.name) if args.reference else "written"))


# %% Main
if __name__ == "__main__":
    main()
