#!/usr/bin/env python3
"""Human T-cell progenitors (Michaels et al. 2024; T1 = day 5, T2 = day 10): GEO matrices + lineage-barcode reads -> filtered counts and clones.

Steps  : 1. keep cells with <= 20 % mitochondrial counts and >= 200 genes;
         2. lineage barcodes, with the rules of the original paper (STAR Methods). Read 1 = 16 bp cell barcode + 12 bp UMI. Read 2 holds the lineage barcode:
            four blocks of 4 random bases between fixed pairs of bases (BARCODE_PATTERN). Then
            a. reads of one UMI in one cell with different lineage barcodes: if all are at most 1 base from the most frequent one, that one is kept;
               otherwise the UMI is removed,
            b. a lineage barcode seen with one UMI only is replaced by one seen more often that differs by 1 base; without such a barcode it is removed,
            c. keep cells that are in the GEO matrices, cell-barcode pairs with >= 2 UMIs, and lineage barcodes found in more than one cell,
            d. in every cell, remove lineage barcodes with less than half the UMIs of the most frequent one;
            A cell is identified by its sample and its cell barcode, because 13 cell barcodes occur in both samples;
         3. clones: cells that share a lineage barcode are linked. A group of linked cells is cut in two where few links hold it together, and cells with few
            links (<= 55 % of the best linked cell) are removed.
Input  : raw_data/Michaels_GEO (GSM7916614 = T1, GSM7916615 = T2) and raw_data/Michaels_TLB_fastq (SRR26941209-12, -15, -16, -19, -20).
Output : <REBUILD>/t_cell_Michaels/: michaels_T1_qc.h5ad, michaels_T2_qc.h5ad (counts) and cell_to_clone.csv (cell_barcode, sample, clone_id).
Run    : PYTHONHASHSEED=0 python3 call_clones_and_filter_cells.py        (launcher: run_call_clones_and_filter_cells.sbatch)
         Step 3 depends on the order in which Python goes through sets of cells, so PYTHONHASHSEED has to be fixed to get the same clones in every run.
"""
# %% Imports
import collections
import gzip
import os
import re
import sys

import networkx as nx
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from real_data_paths import MICHAELS_GEO, MICHAELS_TLB_FASTQ, REBUILD
from shared_functions import cell_quality, load_10x_counts

# %% Settings
OUTPUT = os.path.join(REBUILD, "t_cell_Michaels")
SAMPLES = {"T1": "GSM7916614", "T2": "GSM7916615"}
FASTQ_RUNS = {"T1": ["SRR26941209", "SRR26941210", "SRR26941211", "SRR26941212"], "T2": ["SRR26941215", "SRR26941216", "SRR26941219", "SRR26941220"]}
MAX_MITO_PERCENT, MIN_GENES = 20.0, 200
BARCODE_PATTERN = re.compile(r"AT([ACGT]{4})CT([ACGT]{4})AC([ACGT]{4})TC([ACGT]{4})GT")
CELL_BARCODE_LENGTH, UMI_LENGTH = 16, 12
MIN_UMIS, MIN_FRACTION_OF_TOP_BARCODE = 2, 0.5
MIN_CELLS_TO_CUT, MIN_PART_OF_CUT, MIN_LINKS_OF_BEST_CELL = 4, 0.25, 0.55


# %% Functions
def filter_cells(sample):
    """Counts of one sample after the mitochondrial and gene filters; also returns the names of all cells of the GEO matrix (T1|cell barcode, without the -1 ending)."""
    adata = load_10x_counts(os.path.join(MICHAELS_GEO, f"{SAMPLES[sample]}_{sample}_"), suffix="")
    adata.X = adata.X.tocsr()
    adata.obs_names = [f"{sample}|{name}" for name in adata.obs_names]
    all_cells = [name.split("-")[0] for name in adata.obs_names]
    mito, n_genes, total = cell_quality(adata.X, adata.var_names)
    adata.obs = adata.obs.assign(timepoint=sample, n_genes_by_counts=n_genes, pct_counts_mt=mito, total_counts=total)
    kept = adata[(mito <= MAX_MITO_PERCENT) & (n_genes >= MIN_GENES)].copy()
    print(f"{sample}: {adata.n_obs} cells, {kept.n_obs} after the filters", flush=True)
    return kept, all_cells


def read_lineage_barcodes():
    """Number of reads of every (cell, UMI, lineage barcode); a cell is named T1|cell barcode or T2|cell barcode."""
    reads = collections.Counter()
    for sample, run in ((sample, run) for sample, runs in FASTQ_RUNS.items() for run in runs):
        first, second = (os.path.join(MICHAELS_TLB_FASTQ, f"{run}_{i}.fastq.gz") for i in (1, 2))
        with gzip.open(first, "rt") as read1, gzip.open(second, "rt") as read2:
            for line, (sequence1, sequence2) in enumerate(zip(read1, read2)):
                if line % 4 != 1:                                # the sequence is the second of the four lines of a read
                    continue
                cell, umi = sequence1[:CELL_BARCODE_LENGTH], sequence1.strip()[CELL_BARCODE_LENGTH:CELL_BARCODE_LENGTH + UMI_LENGTH]
                found = BARCODE_PATTERN.search(sequence2)
                if found and len(umi) == UMI_LENGTH and "N" not in cell + umi:
                    reads[f"{sample}|{cell}", umi, "".join(found.groups())] += 1
        print(f"{sample} {run}: {sum(reads.values())} reads with a lineage barcode so far", flush=True)
    return reads


def one_base_apart(a, b):
    """True if two lineage barcodes (same length) differ in at most one base."""
    return sum(x != y for x, y in zip(a, b)) <= 1


def one_barcode_per_umi(reads):
    """Lineage barcode of every UMI (step 2a), as a list of (cell, lineage barcode)."""
    per_umi = collections.defaultdict(list)
    for (cell, umi, barcode), n in reads.items():
        per_umi[cell, umi].append((barcode, n))
    kept = []
    for (cell, _), found in per_umi.items():
        found.sort(key=lambda item: -item[1])
        if all(one_base_apart(found[0][0], barcode) for barcode, _ in found[1:]):
            kept.append((cell, found[0][0]))
    return kept


def replace_rare_barcode(barcode, position):
    """The barcode with more than one UMI that differs by one base (step 2b), or None. ``position``: these barcodes with their order of appearance.

    If several fit, one that differs in the first base of a block is taken first, otherwise the one that appeared first.
    """
    for i in range(0, len(barcode), 4):
        for base in "ACGT":
            if barcode[:i] + base + barcode[i + 1:] in position:
                return barcode[:i] + base + barcode[i + 1:]
    similar = [barcode[:i] + base + barcode[i + 1:] for i in range(len(barcode)) for base in "ACGT"]
    return min((b for b in similar if b in position), key=position.get, default=None)


def cells_of_barcodes(umis, cells_in_matrices):
    """Set of cells of every lineage barcode after the filters 2b-2d."""
    n_umis = collections.Counter(barcode for _, barcode in umis)
    position = {barcode: i for i, barcode in enumerate(b for b, n in n_umis.items() if n > 1)}
    counts = collections.Counter()
    for cell, barcode in umis:
        barcode = barcode if barcode in position else replace_rare_barcode(barcode, position)
        if barcode is not None:
            counts[cell, barcode] += 1
    counts = {key: n for key, n in counts.items() if key[0] in cells_in_matrices and n >= MIN_UMIS}
    n_cells = collections.Counter(barcode for _, barcode in counts)
    per_cell = collections.defaultdict(list)
    for (cell, barcode), n in counts.items():
        if n_cells[barcode] > 1:
            per_cell[cell].append((barcode, n))
    cells = collections.defaultdict(set)
    for cell, found in per_cell.items():
        top = max(n for _, n in found)
        for barcode, n in found:
            if n >= MIN_FRACTION_OF_TOP_BARCODE * top:
                cells[barcode].add(cell)
    print(f"cells with a lineage barcode: {len(per_cell)}, lineage barcodes: {len(cells)}", flush=True)
    return cells


def link_cells(cells_of_barcode):
    """Graph in which cells that share a lineage barcode are linked."""
    graph = nx.Graph()
    for cells in cells_of_barcode.values():
        cells = sorted(cells)
        for i, cell in enumerate(cells):
            graph.add_node(cell)
            graph.add_edges_from((cell, other) for other in cells[i + 1:])
    return graph


def cut_group(group):
    """The parts of a group after removing the fewest links (or, if that does not work, the fewest cells) that separate it; None if a part would have
    fewer than 2 cells or less than a quarter of the group."""
    n_cells = group.number_of_nodes()
    if n_cells < MIN_CELLS_TO_CUT:
        return None
    for find_cut, remove in ((nx.minimum_edge_cut, "remove_edges_from"), (nx.minimum_node_cut, "remove_nodes_from")):
        try:
            cut = find_cut(group)
        except nx.NetworkXException:                             # no such cut, e.g. if all cells are linked to each other
            continue
        rest = group.copy()
        getattr(rest, remove)(cut)
        parts = [rest.subgraph(cells).copy() for cells in nx.connected_components(rest)]
        if len(parts) > 1 and all(len(part) >= max(2, MIN_PART_OF_CUT * n_cells) for part in parts):
            return parts
    return None


def remove_weakly_linked_cells(group):
    """The group without the cells that have <= 55 % of the links of its best linked cell."""
    if group.number_of_nodes() < 2:
        return group
    most = max(links for _, links in group.degree())
    return group.subgraph([cell for cell, links in group.degree() if links > MIN_LINKS_OF_BEST_CELL * most]).copy()


def split_into_clones(graph):
    """Clones (lists of cells): every group of linked cells is cut and cleaned until nothing changes any more."""
    clones, groups = [], [graph.subgraph(cells).copy() for cells in nx.connected_components(graph)]
    while groups:
        group = groups.pop()
        parts = cut_group(group)
        if parts is None:
            group = remove_weakly_linked_cells(group)
            if group.number_of_nodes() < 2:
                continue
            parts = [group.subgraph(cells).copy() for cells in nx.connected_components(group)]
            if len(parts) == 1:
                parts = cut_group(group)
        if parts is None:
            clones.append(sorted(group.nodes()))
        else:
            groups.extend(parts)
    return clones


def main():
    """Write the filtered counts of both samples and the clone table."""
    os.makedirs(OUTPUT, exist_ok=True)
    cells_in_matrices = set()
    for sample in SAMPLES:
        adata, all_cells = filter_cells(sample)
        adata.write_h5ad(os.path.join(OUTPUT, f"michaels_{sample}_qc.h5ad"))
        cells_in_matrices.update(all_cells)
    umis = one_barcode_per_umi(read_lineage_barcodes())
    clones = split_into_clones(link_cells(cells_of_barcodes(umis, cells_in_matrices)))
    table = pd.DataFrame([(*reversed(cell.split("|")), f"clone_{i}") for i, cells in enumerate(clones) for cell in cells],
                         columns=["cell_barcode", "sample", "clone_id"])
    table.to_csv(os.path.join(OUTPUT, "cell_to_clone.csv"), index=False)
    in_both = (table.groupby("clone_id")["sample"].nunique() > 1).sum()
    print(f"clones: {len(clones)}, cells in a clone: {len(table)}, clones with cells of both samples: {in_both}", flush=True)


# %% Main
if __name__ == "__main__":
    main()
