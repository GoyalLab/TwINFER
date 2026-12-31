#!/usr/bin/env python3
"""Target tables of TFs for which ChIP-Atlas has experiments but no "Target Genes" table (TBXT, listed as T, and ZUP1, listed as ZUFSP), made from its peak files.

Rule    : as in the ChIP-Atlas tables: score of a gene in an experiment = highest score of the peaks within 5 kb of a transcription start site of the gene
          (RefSeq protein-coding transcripts, NM_). Only genes that ChIP-Atlas has in its tables.
          Check: SOX17 and GATA6 tables made this way contain every entry of the ChIP-Atlas tables with the same score, and at most 2 % more genes.
Inputs  : settings.json: experiment list, peak files (https://chip-atlas.dbcls.jp/data/hg38/eachData/bed05/<experiment>.05.bed), refGene.txt.gz (UCSC hg38), ChIP-Atlas tables.
Outputs : chipatlas_from_peaks_dir/hg38_<TF>.tsv, same layout as the ChIP-Atlas tables
Usage   : python3 chip_atlas_peak_targets.py      Runtime: about 2 minutes, < 1 GB."""
# %% Imports
import collections, gzip
import numpy as np
from settings import SETTINGS, path

# %% Settings
DISTANCE = 5000


# %% Functions
def start_sites():
    """Transcription start sites (chromosome, position) of every gene, protein-coding transcripts."""
    sites = collections.defaultdict(set)
    with gzip.open(path("refseq_genes"), "rt") as f:
        for line in f:
            p = line.split("\t")
            if p[1].startswith("NM"): sites[p[12]].add((p[2], int(p[4]) if p[3] == "+" else int(p[5])))
    return sites


def gene_scores(peak_file, sites):
    """Highest peak score within DISTANCE of a start site, for every gene with a peak."""
    peaks = collections.defaultdict(list)
    for line in open(peak_file):
        p = line.split("\t"); peaks[p[0]].append((int(p[1]), int(p[2]), int(p[4])))
    peaks = {c: np.array(v) for c, v in peaks.items()}; scores = {}
    for gene, positions in sites.items():
        for c, t in positions:
            if c not in peaks: continue
            b = peaks[c]; near = (b[:, 0] <= t + DISTANCE) & (b[:, 1] >= t - DISTANCE)
            if near.any(): scores[gene] = max(scores.get(gene, 0), int(b[near, 2].max()))
    return scores


# %% Main
if __name__ == "__main__":
    known = set()
    for table in path("chipatlas_target_dir").glob("hg38_*.tsv"):
        with open(table, encoding="utf-8", errors="replace") as f: known.update(line[:line.find("\t")] for line in f)
    sites = {g: s for g, s in start_sites().items() if g in known}
    chip = SETTINGS["chip"]; experiments = collections.defaultdict(list)
    with open(path("chipatlas_experiment_list"), encoding="utf-8", errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 6 and p[1] == chip["genome"] and p[2] == chip["antigen_class"]: experiments[p[3]].append((p[0], p[5].replace(" ", "_")))
    path("chipatlas_from_peaks_dir").mkdir(parents=True, exist_ok=True)
    for tf, antigen in SETTINGS["chipatlas_antigens_from_peaks"].items():
        columns = sorted(experiments[antigen]); assert columns, antigen
        scores = [gene_scores(path("chipatlas_peak_dir") / f"{e}.05.bed", sites) for e, _ in columns]
        genes = sorted(set().union(*scores))
        with open(path("chipatlas_from_peaks_dir") / f"{chip['genome']}_{tf}.tsv", "w") as o:
            o.write("\t".join(["Target_genes", f"{tf}|Average"] + [f"{e}|{c}" for e, c in columns]) + "\n")
            for g in genes:
                v = [s.get(g, 0) for s in scores]; o.write("\t".join([g, f"{np.mean(v):.6g}"] + [str(x) for x in v]) + "\n")
        print(tf, "|", len(columns), "experiments |", len(genes), "genes |", sum(max(s.get(g, 0) for s in scores) >= chip["min_score"] for g in genes), "with score >=", chip["min_score"])
