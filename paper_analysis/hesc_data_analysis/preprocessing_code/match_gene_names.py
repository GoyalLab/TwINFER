#!/usr/bin/env python3
"""Genes that the count matrix has under another name than the TF catalogue, the exclusion list or the ChIP-Atlas tables.

Names   : official HGNC symbols and their previous symbols; a previous symbol counts only if exactly one gene had it.
Uses    : TF (in the TF catalogue), excluded gene (on exclusion list B), ChIP-Atlas gene (other_name = the name in the ChIP-Atlas tables; only if no gene of the
          data has that name).
Inputs  : settings.json (h5ad, hgnc, tf_catalogue, exclusion_list, chipatlas_target_dir).
Output  : preprocessing/gene_names_to_match.csv (gene = name in the data, other_name, use)
Usage   : python3 match_gene_names.py      Runtime: about 2 minutes, < 2 GB."""
# %% Imports
import json
import anndata as ad, h5py, pandas as pd
from settings import path

# %% Main
if __name__ == "__main__":
    hgnc = pd.read_csv(path("hgnc"), sep="\t", dtype=str, usecols=["symbol", "prev_symbol"]).fillna("")
    symbols, previous, older = set(hgnc.symbol), {}, {}
    for symbol, names in zip(hgnc.symbol, hgnc.prev_symbol):
        older[symbol] = [n for n in names.split("|") if n]
        for n in older[symbol]: previous.setdefault(n, set()).add(symbol)

    def current(gene):
        """Current HGNC symbol of a gene name."""
        return gene if gene in symbols or len(previous.get(gene, ())) != 1 else next(iter(previous[gene]))

    with h5py.File(path("h5ad"), "r") as f: genes = set(ad.io.read_elem(f["var"]).index.astype(str))
    lists = {"TF": {l.strip() for l in open(path("tf_catalogue")) if l.strip()}, "excluded gene": set(json.load(open(path("exclusion_list")))["_union_all"])}
    chip = set()
    for table in path("chipatlas_target_dir").glob("hg38_*.tsv"):
        chip.add(table.stem[5:])
        with open(table, encoding="utf-8", errors="replace") as f: chip.update(line[:line.find("\t")] for line in f)
    rows = []
    for use, names in lists.items():
        now = {current(n): n for n in sorted(names)}
        rows += [(g, now[current(g)], use) for g in genes if g not in names and g.upper() not in names and current(g) in now]
    for g in genes - chip:
        s = current(g)
        rows += [(g, n, "ChIP-Atlas gene") for n in [s] + older.get(s, []) if n in chip and n not in genes and (n == s or previous[n] == {s})]
    out = pd.DataFrame(rows, columns=["gene", "other_name", "use"]).sort_values(["use", "gene", "other_name"])
    out.to_csv(path("gene_names_to_match"), index=False)
    print(out.groupby("use").gene.nunique().to_string())
