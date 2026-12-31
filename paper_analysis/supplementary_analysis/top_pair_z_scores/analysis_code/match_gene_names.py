#!/usr/bin/env python3
"""Genes that the data has under another name than the two human gene lists (TF_names_v_1.01.txt,
exclusion_list_B.json).

Two reasons: the data or the list uses an older symbol, or the mouse gene has another name than the human gene
(Trp53 / TP53, Zfp148 / ZNF148).
Human data: symbol -> current HGNC symbol (only if exactly one gene had the older symbol).
Mouse data: symbol -> current MGI symbol -> human gene of the MGI mouse-human homology table.
  TFs              : only one-to-one pairs (one human gene, and no other mouse gene for this human gene)
  excluded targets : every human partner is on the exclusion list (mouse histones often have several); mouse
                     genes without an entry in the homology table are compared by their current symbol
                     (e.g. histones)
Output: gene_names_to_match.csv (species, gene = upper-case name in the data, human_symbol,
        use = TF | excluded target).
Usage: python3 match_gene_names.py GENES.json HGNC.txt MRK_List1.rpt HOM_MouseHumanSequence.rpt OUT.csv
       (GENES.json: dataset -> detected genes)"""

import json
import os
import sys
import pandas as pd

genes_json, hgnc, mrk, hom, out = sys.argv[1:]
FIG = os.environ["TWINFER_PROJECT_ROOT"] + "/final_figure_data/real_data_analysis_and_melanoma/input_folder"
MOUSE = "mouse_"  # start of the names of the mouse datasets
tf = {l.strip() for l in open(f"{FIG}/TF_names_v_1.01.txt") if l.strip()}
exc = set(json.load(open(f"{FIG}/exclusion_list_B.json"))["_union_all"])

h = pd.read_csv(hgnc, sep="\t", usecols=["symbol", "prev_symbol"], dtype=str).fillna("")
approved, previous = set(h.symbol), {}
for s, old in zip(h.symbol, h.prev_symbol):
    for x in filter(None, old.split("|")):
        previous.setdefault(x, set()).add(s)


def human_now(g):
    """Current HGNC symbol of a human gene; unchanged if the symbol is current or its successor is not unique."""
    return g if g in approved or len(previous.get(g, ())) != 1 else next(iter(previous[g]))


m = pd.read_csv(mrk, sep="\t", dtype=str, keep_default_na=False, index_col=False)
m.columns = [c.strip() for c in m.columns]
current = {x.upper(): x for x in m.loc[m.Status == "O", "Marker Symbol"]}
w, renamed = m[m.Status == "W"], {}
for a, b in zip(w["Marker Symbol"], w["Current Marker Symbol (if withdrawn)"]):
    if b:
        renamed.setdefault(a.upper(), set()).add(b)


def mouse_now(g):
    """Current MGI symbol of a mouse gene (upper-case name), or None if there is no unique one."""
    if g in current:
        return current[g]
    return next(iter(renamed[g])) if len(renamed.get(g, ())) == 1 else None


o = pd.read_csv(hom, sep="\t", dtype=str, index_col=False)
key = o.columns[0]
is_mouse = o["Common Organism Name"].str.contains("mouse")
pairs = o.loc[is_mouse, [key, "Symbol"]].merge(
    o.loc[~is_mouse, [key, "Symbol"]], on=key, suffixes=("_mouse", "_human")
)
pairs["Symbol_human"] = pairs.Symbol_human.map(human_now)
partners = pairs.groupby("Symbol_mouse").Symbol_human.agg(set)
back = pairs.groupby("Symbol_human").Symbol_mouse.agg(set)

tf_now, exc_now = {human_now(x) for x in tf}, {human_now(x) for x in exc}
G = json.load(open(genes_json))
rows, other = [], []
for species in ("human", "mouse"):
    names = {
        g.upper() if species == "mouse" else g
        for d, gs in G.items()
        if d.startswith(MOUSE) == (species == "mouse")
        for g in gs
    }
    for g in sorted(names):
        if species == "human":
            human, one = human_now(g), True
        else:
            c = mouse_now(g)
            if c is None:
                continue
            p = partners.get(c, set())
            human, one = (
                (next(iter(p)), len(back[next(iter(p))]) == 1)
                if len(p) == 1
                else (c.upper() if not p else None, False)
            )
            if g in tf and p and not any(x in tf_now for x in p):
                other.append(f"{g}>{'/'.join(sorted(p))}")
            if (
                len(p) > 1
                and g not in tf
                and g not in exc
                and all(x in exc_now and x not in tf_now for x in p)
            ):
                rows.append((species, g, "/".join(sorted(p)), "excluded target"))
        if g in tf or human is None:
            continue
        if human in tf_now:
            if one:
                rows.append((species, g, human, "TF"))
        elif g not in exc and human in exc_now:
            rows.append((species, g, human, "excluded target"))
T = pd.DataFrame(rows, columns=["species", "gene", "human_symbol", "use"])
T.to_csv(out, index=False)
print(T.groupby(["species", "use"]).size().to_string())
print("mouse genes with a TF's name whose human partner is not a TF:", other)
