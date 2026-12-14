#!/usr/bin/env python3
"""Download the ChIP-Atlas target genes of every transcription factor for the cell-type class of a unit (needs internet access).

Figure   : real_data_analysis_and_melanoma (Figure 5), covariance decomposition of real data; first step for units with candidate_mode = chipatlas.
Purpose  : the candidate TF -> target pairs of a unit are the ChIP-Atlas binding pairs of its tissue / cell-type class. The recipe is the one
           of the FM01 list (yscher's fm01_candidates_chipatlas_epidermis_176512.tsv): for every TF, the ChIP-Atlas target file of its
           ChIP-seq experiments (+-5 kb of the transcription start site); keep the experiments of the chosen cell-type class (and cell types);
           a gene is a target of the TF if its binding score in ANY of those experiments is >= --min-score (default 100).
           This step does not look at any expression data, so one download serves every unit with the same genome, class and cell types.
Input    : input_folder/units.csv (genome, chipatlas_class, chipatlas_celltypes of the unit), input_folder/TF_names_v_1.01.txt (Lambert et al. 2018 human TFs;
           mouse TFs are matched by their upper-case symbol), input_folder/experimentList_hg38_mm10_TFs.tsv (ChIP-Atlas experiment list: id, genome,
           track class, antigen, cell-type class, cell type).
Output   : input_folder/chipatlas_cache/<genome>_<class>_<cell-type hash>_score<min>.json  one entry per TF: status ok / failed /
           no_selected_experiments_in_target_file, number of experiments, bound genes (upper case). Entries already in the file are not downloaded again,
           so an interrupted run can simply be repeated (failed entries are retried).
Usage    : python download_chipatlas_targets.py --unit LARRY_day2 [--min-score 100] [--max-tfs N]
Requires : requests, pandas (twinfer-code environment); outbound access to https://chip-atlas.dbcls.jp.
"""
# %% Imports
import sys
import argparse
import hashlib
import io
import json
import os
import time

import pandas as pd
import requests

# %% Settings
ROOT = (os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first"))
INPUT = os.path.join(ROOT, "final_figure_data", "real_data_analysis_and_melanoma", "input_folder")
URL = "https://chip-atlas.dbcls.jp/data/{genome}/target/{tf}.5.tsv"          # ".5" = +-5 kb of the TSS


# %% Functions
def cache_path(genome, chip_class, celltypes, min_score, input_dir=INPUT):
    """Cache file shared by all units with the same genome, class, cell types and score threshold."""
    digest = hashlib.md5(";".join(sorted(celltypes)).encode()).hexdigest()[:8] if celltypes else "allcelltypes"
    slug = chip_class.replace(" ", "_")
    return os.path.join(input_dir, "chipatlas_cache", f"{genome}_{slug}_{digest}_score{min_score:g}.json")


def selected_experiments(genome, chip_class, celltypes, input_dir=INPUT):
    """Experiments of the class (and cell types, empty = all) -> {upper-case TF: (ChIP-Atlas antigen name, set of experiment ids)}."""
    experiments = pd.read_csv(os.path.join(input_dir, "experimentList_hg38_mm10_TFs.tsv"), sep="\t", header=None,
                              names=["id", "genome", "track", "antigen", "cls", "ctype"], dtype=str)
    chosen = experiments[(experiments.genome == genome) & (experiments.cls == chip_class)]
    if celltypes:
        chosen = chosen[chosen.ctype.isin(celltypes)]
    by_tf = {}
    for r in chosen.itertuples():
        by_tf.setdefault(r.antigen.upper(), (r.antigen, set()))[1].add(r.id)
    return by_tf


# %% Main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", required=True)
    ap.add_argument("--units-csv", default=os.path.join(INPUT, "units.csv"))
    ap.add_argument("--min-score", type=float, default=100.0)
    ap.add_argument("--max-tfs", type=int, default=None, help="only the first N TFs (for tests)")
    a = ap.parse_args()
    row = pd.read_csv(a.units_csv, index_col="unit", keep_default_na=False).loc[a.unit]
    celltypes = [t for t in row["chipatlas_celltypes"].split(";") if t]
    genome, chip_class = row["genome"], row["chipatlas_class"]
    by_tf = selected_experiments(genome, chip_class, celltypes)
    tf_list = sorted({l.strip().upper() for l in open(os.path.join(INPUT, "TF_names_v_1.01.txt")) if l.strip()})
    todo = [t for t in tf_list if t in by_tf][:a.max_tfs]
    print(f"{genome} class '{chip_class}' ({len(celltypes) or 'all'} cell types): {sum(len(v[1]) for v in by_tf.values())} experiments of "
          f"{len(by_tf)} TFs; {len(todo)} of the {len(tf_list)} Lambert TFs have at least one", flush=True)
    path = cache_path(genome, chip_class, celltypes, a.min_score)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cache = json.load(open(path)) if os.path.exists(path) else {}
    for i, tf in enumerate(todo):
        if tf in cache and cache[tf]["status"] != "failed":
            continue
        antigen, ids = by_tf[tf]
        try:
            reply = requests.get(URL.format(genome=genome, tf=antigen), timeout=120)
            reply.raise_for_status()
            table = pd.read_csv(io.StringIO(reply.text), sep="\t")
            columns = [c for c in table.columns[1:] if c.split("|")[0] in ids]          # column names are '<experiment id>|<antigen>|<cell type>'
            if not columns:
                cache[tf] = {"status": "no_selected_experiments_in_target_file"}
            else:
                score = table[columns].apply(pd.to_numeric, errors="coerce").max(axis=1)
                genes = table.iloc[:, 0].astype(str).str.upper()
                cache[tf] = {"status": "ok", "n_experiments": len(columns), "bound_genes": sorted(set(genes[score >= a.min_score]))}
        except Exception as error:                                                       # keep going; failed TFs are retried on the next run
            cache[tf] = {"status": "failed", "error": str(error)[:200]}
        json.dump(cache, open(path, "w"))
        print(f"[{i + 1}/{len(todo)}] {tf}: {cache[tf]['status']}", flush=True)
        time.sleep(0.3)                                                                  # be polite to the server
    ok = sum(1 for v in cache.values() if v["status"] == "ok")
    print(f"{path}: {ok} TFs with targets, {sum(1 for v in cache.values() if v['status'] == 'failed')} failed", flush=True)
