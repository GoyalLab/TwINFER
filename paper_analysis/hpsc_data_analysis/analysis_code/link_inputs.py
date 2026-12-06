#!/usr/bin/env python3
"""Fill the input folder of the hPSC endoderm (two time point) direction and network figures from the outputs of preprocessing_code/ and inference/.

Figures : direction_vs_standins, direction_across_tf_heritability, twinfer_calls_network, tf_network_top15.
Built   : tf_pairs.csv.gz (Stage I ChIP TF -> target pairs with h > 0 in both genes, with their twin scores and direction test), the combined GENIE3
          matrices if only their parts exist, SCODE's mean matrix as float32 .npy.
Linked  : the other tables and the method fits.
Input   : final_figure_data/hpsc_data_analysis/{preprocessing, analysis_data/inference}
Output  : final_figure_data/hpsc_data_analysis/input_folder/ (entries are replaced) and input_folder/sources.csv (where every entry came from)
Usage   : python link_inputs.py      Runtime: a few minutes, < 4 GB."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("TWINFER_PROJECT_ROOT", Path(__file__).resolve().parents[5]))
DATA = ROOT / "final_figure_data/hpsc_data_analysis"
INF, PRE, IN = DATA / "analysis_data/inference", DATA / "preprocessing", DATA / "input_folder"
N_CHUNKS = json.loads((HERE / "inference/settings.json").read_text())["direction_chunks"]
sources = {}


def link(name, source, note=""):
    assert Path(source).exists(), source
    new = IN / (name + ".new")
    os.symlink(Path(source).resolve(), new); os.replace(new, IN / name)
    sources[name] = (str(source), note)


def scode_matrix(folder):
    n = len((folder / "inputs/scode/genes.txt").read_text().split())
    out = folder / "scode/meanA_float32.npy"
    if not out.exists():
        a = pd.read_csv(folder / "scode/meanA.txt", sep="\t", header=None, dtype=np.float32).values
        assert a.shape == (n, n) and np.isfinite(a).all(); np.save(out, a)
    return out


def genie3(dataset, parts):
    out = INF / dataset / "genie3/importance.npz"
    if not out.exists():
        subprocess.run([sys.executable, str(HERE / "inference/run_arboreto.py"), "genie3", "--dataset", dataset, "--combine", str(parts)], check=True)
    return out


def tf_pairs():
    p = pd.read_csv(INF / "tf_stage1_pairs.csv.gz")
    p = p[(p.h0_x > 0) & (p.h0_y > 0)]
    r = pd.concat([pd.read_csv(INF / f"direction/chunk{i:02d}.csv.gz") for i in range(N_CHUNKS)], ignore_index=True)
    assert not r.duplicated(["x", "y"]).any()
    r.to_csv(INF / "direction/direction_all_pairs.csv.gz", index=False)
    cols = [c for c in r.columns if c not in ("h0_x", "h0_y")]
    p = p.merge(r[cols], on=["x", "y"], how="left", validate="1:1")
    assert p.p_dir_fw.notna().any() and p.rho_dag_fw.notna().all(), "TF pairs without a direction test"
    p.to_csv(INF / "tf_pairs_with_direction.csv.gz", index=False)
    print(len(p), "TF pairs |", len(r), "tested pairs in all")
    return INF / "tf_pairs_with_direction.csv.gz"


if __name__ == "__main__":
    # ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--old-all-gene", type=Path)
    # a = ap.parse_args()
    IN.mkdir(parents=True, exist_ok=True)
    link("tf_pairs.csv.gz", tf_pairs())
    link("direction_all_pairs.csv.gz", INF / "direction/direction_all_pairs.csv.gz")
    link("standin_pairs.csv.gz", INF / "standins/standin_pairs.csv.gz")
    link("standin_draws.csv.gz", INF / "standins/draws.csv.gz")
    link("gene_heritability.csv", INF / "gene_heritability.csv")
    link("chip_atlas_tf_gene_edges.tsv", PRE / "chip_atlas_tf_gene_edges.tsv")
    cat = json.loads((HERE.parent / "preprocessing_code/settings.json").read_text())["tf_catalogue"]
    link("Lambert2018_TF_names.txt", cat)
    link("tf_top15_list.csv", INF / "top15/tf_list.csv")
    link("tf_top15_pairs_statistics.csv.gz", INF / "top15/pairs_statistics.csv.gz")
    link("tf_top15_pairs_direction.csv.gz", INF / "top15/pairs_direction.csv.gz")
    link("grnboost2_top_half_heritable_importance.npz", INF / "refit/grnboost2/importance.npz")
    link("genie3_top_half_heritable_importance.npz", genie3("refit", 20))
    scode_matrix(INF / "refit")
    link("scode_top_half_heritable_meanA.txt", INF / "refit/scode/meanA.txt", "seed 0")
    link("scode_top_half_heritable_names.txt", INF / "refit/inputs/scode/genes.txt")
    # all-gene fits (SCODE: seed 0)
    G = INF / "all_genes"
    fits = {"GRNBoost2": (G / "grnboost2/importance.npz", ["grnboost2_all_genes_importance.npz"]),
            "GENIE3": (G / "genie3/importance.npz", ["genie3_all_genes_importance.npz"]),
            "SCODE": (G / "scode/meanA.txt", ["scode_all_genes_meanA.npy", "scode_all_genes_names.txt"])}
    for method, (marker, entries) in fits.items():
        if method == "GRNBoost2": link(entries[0], G / "grnboost2/importance.npz")
        if method == "GENIE3": link(entries[0], genie3("all_genes", 80))
        if method == "SCODE":
            link(entries[0], scode_matrix(G), "seed 0"); link(entries[1], G / "inputs/scode/genes.txt")
    # replaced 2026-12-04 (all new all-gene fits finished): fallback to an earlier run's fit with --old-all-gene
    # for method, (marker, entries) in fits.items():
    #     if marker.exists() or not a.old_all_gene:
    #         if method == "GRNBoost2": link(entries[0], G / "grnboost2/importance.npz")
    #         if method == "GENIE3": link(entries[0], genie3("all_genes", 80))
    #         if method == "SCODE":
    #             link(entries[0], scode_matrix(G), "seed 0"); link(entries[1], G / "inputs/scode/genes.txt")
    #     else:
    #         for name in entries: link(name, (a.old_all_gene / name).resolve(), "EARLIER RUN (new fit not finished)" + (", unseeded" if method == "SCODE" else ""))
    pd.DataFrame([(k, *v) for k, v in sources.items()], columns=["entry", "source", "note"]).to_csv(IN / "sources.csv", index=False)
    print(len(sources), "entries linked in", IN)
