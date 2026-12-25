"""TwINFER scores and BEELINE inputs of the 14-gene figure-1 network (10 replicates x 12,000 clones), with the functions of the synthetic benchmark.

New script. Why: the synthetic benchmark scripts only accept the file names of its own sets (grn_..._rep<k>); this driver feeds them the figure-1 files
(simulation_code/simulate_figure_1_network_12k.py) and writes the same tables, so the BEELINE runner and the metrics can be reused.
Steps (python run_figure_1_network_inference.py [settings.json] <step> [--limit N] [--output_suffix X]):
  check           one simulation file per replicate, 12,000 clones each
  twinfer         run_twinfer.score_one for the schemes t20_all, t1_t20, directed (variance "exact", package defaults)
                  -> <analysis_data>/twinfer_scores/<scheme>/figure_1_network_rep<k>.csv    (all 91 pairs; no cut-off, no top-k)
                  + the TwINFER calls (package, two time points 1 h and 20 h, variance exact): full infer_with_twinfer result of all 91 pairs
                  -> twinfer_scores/full_t1_t20/figure_1_network_rep<k>.csv  and the package's ranked_edge_lists "z_dag" list
                  -> twinfer_scores/calls/figure_1_network_rep<k>.csv: pairs with |z_rho| > 1.96 (q_rho when present), scenario from z_rho / z_rho_s / z_rho_Delta (1.96 each),
                  direction by pair_directions (scenario 2: each direction |z_dag| > 1.96; others: sign of delta when p_delta < 0.05), ranked by |z_dag| of the called direction
  beeline_inputs  build_beeline_inputs.cells_of_scheme for t20_all and t1_t20 -> <beeline_input>/<scheme>/figure_1_network/simrep<k>/
  prepare         check + twinfer + beeline_inputs
The BEELINE methods are then run by beeline/run_beeline.py with beeline_settings_figure_1_network.json (run_beeline_figure_1_network.sbatch).
All steps are resumable (existing outputs are skipped). --limit N: only the first N replicates (test).
"""
# %% Imports
import json
import multiprocessing as mp
import os
import re
import sys
from pathlib import Path

# %% Settings
HERE = Path(__file__).resolve().parent
SYNTHETIC = HERE.parents[1] / "benchmarks" / "synthetic_network" / "analysis_code"
STEPS = ("check", "twinfer", "beeline_inputs", "prepare")
SCHEMES_TWINFER, SCHEMES_BEELINE, T1, T2 = ("t20_all", "t1_t20", "directed"), ("t20_all", "t1_t20"), 1, 20
FILE = re.compile(r"^df_rows_[0-9_]+_ncells_12000_figure_1_network_rep(\d+)_[0-9a-f]+\.csv$")


# %% Functions
def simulation_files(s, limit=None):
    """{replicate: path}: exactly one file per expected replicate (stops on a missing or doubled file)."""
    found, problems = {}, []
    for k in s["replicates"]:
        files = [p for p in sorted((Path(s["simulation_root"]) / f"replicate_{k}").glob("df_*.csv")) if FILE.match(p.name) and int(FILE.match(p.name).group(1)) == k]
        if len(files) != 1:
            problems.append(f"replicate {k}: {len(files)} files")
        else:
            found[k] = files[0]
    if problems:
        sys.exit("check failed: " + "; ".join(problems))
    return dict(list(found.items())[:limit])


def score_calls(job):
    """Full two-time-point TwINFER result and the package's calls (ranked_edge_lists z_dag list) of one replicate."""
    import pandas as pd
    from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer
    from twinfer.utils.ranked_edges import ranked_edge_lists
    from twinfer.simulation.sample_cells import sample_cells_once
    k, path, n_genes, full_file, calls_file = job
    genes = [f"gene_{i + 1}_mRNA" for i in range(n_genes)]
    table = pd.read_csv(path, usecols=["time_step", "replicate", "clone_id"] + genes)
    cells = sample_cells_once(table, [T1, T2], split=(1, 1, 2), seed=101010)                      # every cell measured once
    result = infer_with_twinfer(cells, genes, time_points=[T1, T2], seed=101010, correction="none", variance="exact")
    calls = ranked_edge_lists(result, scores=("z_dag",))["z_dag"]
    for col in ("source", "target"):
        calls[col] = calls[col].str.replace("_mRNA", "", regex=False)
    full_file.parent.mkdir(parents=True, exist_ok=True)
    calls_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(full_file, index=False)
    calls.to_csv(calls_file, index=False)
    return k


def main():
    """Command line entry point: see the module docstring."""
    args = sys.argv[1:]
    settings_file = Path(args.pop(0)) if args and args[0].endswith(".json") else HERE / "analysis_settings.json"
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    step = next((a for a in args if a in STEPS), None)
    if step is None:
        sys.exit(f"usage: python run_figure_1_network_inference.py [settings.json] <{'|'.join(STEPS)}> [--limit N]")
    s = json.load(open(settings_file))
    os.environ["TWINFER_DATA_ROOT"] = s["twinfer_data_root"]                        # read by twinfer.utils.paths when run_twinfer is imported
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    sys.path.insert(0, str(SYNTHETIC))
    import pandas as pd
    import run_twinfer, build_beeline_inputs
    files = simulation_files(s, limit)
    n_genes = pd.read_csv(s["matrix"], header=None).shape[0]
    print(f"check passed: {len(files)} simulation files, {n_genes} genes", flush=True)
    analysis = Path(s["analysis_data"])
    if step in ("twinfer", "prepare"):
        jobs = []
        for k, path in files.items():
            out = {sc: analysis / "twinfer_scores" / sc / f"figure_1_network_rep{k}.csv" for sc in SCHEMES_TWINFER}
            out = {sc: f for sc, f in out.items() if not f.exists()}
            if out:
                jobs.append(("figure_1_network", k, path, n_genes, out, T1, T2))
        print(f"{len(jobs)} replicates to score", flush=True)
        with mp.Pool(min(s["jobs"], max(len(jobs), 1))) as pool:
            for network, k in pool.imap_unordered(run_twinfer.score_one, jobs):
                print("scored", network, k, flush=True)
        jobs = [(k, path, n_genes, analysis / "twinfer_scores" / "full_t1_t20" / f"figure_1_network_rep{k}.csv", analysis / "twinfer_scores" / "calls" / f"figure_1_network_rep{k}.csv")
                for k, path in files.items() if not (analysis / "twinfer_scores" / "calls" / f"figure_1_network_rep{k}.csv").exists()]
        print(f"{len(jobs)} replicates to call", flush=True)
        with mp.Pool(min(s["jobs"], max(len(jobs), 1))) as pool:
            for k in pool.imap_unordered(score_calls, jobs):
                print("called", k, flush=True)
    if step in ("beeline_inputs", "prepare"):
        genes = [f"gene_{i + 1}_mRNA" for i in range(n_genes)]
        for scheme in SCHEMES_BEELINE:
            net_dir = Path(s["beeline_input"]) / scheme / "figure_1_network"
            net_dir.mkdir(parents=True, exist_ok=True)
            build_beeline_inputs.ground_truth(s["matrix"], net_dir / "GroundTruthNetwork.csv")
            for k, path in files.items():
                run_dir = net_dir / f"simrep{k}"
                if (run_dir / "ExpressionData.csv").exists() and (run_dir / "PseudoTime.csv").exists():
                    continue
                table = pd.read_csv(path, usecols=["cell_id", "time_step", "replicate", "clone_id"] + genes)
                table = build_beeline_inputs.cells_of_scheme(table, scheme, T1, T2)
                assert len(table) == 24000, f"{path.name}: {len(table)} cells, expected 24000"
                labels = [f"cell{c}_t{t}" for c, t in zip(table.cell_id, table.time_step)]
                expression = table[genes].T
                expression.columns, expression.index = labels, [f"gene_{i + 1}" for i in range(n_genes)]
                run_dir.mkdir(exist_ok=True)
                expression.to_csv(run_dir / "ExpressionData.csv")
                pd.DataFrame({"PseudoTime1": table.time_step.to_numpy()}, index=labels).to_csv(run_dir / "PseudoTime.csv")
                print("input", scheme, k, flush=True)
    print(f"step {step} finished")


# %% Main
if __name__ == "__main__":
    main()
