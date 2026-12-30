"""Write the inputs of the other methods (BEELINE format) from the real-network simulations.

Each simulation gives two datasets of mRNA counts, with the cells TwINFER is scored on (see run_twinfer.py):
  same_time         both sisters of all clones at 20 h; PseudoTime = 20 for every cell
  two_time_points   3,000 twin pairs at 1 h, 3,000 twin pairs at 20 h and 6,000 cross clones (sister 1 at 1 h, sister 2 at 20 h);
                    PseudoTime = time of measurement

Input     <simulation_folder>/<net>/<net>_replicate<k>_div<T>_twins.csv and the rule files <input_folder>/rules/<net>_rules.txt
Output    <output_root>/<design>/<net>/GroundTruthNetwork.csv    signed edges without self-loops
          <output_root>/<design>/<net>/replicate<k>/{ExpressionData.csv,PseudoTime.csv}
Example   source env.sh; python3 build_beeline_inputs.py mCAD --replicates 0-9
"""
# %% Imports
import argparse
import importlib.util
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from twinfer.utils.paths import get_data_root

# %% Settings
HERE = Path(__file__).resolve().parent
ROOT = get_data_root().parent
FIGURE = ROOT / "final_figure_data" / "benchmarks" / "real_network"
SIM = FIGURE / "simulation_data" / "real_networks"
OUT = FIGURE / "simulation_data" / "beeline_input" / "real_networks"
SEED, T1, T2 = 101010, 1, 20
DIVISION = {"EMT": 600}                      # hours of burn-in before the division; every other network 200 h

# rule reader of the simulator
_spec = importlib.util.spec_from_file_location("real_simulator_ssa", HERE.parent / "simulation_code" / "simulate_real_networks.py")
_ssa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ssa)


# %% Functions
def read_times(path, times, n_genes):
    """Rows of the given time steps, mRNA and protein columns only (the files are large, so awk selects first)."""
    header = open(path).readline().strip().split(",")
    id_cols = [c for c in ("cell_id", "time_step", "clone_id", "replicate") if c in header]
    keep = id_cols + [c for g in range(n_genes) for c in (f"gene_{g + 1}_mRNA", f"gene_{g + 1}_protein")]
    fields = ",".join(f"${header.index(c) + 1}" for c in keep)
    condition = " || ".join(f"$2=={t}" for t in times)
    out = subprocess.run(
        ["awk", "-F,", "-v", "OFS=,", f"NR>1 && ({condition}) {{print {fields}}}", str(path)], capture_output=True, text=True, check=True
    ).stdout
    return pd.read_csv(io.StringIO(out), header=None, names=keep)


def write_run(rows, names, labels, pseudotime, run_dir):
    """ExpressionData.csv (genes x cells) and PseudoTime.csv of one BEELINE run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    expr = rows[names].T
    expr.columns = labels
    expr.index.name = None
    expr.to_csv(run_dir / "ExpressionData.csv")
    pd.DataFrame({"PseudoTime1": pseudotime}, index=labels).to_csv(run_dir / "PseudoTime.csv")


def build(net, replicate, division, n_clones, output_root, sim_root=SIM):
    """Write the two datasets and the ground truth of one network and replicate."""
    genes, _, edges = _ssa.load_rules(_ssa.RULES / f"{net}_rules.txt")
    n = len(genes)
    names = [f"gene_{i + 1}" for i in range(n)]
    for design in ("same_time", "two_time_points"):
        gt = output_root / design / net / "GroundTruthNetwork.csv"
        if not gt.exists():
            gt.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([(names[a], names[b], s) for a, b, s in edges if a != b], columns=["Gene1", "Gene2", "Type"]).to_csv(gt, index=False)
    d = read_times(sim_root / net / f"{net}_replicate{replicate}_div{division}_twins.csv", (T1, T2), n)
    d = d.rename(columns={f"gene_{i + 1}_mRNA": names[i] for i in range(n)})[["cell_id", "time_step", "replicate", "clone_id"] + names]
    ids = np.random.default_rng(SEED).permutation(d.clone_id.unique())[:n_clones]
    s = d[d.clone_id.isin(ids)]
    same = s[s.time_step == T2]
    assert len(same) == 2 * n_clones, (len(same), n_clones)
    write_run(same, names, [f"cell{c}_t{T2}" for c in same.cell_id], same.time_step.to_numpy(), output_root / "same_time" / net / f"replicate{replicate}")
    q = n_clones // 4
    c1, c2, ca = ids[:q], ids[q:2 * q], ids[2 * q:]
    rows = pd.concat(
        [
            s[s.clone_id.isin(c1) & (s.time_step == T1)],
            s[s.clone_id.isin(c2) & (s.time_step == T2)],
            s[s.clone_id.isin(ca) & (s.replicate == 1) & (s.time_step == T1)],
            s[s.clone_id.isin(ca) & (s.replicate == 2) & (s.time_step == T2)],
        ],
        ignore_index=True,
    )
    assert len(rows) == 2 * n_clones, (len(rows), n_clones)
    write_run(
        rows,
        names,
        [f"cell{c}_t{t}" for c, t in zip(rows.cell_id, rows.time_step)],
        rows.time_step.to_numpy(),
        output_root / "two_time_points" / net / f"replicate{replicate}",
    )


# %% Main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("net", choices=_ssa.NETWORKS)
    ap.add_argument("--replicates", default="0-9", help="replicate or range, e.g. 3 or 0-9")
    ap.add_argument("--division", type=int, default=None, help="burn-in hours before the division (default 200, EMT 600)")
    ap.add_argument("--n_clones", type=int, default=12000)
    ap.add_argument("--output_root", default=str(OUT))
    ap.add_argument("--simulation_folder", default=str(SIM))
    a = ap.parse_args()
    division = a.division or DIVISION.get(a.net, 200)
    lo, hi = (int(x) for x in a.replicates.split("-")) if "-" in a.replicates else (int(a.replicates), int(a.replicates))
    for replicate in range(lo, hi + 1):
        if not (Path(a.simulation_folder) / a.net / f"{a.net}_replicate{replicate}_metadata.json").exists():
            print(a.net, "replicate", replicate, "not finished, skipped")
            continue
        build(a.net, replicate, division, a.n_clones, Path(a.output_root), Path(a.simulation_folder))
        print(a.net, "replicate", replicate, "built", flush=True)
