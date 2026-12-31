"""Two-state replicates scored like the drift replicates: z_rho, z_rho_Delta, z_rho_dag and the persistence-adjusted twin cross-correlation z (z_L columns) (extended figure: drift_simulation).

Figure   : extended_figures / drift_simulation (the heterogeneity_vs_regulation two-state scenarios next to the drift replicates).
Data     : heterogeneity_vs_regulation two-state systems: per replicate 6,000 random clones of <network>_low_k_on and 6,000 of <network>_high_k_on
           (two_state_settings.json); sisters of a clone are kept, the high-k_on clone ids are shifted so they stay unique.
Method   : exactly drift_simulation_analysis.score() (imported: same package z-scores at t1 = 1 h / t2 = 20 h, same 1:1:2 clone split, same
           heritability rule, same 10,000 re-pairing shuffles); only the table of the replicate is built here.
Output   : final_figure_data/extended_figures/drift_simulation/analysis_data/z_scores_two_states_<network>.csv (columns of z_scores_drift_<network>.csv)
Usage    : python3 two_state_zL_analysis.py <network index 0 | 1> [number of replicates]   (SLURM: run_two_state_zL_analysis.sbatch, array 0-1)
"""
import io
import os
import re
import sys
import tarfile
import time

import numpy as np
import pandas as pd

import drift_simulation_analysis as D

HERE = os.path.dirname(os.path.abspath(__file__))
T = D.read_settings(os.path.join(HERE, "two_state_settings.json"), ["simulation_dir"])
HIGH_ID_SHIFT = 10_000_000


def replicates(path, n_replicates):
    """Yield (replicate number, table with the two scored time steps) from one archive in one sequential pass."""
    t1, t2 = D.S["time_points"]
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            match = re.search(r"replicate_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) >= n_replicates:
                continue
            table = pd.read_csv(io.BytesIO(tar.extractfile(member).read()), usecols=[c for c in D.COLUMNS if c != "state"])
            yield int(match.group(1)), table[table["time_step"].isin([t1, t2])]


def main(index, n_replicates=None):
    """Score the replicates of two-state network number ``index`` and save z_scores_two_states_<network>.csv."""
    n_replicates = int(n_replicates or D.S["replicates"])
    network = T["networks"][index]
    name = f"two_states_{network}"
    low = replicates(os.path.join(T["simulation_dir"], f"{network}_low_k_on.tar.gz"), n_replicates)
    high = replicates(os.path.join(T["simulation_dir"], f"{network}_high_k_on.tar.gz"), n_replicates)
    rows, t0 = [], time.time()
    for (sys_low, t_low), (sys_high, t_high) in zip(low, high):
        assert sys_low == sys_high, f"archives out of step: {sys_low} vs {sys_high}"
        replicate = sys_low
        rng = np.random.RandomState(T["pick_seed"] + replicate)
        n = T["clones_per_state"]
        ids_low, ids_high = np.sort(t_low.clone_id.unique()), np.sort(t_high.clone_id.unique())
        pick_low, pick_high = rng.choice(ids_low, n, replace=False), rng.choice(ids_high, n, replace=False)
        part_low = t_low[t_low.clone_id.isin(pick_low)].assign(state="low")
        part_high = t_high[t_high.clone_id.isin(pick_high)].assign(state="high", clone_id=lambda d: d.clone_id + HIGH_ID_SHIFT)
        table = pd.concat([part_low, part_high], ignore_index=True)
        assert table.clone_id.nunique() == 2 * n
        row = D.score(name, replicate, table)
        rows.append(row)
        print(f"[{time.time() - t0:.0f}s] {name} replicate {replicate}: z_rho_t2 {row['z_rho_t2']:.2f}, z_rho_dag_xy {row['z_rho_dag_xy']:.2f}, "
              f"z_L_xy shuffle {row['z_L_xy_shuffle']:.2f}, z_L_yx shuffle {row['z_L_yx_shuffle']:.2f}", flush=True)
    assert len(rows) == n_replicates, f"{name}: {len(rows)} replicates scored, {n_replicates} wanted"
    out = os.path.join(D.OUT, f"z_scores_two_states_{network}.csv" if n_replicates == D.S["replicates"] else f"test_z_scores_two_states_{network}_{n_replicates}.csv")
    pd.DataFrame(rows).sort_values("replicate").to_csv(out, index=False)
    print("written", out)


if __name__ == "__main__":
    main(int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0)), sys.argv[2] if len(sys.argv) > 2 else None)
