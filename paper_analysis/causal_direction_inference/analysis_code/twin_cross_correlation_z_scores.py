"""Scenarios and reader of the simulated replicates of causal_direction_inference (imported by the analysis scripts, not run on its own).

Input  : simulation_data/<scenario>.tar.gz, members <scenario>/replicate_<p>.csv: one replicate of 12,000 clones each
         (columns time_step, clone_id, replicate = 1 / 2 for the two sisters, gene_1_mRNA, gene_2_mRNA)
"""
# %% Imports
import io
import os
import re
import tarfile

import pandas as pd

# %% Settings
GENES = ["gene_1_mRNA", "gene_2_mRNA"]
COLUMNS = ["time_step", "clone_id", "replicate"] + GENES
# no link; X -> Y; X -| Y; X -| Y and Y -| X; X -| Y and Y -> X; X -> Y and Y -> X
SCENARIOS = ["X_Y", "X_to_Y", "X_rep_Y", "X_and_Y_both_repress", "X_rep_Y_Y_to_X", "X_and_Y"]


# %% Functions
def load_replicates(job):
    """(simulation dir, scenario, wanted replicates p, time points) -> (scenario, {p: table}), table = COLUMNS at the time points, rows in file order.
    One sequential pass over the archive (gzip has no random access); it stops after the last wanted member."""
    sim_dir, scenario, wanted, time_points = job
    path = os.path.join(sim_dir, f"{scenario}.tar.gz")
    replicates = {}
    with tarfile.open(path, "r|gz") as tar:                      # stream mode: members in order, nothing extracted to disk
        for member in tar:
            match = re.search(r"replicate_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) not in wanted:
                continue
            raw = io.BytesIO(tar.extractfile(member).read())       # a stream member is not seekable: read it (~46 MB) into memory first
            table = pd.read_csv(raw, usecols=COLUMNS)
            replicates[int(match.group(1))] = table[table["time_step"].isin(time_points)].reset_index(drop=True)
            if len(replicates) == len(wanted):
                break
    missing = sorted(set(wanted) - set(replicates))
    if missing:
        raise FileNotFoundError(f"{path}: replicates {missing[:5]}{' ...' if len(missing) > 5 else ''} not in the archive")
    return scenario, replicates
