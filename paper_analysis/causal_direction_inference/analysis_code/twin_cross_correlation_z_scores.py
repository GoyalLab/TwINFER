"""Scenarios and reader of the simulated systems of causal_direction_inference (imported by the analysis scripts, not run on its own).

Input  : simulation_data/merged_12k/<scenario>.tar.gz, members <scenario>/system_<p>.csv: one system of 12,000 clones each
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
# no link; A -> B; A -| B; A -| B and B -| A; A -| B and B -> A; A -> B and B -> A
SCENARIOS = ["A_B", "A_to_B", "A_rep_B", "A_and_B_both_repress", "A_rep_B_B_to_A", "A_and_B"]
MERGED_FOLDER = "merged_12k"


# %% Functions
def load_merged_systems(job):
    """(simulation dir, scenario, wanted systems p, time points) -> (scenario, {p: table}), table = COLUMNS at the time points, rows in file order.
    One sequential pass over the archive (gzip has no random access); it stops after the last wanted member."""
    sim_dir, scenario, wanted, time_points = job
    path = os.path.join(sim_dir, MERGED_FOLDER, f"{scenario}.tar.gz")
    systems = {}
    with tarfile.open(path, "r|gz") as tar:                      # stream mode: members in order, nothing extracted to disk
        for member in tar:
            match = re.search(r"system_(\d+)\.csv$", member.name)
            if match is None or int(match.group(1)) not in wanted:
                continue
            raw = io.BytesIO(tar.extractfile(member).read())       # a stream member is not seekable: read it (~46 MB) into memory first
            table = pd.read_csv(raw, usecols=COLUMNS)
            systems[int(match.group(1))] = table[table["time_step"].isin(time_points)].reset_index(drop=True)
            if len(systems) == len(wanted):
                break
    missing = sorted(set(wanted) - set(systems))
    if missing:
        raise FileNotFoundError(f"{path}: systems {missing[:5]}{' ...' if len(missing) > 5 else ''} not in the archive")
    return scenario, systems
