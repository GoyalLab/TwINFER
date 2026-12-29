"""Runner of GENIE3 (jitter): GENIE3 on counts with a very small random number added, which breaks the ties between equal counts.

Not part of BEELINE. The random forest is the one of arboreto's GENIE3 (see Algorithms/ARBORETO/runGENIE3Jitter.py).
"""
# %% Imports
import re
from pathlib import Path

import pandas as pd

from BLRun import settings
from BLRun.runner import Runner

# %% Settings
SCRIPT = Path(__file__).resolve().parents[1] / "Algorithms" / "ARBORETO" / "runGENIE3Jitter.py"


# %% Functions
class GENIE3JitterRunner(Runner):
    """GENIE3 on counts + uniform(low, high)."""

    def generateInputs(self):
        """Nothing to prepare: the script reads the expression table of the run."""

    def run(self):
        """Fit one forest per gene. The jitter of a run is seeded with seed + replicate number, so every replicate gets its own."""
        replicate = int(re.search(r"\d+$", self.input_dir.name).group())
        seed = 0 if settings.SEED is None else int(settings.SEED)
        low, high = self.params["jitter"]
        self._run_docker(f"/usr/bin/time -v -o {self.working_dir}/time.txt {settings.ARBORETO_PYTHON} {SCRIPT} {self.input_dir / self.exprData} "
                         f"{self.working_dir}/edges.tsv --low {low} --high {high} --trees {self.params['trees']} --seed {seed} --jitter_seed {seed + replicate}")

    def parseOutput(self):
        """Write the edges, highest importance first."""
        self._write_ranked_edges(pd.read_csv(self.working_dir / "edges.tsv", sep="\t"))
