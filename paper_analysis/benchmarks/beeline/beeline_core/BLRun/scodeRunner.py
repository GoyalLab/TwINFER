"""Runner of SCODE. It calls the authors' own scripts, SCODE.R and averageA.R (see Algorithms/SCODE/README.md).

Changed from BEELINE: no Docker, a random seed for every repeat, and the direction of the edges. In SCODE's matrix A, A[i, j] is the effect of
gene j on gene i, so the regulator is the column and the target is the row.
"""
# %% Imports
import numpy as np
import pandas as pd

from BLRun import settings
from BLRun.runner import Runner


# %% Functions
class SCODERunner(Runner):
    """SCODE: linear differential equations along the measurement time."""

    def generateInputs(self):
        """Write the expression table and the time of every cell, both without a header."""
        expression = pd.read_csv(self.input_dir / self.exprData, index_col=0)
        time = pd.read_csv(self.input_dir / self.pseudoTimeData, index_col=0)
        if time.shape[1] != 1:
            raise ValueError("SCODE is run on one time axis")
        expression[time.index].to_csv(self.working_dir / "expression.tsv", sep="\t", header=False, index=False)
        time.to_csv(self.working_dir / "time.tsv", sep="\t", header=False)
        self.genes = list(expression.index)
        self.n_cells = expression.shape[1]

    def run(self):
        """Run SCODE nRep times and average the matrices with the authors' script."""
        work, repeats = self.working_dir, int(self.params["nRep"])
        numbers = f"{len(self.genes)} {self.params['z']} {self.n_cells} {self.params['nIter']}"
        commands = [f"cd {settings.SCODE_DIR}"]
        for r in range(1, repeats + 1):
            seed = "" if settings.SEED is None else f"set.seed({int(settings.SEED) + r}); "
            commands.append(f"Rscript -e \"{seed}source('SCODE.R')\" {work}/expression.tsv {work}/time.tsv {work}/out_{r} {numbers}")
        commands.append(f"Rscript averageA.R {work} {repeats}")
        (work / "run.sh").write_text("set -e\n" + "\n".join(commands) + "\n")
        self._run_docker(f"R_LIBS_USER={settings.R_LIBS_USER} /usr/bin/time -v -o {work}/time.txt bash {work}/run.sh")

    def parseOutput(self):
        """Write every ordered pair with the size of its weight."""
        matrix = pd.read_csv(self.working_dir / "meanA.txt", sep="\t", header=None).values
        target, regulator = np.unravel_index(np.argsort(-np.abs(matrix), axis=None, kind="stable"), matrix.shape)
        self._write_ranked_edges(pd.DataFrame({"Gene1": [self.genes[j] for j in regulator], "Gene2": [self.genes[i] for i in target],
                                               "EdgeWeight": np.abs(matrix[target, regulator])}))
