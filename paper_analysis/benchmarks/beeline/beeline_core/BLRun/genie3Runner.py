"""Run GENIE3 (arboreto) through BEELINE's runner interface."""
# %% Imports
from pathlib import Path

import pandas as pd

from BLRun.runner import Runner
from BLRun import settings

# %% Settings
_REPO_ROOT       = Path(__file__).resolve().parent.parent
_ARBORETO_SCRIPT = _REPO_ROOT / "Algorithms" / "ARBORETO" / "runArboreto.py"
_ENV_PYTHON      = settings.ARBORETO_PYTHON


# %% Functions
class GENIE3Runner(Runner):
    """Concrete runner for the GENIE3 GRN inference algorithm."""

    def generateInputs(self):
        """Write the expression matrix in the format GENIE3 reads."""

        # Create ExpressionData.csv file in the created input directory
        GENIE3_EXPRESSION_FILE = self.working_dir / "ExpressionData.csv"
        if not GENIE3_EXPRESSION_FILE.exists():
            # input data
            ExpressionData = pd.read_csv(self.input_dir / self.exprData,
                                         header = 0, index_col = 0)

            # Write .csv file — arboreto expects cells as rows, genes as columns
            ExpressionData.T.to_csv(GENIE3_EXPRESSION_FILE,
                                 sep = '\t', header  = True, index = True)

    def run(self):
        """Run GENIE3."""

        cmdToRun = ' '.join(["/usr/bin/time -v -o", f"{self.working_dir}/time.txt",
                            str(_ENV_PYTHON), str(_ARBORETO_SCRIPT), "--algo=GENIE3",
                            f"--inFile={self.working_dir}/ExpressionData.csv",
                            f"--outFile={self.working_dir}/outFile.txt"] + settings.SEED_ARGS)

        self._run_docker(cmdToRun)

    def parseOutput(self):
        """Write the edges of GENIE3 to rankedEdges.csv."""
        workDir = self.working_dir
        outFile = workDir / 'outFile.txt'

        # Quit if output file does not exist
        if not outFile.exists():
            print(str(outFile) + ' does not exist, skipping...')
            return

        # Read output
        OutDF = pd.read_csv(outFile, sep = '\t', header = 0)

        self._write_ranked_edges(OutDF.rename(columns={
            'TF': 'Gene1', 'target': 'Gene2', 'importance': 'EdgeWeight'
        })[['Gene1', 'Gene2', 'EdgeWeight']])
