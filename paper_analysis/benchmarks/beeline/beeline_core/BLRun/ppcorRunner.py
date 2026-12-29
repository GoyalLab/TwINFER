"""Run PPCOR (R package ppcor) through BEELINE's runner interface."""
# %% Imports
from pathlib import Path

import pandas as pd

from BLRun.runner import Runner
from BLRun import settings

# %% Settings
_REPO_ROOT     = Path(__file__).resolve().parent.parent
_PPCOR_SCRIPT  = _REPO_ROOT / "Algorithms" / "PPCOR" / "runPPCOR.R"
_R_LIBS_USER   = settings.R_LIBS_USER


# %% Functions
class PPCORRunner(Runner):
    """Concrete runner for the PPCOR GRN inference algorithm."""

    def generateInputs(self):
        """Write the expression matrix in the format PPCOR reads."""

        # Create ExpressionData.csv file in the created input directory
        PPCOR_EXPRESSION_FILE = self.working_dir / "ExpressionData.csv"
        if not PPCOR_EXPRESSION_FILE.exists():
            ExpressionData = pd.read_csv(self.input_dir / self.exprData,
                                         header = 0, index_col = 0)

            newExpressionData = ExpressionData.copy()

            # Write .csv file
            newExpressionData.to_csv(PPCOR_EXPRESSION_FILE,
                                 sep = ',', header  = True, index = True)

    def run(self):
        """Run PPCOR."""

        inner = ' '.join([f"R_LIBS_USER={_R_LIBS_USER}",
                          "/usr/bin/time -v -o", f"{self.working_dir}/time.txt",
                          "Rscript", str(_PPCOR_SCRIPT),
                          f"{self.working_dir}/ExpressionData.csv", f"{self.working_dir}/outFile.txt"])
        # bash -lc makes the module command available
        cmdToRun = f'bash -lc "module load R/4.2.3 && {inner}"'

        # Run command
        self._run_docker(cmdToRun)

    def parseOutput(self):
        """Write the edges of PPCOR to rankedEdges.csv."""
        workDir = self.working_dir
        outFile = workDir / 'outFile.txt'

        # Quit if output file does not exist
        if not outFile.exists():
            print(str(outFile) + ' does not exist, skipping...')
            return

        # EdgeWeight = partial correlation of every pair, no p-value cutoff
        OutDF = pd.read_csv(outFile, sep = '\t', header = 0)
        OutDF = OutDF.assign(absCorVal = OutDF['corVal'].abs())
        OutDF = OutDF.sort_values('absCorVal', ascending=False)

        self._write_ranked_edges(
            OutDF[['Gene1', 'Gene2']].assign(EdgeWeight=OutDF['corVal'])[['Gene1', 'Gene2', 'EdgeWeight']]
        )
