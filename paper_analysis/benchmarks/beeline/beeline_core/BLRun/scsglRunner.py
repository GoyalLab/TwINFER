"""Run scSGL through BEELINE's runner interface."""
# %% Imports
from pathlib import Path

import pandas as pd

from BLRun.runner import Runner
from BLRun import settings

# %% Settings
_REPO_ROOT      = Path(__file__).resolve().parent.parent
_SCSGL_DIR      = _REPO_ROOT / "Algorithms" / "SCSGL"
_SCSGL_SCRIPT   = _SCSGL_DIR / "run_scSGL.py"
# R_HOME and PATH are set explicitly so that rpy2 finds the R of this environment
_ENV_PREFIX     = settings.SCSGL_ENV
_ENV_PYTHON     = _ENV_PREFIX / "bin" / "python"
_ENV_R_HOME     = _ENV_PREFIX / "lib" / "R"


# %% Functions
class SCSGLRunner(Runner):
    """Concrete runner for the scSGL GRN inference algorithm."""

    def generateInputs(self):
        """Write the expression matrix in the format scSGL reads."""

        # Create ExpressionData.csv file in the created input directory
        SCSGL_EXPRESSION_FILE = self.working_dir / "ExpressionData.csv"
        if not SCSGL_EXPRESSION_FILE.exists():
            # input data
            ExpressionData = pd.read_csv(self.input_dir / self.exprData,
                                         header = 0, index_col = 0)

            # Write gene expression data in SCSGL folder
            ExpressionData.to_csv(SCSGL_EXPRESSION_FILE,
                                 sep = ',', header  = True)

        SCSGL_GROUND_TRUTH_FILE = self.working_dir / "GroundTruthNetwork.csv"
        if not SCSGL_GROUND_TRUTH_FILE.exists():
            groundTruthNetworkData = pd.read_csv(self.ground_truth_file,
                                         header = 0, index_col = 0)

            # Write reference network data in SCSGL folder
            groundTruthNetworkData.to_csv(SCSGL_GROUND_TRUTH_FILE,
                                 sep = ',', header  = True)

    def run(self):
        """Run SCSGL."""

        pos_density = str(self.params['pos_density'])
        neg_density = str(self.params['neg_density'])
        assoc = str(self.params['assoc'])

        cmdToRun = ' '.join([f"cd {_SCSGL_DIR} &&",
                            f"R_HOME={_ENV_R_HOME}",
                            f"PATH={_ENV_PREFIX}/bin:$PATH",
                            "/usr/bin/time -v -o", f"{self.working_dir}/time.txt",
                            str(_ENV_PYTHON), str(_SCSGL_SCRIPT),
                            f"--expression_file={self.working_dir}/ExpressionData.csv",
                            f"--ground_truth_net_file={self.working_dir}/GroundTruthNetwork.csv",
                            f"--out_file={self.working_dir}/outFile.txt",
                            '--pos_density='+pos_density, '--neg_density='+neg_density, '--assoc='+assoc]
                            + ([f'--seed={settings.SEED}'] if settings.SEED is not None else []))

        self._run_docker(cmdToRun)

    def parseOutput(self):
        """Write the edges of SCSGL to rankedEdges.csv."""
        workDir = self.working_dir
        outFile = workDir / 'outFile.txt'

        # Quit if output file does not exist
        if not outFile.exists():
            print(str(outFile) + ' does not exist, skipping...')
            return

        # Read output file
        OutDF = pd.read_csv(outFile, sep = '\t', header = 0)

        OutDF.sort_values(by="EdgeWeight", ascending=False, inplace=True)

        self._write_ranked_edges(OutDF[['Gene1', 'Gene2', 'EdgeWeight']])
