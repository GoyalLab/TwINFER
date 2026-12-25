"""Folders and the example data used by the tests."""
import functools
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PAPER_ANALYSIS = REPO / "paper_analysis"
INPUTS = REPO / "simulation_example_input_data"
GENES = ["gene_1_mRNA", "gene_2_mRNA"]


@functools.lru_cache(maxsize=None)
def _read_example():
    return pd.read_csv(REPO / "simulation_example_output_data" / "A_to_B_12000_clones_1h_20h.csv.gz")


def example_twins():
    """The example simulation of the repository: gene 1 activates gene 2, 12,000 twin pairs at 1 and 20 hours."""
    return _read_example().copy()
