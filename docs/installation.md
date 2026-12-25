# Installation

Requires Python ≥ 3.12.

```bash
git clone https://github.com/GoyalLab/TwINFER.git
cd TwINFER
conda create -n twinfer python=3.12
conda activate twinfer
pip install -e package/          # installs twinfer and its dependencies
pip install jupyterlab anndata   # only to run the tutorials
```

The example real dataset (`real_data/LSK_d2_d4_d6.h5ad`, 238 MB) is stored with [Git LFS](https://git-lfs.com). If it is only a small text file after cloning, run `git lfs install` once and then `git lfs pull` in the repository.

Check the installation:

```bash
python -c "import twinfer; print(twinfer.__file__)"
```

## Quick start

```python
import pandas as pd
from twinfer.inference.covariance_decomposition_z_scores import infer_with_twinfer
from twinfer.plotting.network_plots import network_from_scenarios, plot_grn
from twinfer.simulation.sample_cells import sample_cells_once

# Simulated twin pairs (12,000 clones, gene 1 activates gene 2): one row per cell and time point (1 and 20 hours after division)
table = pd.read_csv("simulation_example_output_data/A_to_B_12000_clones_1h_20h.csv.gz")
genes = ["gene_1_mRNA", "gene_2_mRNA"]

result_one_time = infer_with_twinfer(table, genes, time_points=[20])          # z_rho, z_rho_s, z_rho_Delta, inference_scenario per gene pair

# Two time points: every cell can be measured only once, so first choose the measured cells of the simulation
measured_cells = sample_cells_once(table, time_points=[1, 20])
result_two_times = infer_with_twinfer(measured_cells, genes, time_points=[1, 20])   # adds the direction (z_dag_xy, z_dag_yx, delta, p_delta)

# Real data: one row per cell with clone_id and normalised expression; clones of any size
# result_real = infer_with_twinfer(cells, genes)                         # or regulators=[...], targets=[...]

# Network: scenario 2 solid, scenarios 3 and 4 dashed (cell-state heterogeneity); use result_two_times to draw the direction
plot_kwargs, edges = network_from_scenarios(result_one_time)
plot_grn(**plot_kwargs)
```

For count data, normalise before calling (for example log1p of counts per 10,000).
