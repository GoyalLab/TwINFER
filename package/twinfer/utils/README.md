# twinfer.utils

| Module | Contents |
|---|---|
| `paths.py` | Repository and project folders: `get_repo_root()` (this repository), `get_data_root()` (the analysis-data folder: `TWINFER_DATA_ROOT` if set, otherwise `analysis_data/` two levels above the repository). The project folder of the figure scripts is the parent of this folder. |
| `ranked_edges.py` | `ranked_edge_lists` ranks the gene pairs of an `infer_with_twinfer` result by \|z_rho_s\| (shared state) and by \|z_rho_Delta\| (regulation), among the pairs whose z_rho is significant; one table per score with a `rank` column. With two time points it adds a list ranked by the cross-time correlation (`z_dag`, one row per direction of `pair_directions`: in scenario 2 each direction on its own, in scenario 3 by `delta` / `p_delta`). |
