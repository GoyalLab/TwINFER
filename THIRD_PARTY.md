# Third-party code and data

## Code included in this repository

| Software | Where | Version | Licence |
|---|---|---|---|
| [BEELINE](https://github.com/Murali-group/Beeline) | `paper_analysis/benchmarks/beeline/beeline_core/` | commit 37464085, adapted | GPL-3.0 (`beeline_core/LICENSE`) |
| [SCODE](https://github.com/hmatsu1226/SCODE) | `beeline_core/Algorithms/SCODE/` | commit d481cd8, unchanged | MIT, copyright 2016 Hirotaka Matsumoto (`beeline_core/Algorithms/SCODE/LICENSE`) |
| [scSGL](https://github.com/Single-Cell-Graph-Learning/scSGL) | `beeline_core/Algorithms/SCSGL/scSGL/` | commit 7fb2a01 | GPL-3.0 |
| [CellTag clone calling](https://github.com/morris-lab/CellTag-multi-2023) (Morris lab; Jindal et al., Nature Biotechnology 2024, 42:946-959, [doi:10.1038/s41587-023-01931-4](https://doi.org/10.1038/s41587-023-01931-4)) | `paper_analysis/real_data_analysis_and_melanoma/preprocessing_code/mouse_LSK_CellTag/celltag_authors_clone_functions.py` | version not recorded; five functions kept, plotting option removed | none stated in the authors' repository |

The files keep the terms of their authors. Our changes to BEELINE are listed in `paper_analysis/benchmarks/beeline/README.md`.

## Software used by the main benchmark, installed separately

| Method | Software | Version | Licence |
|---|---|---|---|
| GENIE3, GRNBoost2 | [arboreto](https://github.com/aertslab/arboreto) | 0.1.6 | BSD-3-Clause |
| GENIE3 (jitter) | arboreto's GENIE3 settings with [scikit-learn](https://scikit-learn.org) | 1.7.2 | BSD-3-Clause |
| PIDC | [NetworkInference.jl](https://github.com/Tchanders/NetworkInference.jl) | 0.1.0 | MIT |
| PPCOR | [ppcor](https://cran.r-project.org/package=ppcor) | 1.1 | GPL-2 |

The environment files are in `paper_analysis/benchmarks/beeline/environments/`.

## Networks of the real-network benchmark

| Network | Source |
|---|---|
| mCAD, VSC, HSC, GSD | Boolean rules and initial conditions of [BoolODE](https://github.com/Murali-group/BoolODE), commit ba8884a, GPL-3.0 |
| B cell activation | Singh, Medina and Pongubala, PNAS 2005, 102(14):4949-4953, Fig. 3, [doi:10.1073/pnas.0500480102](https://doi.org/10.1073/pnas.0500480102) |
| EMT | Ramirez, Kessler, Lu and Levine, npj Systems Biology and Applications 2025, 11:126, [doi:10.1038/s41540-025-00597-9](https://doi.org/10.1038/s41540-025-00597-9) |
| Pluripotent | Keshet and Benvenisty, Cell Reports 2026, 45(4):117124, [doi:10.1016/j.celrep.2026.117124](https://doi.org/10.1016/j.celrep.2026.117124) |

`make_rule_files.py` in `paper_analysis/benchmarks/real_network/simulation_code/` builds the rule files from them. BoolODE's simulator is not used.

## Data

ChIP-Atlas target genes and experiment list: see the README of each figure for the files and dates.
