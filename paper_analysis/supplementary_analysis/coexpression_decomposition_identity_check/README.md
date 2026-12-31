# supplementary_analysis / coexpression_decomposition_identity_check

The co-expression of two genes should equal its shared and unshared parts put together:

    rho = rho_s + rho_Delta * sqrt((1 - h_x) (1 - h_y))

`check_coexpression_decomposition_identity.py` summarises the difference between the two sides over the gene pairs of 15 real datasets, for each dataset and pooled. The difference is given in units of rho and in standard errors of rho. An estimate of h can be below 0, so the table has the result with h set to at least 0 (`*_floored`) and with h as estimated (`*_unfloored`).

```bash
source env.sh                                   # from the repository root
python3 paper_analysis/supplementary_analysis/coexpression_decomposition_identity_check/analysis_code/check_coexpression_decomposition_identity.py
```

Input: values per gene pair in `$TWINFER_PROJECT_ROOT/analysis_data/coexpression_decomposition_identity_check/`.
Output: `$TWINFER_PROJECT_ROOT/final_figure_data/supplementary_analysis/coexpression_decomposition_identity_check/analysis_data/coexpression_decomposition_identity_check.csv`.
