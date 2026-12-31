# TwINFER

TwINFER leverages information from recently divided sister cells, or *"twins"*, to distinguish between correlations arising from regulation and correlations from non-regulatory sources such as cell-state heterogeneity. Twin cells, immediately after division, belong to essentially the same state and the initial difference in the gene expression levels between them is minimal. Further, a cell approximates its twin cell's state and gene expression levels immediately after division. These two properties of twin cells enable TwINFER to *account for cell-state heterogeneity* and *infer causal relations*.

The same statistics work for lineage-tracing data with clones of two or more cells. Clones with a single cell are left out by default.

::::{grid} 1 2 3 3
:gutter: 2

:::{grid-item-card} Installation
:link: installation
:link-type: doc

Install the `twinfer` package.
:::

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc

Simulated twins, real lineage-tracing data and 10x input.
:::

:::{grid-item-card} API
:link: api
:link-type: doc

The functions used in the tutorials.
:::
::::

## How it works

For a pair of genes X and Y measured in N twin pairs, TwINFER splits the expression correlation into a part shared by twins and a part that differs between twins, and reports three analytic z-scores:

| z-score | measures |
|---|---|
| `z_rho` | the correlation of X and Y over all cells (Spearman) |
| `z_rho_s` | the twin-shared part: X in one sister against Y in the other sister |
| `z_rho_Delta` | the correlation of the twin differences of X and Y |

For a more detailed description and derivation of these scores, please read [`coexpression_decomposition_derivation.ipynb`](/coexpression_decomposition_derivation.ipynb).

Each gene pair is then assigned an inference scenario:

| scenario | z_rho | z_rho_s | z_rho_Delta |
|---|---|---|---|
| 1 no regulation or cell heterogeneity identified | not significant | | |
| 2 regulation | significant | not significant | |
| 3 regulation + heterogeneity | significant | significant | significant |
| 4 heterogeneity | significant | significant | not significant |

The z-scores are tested in this order: `z_rho`, then `z_rho_s`, then `z_rho_Delta`. By default (`correction="bh"`), all three are corrected for testing many gene pairs with the Benjamini-Hochberg method: `z_rho` over all pairs, `z_rho_s` and `z_rho_Delta` each over the pairs whose `z_rho` is significant. Significant means q ≤ 0.05. With `correction="none"`, significant means \|z\| > 1.96 for each z-score. Both cutoffs can be changed.

When twins are measured at two time points, the twin cross-correlation between twins (X in one sister earlier against Y in the other sister later, and the reverse) gives the direction of regulation.

## Citation

If you use TwINFER, please cite the preprint: bioRxiv [10.64898/2026.02.22.707230](https://doi.org/10.64898/2026.02.22.707230).

```{toctree}
:hidden:
:maxdepth: 2

installation
coexpression_decomposition_derivation
tutorials/index
Repository <https://github.com/GoyalLab/TwINFER>
api
```
