# twinfer.plotting

| Module | Contents |
|---|---|
| `network_plots.py` | `plot_grn` draws a signed, weighted, directed network (`matrix[i, j]` = effect of node i on node j; positive = arrow, negative = bar; reciprocal edges curved). Per-edge line styles (`edge_styles`) and edges without direction (`undirected_edges`) are optional. `network_from_scenarios` turns the output of `infer_with_twinfer` into the inputs of `plot_grn`: scenario 2 solid, scenarios 3 and 4 dashed (cell-state heterogeneity), scenario 4 without direction, direction from the twin cross-correlation when two time points were scored (`pair_directions`: both directions possible in scenario 2), colour = `z_rho_dag` of the drawn direction. `edge_signs` sets arrow or bar apart from the colour. |
| `assets/fonts/` | Optional, not in the repository (Arial is not free to redistribute): put your own `Arial.ttf`, `Arial Bold.ttf` and `Arial Italic.ttf` here if Arial is not installed. The figure scripts use them; without them the text is drawn in another font. |

Example:

```python
from twinfer.plotting.network_plots import network_from_scenarios, plot_grn

plot_kwargs, edges = network_from_scenarios(result)     # result of infer_with_twinfer
fig, ax = plot_grn(**plot_kwargs)
```
