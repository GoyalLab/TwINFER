# supplementary_analysis / network_properties

TwINFER and the other methods on synthetic networks that differ in one property. Every method ranks the ordered gene pairs of the data with two time points (1 h and 20 h); self-regulation is not scored.

| Figure | Networks |
|---|---|
| `density_*` | six-gene random networks with 5, 9 or 13 activating edges, 3 networks per group |
| `cycle_length_*` | single activating cycles of 3 to 6 genes, 1 network per group |
| `autoregulation_*` | cycle and chain networks of 6 and 10 genes, without or with self-regulation of half of the genes, 24 networks per group |

Each network was simulated 10 times. `*_auprc_x` is AUPRC × base rate and `*_topk_f1` is top-k F1. Error bars are standard deviations across networks, or across the 10 simulations for the cycles. The dashed line is a random ranking.

```bash
source env.sh                                   # from the repository root
python3 paper_analysis/supplementary_analysis/network_properties/plot_code/plot_network_properties.py
```

Input: `$TWINFER_PROJECT_ROOT/final_figure_data/benchmarks/synthetic_network/plot_data/replicates_directed.csv`, written by `paper_analysis/benchmarks/`.
