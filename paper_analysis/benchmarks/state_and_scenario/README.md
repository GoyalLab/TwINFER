# benchmarks / state_and_scenario

Classifies the stable states and the TwINFER scenarios of the benchmark networks (inputs of the benchmark panels).

## Code

| Script | Does |
|---|---|
| `analysis_code/classify_pair_motifs.py` | Network motif and true scenario group of every gene pair of the real or synthetic networks, for the correlated non-edge analysis (`benchmarks/analysis_code/nonedge_correlated_pairs.py` reads its pair groups). |
| `analysis_code/classify_states_and_scenarios.py` | Gene states (bimodal / shoulder / unimodal) and TwINFER inference scenarios of every gene pair, for the synthetic and the real benchmark networks. |
| `analysis_code/states_common.py` | Shared helpers: protein at 20 h of the 6,000-clone (12,000-cell) design, and the bimodality call of one gene. |
