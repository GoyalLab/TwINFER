"""Motifs, genes and table columns of identifying_motifs (imported by score_motifs.py, not run on its own)."""
# %% Settings
GENES = ["gene_1_mRNA", "gene_2_mRNA", "gene_3_mRNA"]
COLUMNS = ["time_step", "clone_id", "replicate"] + GENES
# regulator -> target: fan_out 1->2, 1->3 | feed_forward 1->2, 1->3, 2->3 | mutual_regulation 1->2, 1->3, 2->3, 3->2
MOTIFS = ["fan_out", "feed_forward", "mutual_regulation"]
