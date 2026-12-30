# PEtracer (mouse embryos, E7.5-E10.0): the authors' files

**Raw data**: Zenodo record 23088914, files `E<day>-R<replicate>.h5td` (counts, embedding and lineage tree per embryo). Figure 4 uses E9.5 (R1-R3 together).
No preprocessing: the files are used as published. `chunk_dl.sh` downloads a file in resumable byte ranges; `assemble_verify.sh` joins the parts and checks
size and md5 against Zenodo.

Twins are **sister pairs** of the dated lineage tree: two cells that are the only two children of one node, with the node dated E8.5 or later (at most 1 day
before collection). The two cells can have different cell types. The mouse embryo recorded with DNA Typewriter uses the same rule. The pairs are selected in
`../../analysis_code/transcriptomic_distance_analysis/distance_of_clonal_and_random_pairs.py`. The dates are estimates of the original authors, based on the
number of edits. The `clone` column of the files is a whole tree and is not used.
