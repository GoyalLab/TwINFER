# LEAP (Specht & Li 2017), CRAN source 0.2, called as in its vignette: genes x cells ordered by time, log(x + 1),
# max_lag_prop 1/3.
# MAC_cutoff 0 = keep every pair (the default 0.2 would drop the weak ones).
# Usage: Rscript run_leap.R <library> <expression csv, cells in time order> <max_lag_prop> <output>
# Output: Gene1 (earlier gene, regulator), Gene2 (later gene, target), Correlation (signed), Lag (cells)
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
library(LEAP)

x <- read.csv(a[2], row.names = 1, check.names = FALSE)
genes <- rownames(x)
x <- log(as.matrix(x) + 1)
rownames(x) <- NULL

m <- MAC_counter(data = x, max_lag_prop = as.numeric(a[3]), MAC_cutoff = 0, file_name = FALSE,
                 lag_matrix = FALSE, symmetric = FALSE)
write.table(data.frame(Gene1 = genes[m[, "Row gene index"]],
                       Gene2 = genes[m[, "Column gene index"]],
                       Correlation = m[, "Correlation"],
                       Lag = m[, "Lag"]),
            a[4], sep = "\t", quote = FALSE, row.names = FALSE)
