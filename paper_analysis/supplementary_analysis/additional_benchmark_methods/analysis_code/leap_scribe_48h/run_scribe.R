# Scribe (Qiu et al. 2020), authors' R package, newest commit dd2fe60, with the package defaults:
# calculate_rdi(method = 1: RDI, log = TRUE, uniformalize = FALSE), then
# calculate_conditioned_rdi(top_incoming_k = 1, log = TRUE).
# Cells are ordered by the Pseudotime column (= measurement time; ties keep the order of the file).
# Usage: Rscript run_scribe.R <library> <expression csv, cells in time order> <cells csv with column Pseudotime>
#        <delay in cells> <output> <cores>
# The gene pairs are divided over <cores> processes (argument super_graph of both functions); every pair is
# computed on its own, so the values do not depend on <cores>.
# Output: Gene1 (earlier gene, regulator), Gene2 (later gene, target), cRDI, RDI
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
suppressPackageStartupMessages({
  library(monocle)
  library(Scribe)
})
# the build from the authors' repository, not BEELINE's
stopifnot(startsWith(find.package("Scribe"), normalizePath(a[1])))

x <- as.matrix(read.csv(a[2], row.names = 1, check.names = FALSE))
cells <- read.csv(a[3], row.names = 1)
stopifnot(identical(rownames(cells), colnames(x)))
cds <- newCellDataSet(x, phenoData = new("AnnotatedDataFrame", data = cells),
                      featureData = new("AnnotatedDataFrame",
                                        data = data.frame(gene_short_name = rownames(x), row.names = rownames(x))),
                      lowerDetectionLimit = 0, expressionFamily = VGAM::uninormal())
sizeFactors(cds) <- 1  # counts as they are, like every other method

# gene pairs: 0-based, regulator then target
n <- nrow(x)
pairs <- as.matrix(expand.grid(1:n, 1:n))
pairs <- pairs[pairs[, 1] != pairs[, 2], ] - 1
storage.mode(pairs) <- "integer"
parts <- split(seq_len(nrow(pairs)), rep_len(seq_len(as.integer(a[6])), nrow(pairs)))
over_pairs <- function(f) {
  r <- parallel::mclapply(parts, function(i) f(pairs[i, , drop = FALSE]),
                          mc.cores = length(parts), mc.preschedule = FALSE)
  stopifnot(all(sapply(r, is.matrix)))
  Reduce(`+`, r)  # pairs outside a part are 0
}

delay <- as.integer(a[4])
rdi <- list(max_rdi_value = over_pairs(function(g) calculate_rdi(cds, delays = delay, super_graph = g)$max_rdi_value),
            max_rdi_delays = matrix(delay, n, n))
crdi <- over_pairs(function(g) calculate_conditioned_rdi(cds, rdi_list = rdi, super_graph = g))

i <- which(row(crdi) != col(crdi), arr.ind = TRUE)
write.table(data.frame(Gene1 = rownames(crdi)[i[, 1]],
                       Gene2 = colnames(crdi)[i[, 2]],
                       cRDI = crdi[i],
                       RDI = rdi$max_rdi_value[i]),
            a[5], sep = "\t", quote = FALSE, row.names = FALSE)
