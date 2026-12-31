# One SINCERITIES fit with the authors' functions, called as in their MAIN.R. Run from authors_code/ (the functions
# are loaded by relative path).
# Usage: Rscript run_sincerities.R <library> <cells x genes csv, last column Time> <distance> <method> <noDIAG>
#        <SIGN> <output>
# Output: the authors' adj_matrix; row = regulator, column = target; the sign comes from the partial Spearman
# correlation
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
suppressMessages({
  library(kSamples)
  library(glmnet)
  library(ppcor)
})

DATA <- dget("SINCERITIES functions/uploading.R")(a[2])
p <- as.numeric(a[3:6])
# warnings: ties in ks.test's p-value, which is not used
r <- suppressWarnings(dget("SINCERITIES functions/SINCERITIES.R")(DATA, distance = p[1], method = p[2],
                                                                  noDIAG = p[3], SIGN = p[4]))
m <- r$adj_matrix
dimnames(m) <- list(DATA$genes, DATA$genes)
write.csv(m, a[7])
