# Set CRAN mirror
options(repos = c(CRAN = "https://cloud.r-project.org"))

pkgs_cran <- c("tidyverse","data.table")
if (!requireNamespace("BiocManager", quietly=TRUE)) install.packages("BiocManager")
pkgs_bioc <- c("curatedTBData","GEOquery","limma","edgeR","sva","GSVA","SummarizedExperiment","WGCNA")

for (p in pkgs_cran) if (!requireNamespace(p, quietly=TRUE)) install.packages(p)
for (p in pkgs_bioc) if (!requireNamespace(p, quietly=TRUE)) BiocManager::install(p, ask=FALSE, update=FALSE)

cat("OK: R packages installed\n")
