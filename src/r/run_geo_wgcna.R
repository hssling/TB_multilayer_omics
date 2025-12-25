suppressPackageStartupMessages({
  library(WGCNA)
  library(tidyverse)
})

args <- commandArgs(trailingOnly=TRUE)
gse_id <- ifelse(length(args)>=1, args[1], "GSE19491")

in_dir <- file.path("data","interim","geo",gse_id)
expr_path <- file.path(in_dir, paste0(gse_id,"_expr_preprocessed.csv"))
pheno_path <- file.path(in_dir, paste0(gse_id,"_pheno.csv"))
if (!file.exists(expr_path) || !file.exists(pheno_path)) stop("Missing preprocessed GEO files. Run run_geo_preprocess.R first.")

expr <- read.csv(expr_path, row.names=1, check.names=FALSE)
pheno <- read.csv(pheno_path, check.names=FALSE)

# Reduce to top 5000 most variable genes to avoid memory issues
cat("Original features:", ncol(expr), "\n")
datExpr <- t(as.matrix(expr))
vars <- apply(datExpr, 2, var, na.rm=TRUE)

# Select top 5000 most variable genes
n_genes <- min(5000, ncol(datExpr))
top_var_genes <- order(vars, decreasing=TRUE)[1:n_genes]
datExpr <- datExpr[, top_var_genes, drop=FALSE]
cat("Using top", n_genes, "most variable genes for WGCNA\n")

# QC
gsg <- goodSamplesGenes(datExpr, verbose=0)
datExpr <- datExpr[gsg$goodSamples, gsg$goodGenes]
cat("After QC:", nrow(datExpr), "samples,", ncol(datExpr), "genes\n")

# Enable memory-efficient options
options(stringsAsFactors=FALSE)
enableWGCNAThreads(nThreads=2)  # Limit threads to reduce memory

# Soft-thresholding
powers <- c(1:10, seq(12, 20, by=2))
sft <- pickSoftThreshold(datExpr, powerVector=powers, verbose=0)
softPower <- ifelse(is.na(sft$powerEstimate), 6, sft$powerEstimate)
cat("Using soft power:", softPower, "\n")

# Network construction with memory-efficient settings
cat("Computing adjacency matrix...\n")
adj <- adjacency(datExpr, power=softPower)

cat("Computing TOM...\n")
TOM <- TOMsimilarity(adj)
dissTOM <- 1 - TOM

# Free memory
rm(adj)
gc()

cat("Hierarchical clustering...\n")
geneTree <- hclust(as.dist(dissTOM), method="average")

cat("Detecting modules...\n")
dynamicMods <- cutreeDynamic(dendro=geneTree, distM=dissTOM, 
                             deepSplit=2, pamRespectsDendro=FALSE, 
                             minClusterSize=30)
moduleColors <- labels2colors(dynamicMods)
MEs <- moduleEigengenes(datExpr, colors=moduleColors)$eigengenes
MEs <- orderMEs(MEs)

dir.create("reports/tables", recursive=TRUE, showWarnings=FALSE)
write.csv(data.frame(sample=rownames(datExpr), MEs), file=file.path("reports","tables",paste0(gse_id,"_wgcna_MEs.csv")), row.names=FALSE)

assoc <- data.frame()
for (nm in names(pheno)){
  v <- pheno[[nm]]
  if (is.numeric(v) || is.integer(v)){
    for (me in names(MEs)){
      r <- suppressWarnings(cor(MEs[[me]], v, use="pairwise.complete.obs"))
      assoc <- rbind(assoc, data.frame(feature=nm, module=me, cor=r))
    }
  }
}
write.csv(assoc, file=file.path("reports","tables",paste0(gse_id,"_wgcna_assoc.csv")), row.names=FALSE)
cat("WGCNA complete for", gse_id, "softPower=", softPower, "\n")
