suppressPackageStartupMessages({
  library(GSVA)
  library(tidyverse)
})

source("src/r/utils_gmt.R")
args <- commandArgs(trailingOnly=TRUE)
gse_id <- ifelse(length(args)>=1, args[1], "GSE19491")
gmt <- ifelse(length(args)>=2, args[2], "genesets/tb_modules.gmt")

in_dir <- file.path("data","interim","geo",gse_id)
expr_path <- file.path(in_dir, paste0(gse_id,"_expr_preprocessed.csv"))
pheno_path <- file.path(in_dir, paste0(gse_id,"_pheno.csv"))
if (!file.exists(expr_path) || !file.exists(pheno_path)) stop("Missing preprocessed GEO files. Run run_geo_preprocess.R first.")

expr <- read.csv(expr_path, row.names=1, check.names=FALSE)
pheno <- read.csv(pheno_path, check.names=FALSE)

gene_sets <- read_gmt(gmt)

# Initialize scores variable
scores <- NULL

# GSVA with error handling for different package versions
tryCatch({
  # Try newer GSVA API first
  cat("Attempting GSVA with list input...\n")
  scores <<- gsva(as.matrix(expr), gene_sets, method="ssgsea", kcdf="Gaussian", abs.ranking=TRUE, verbose=FALSE)
  cat("GSVA successful!\n")
}, error = function(e1) {
  cat("GSVA with list failed:", conditionMessage(e1), "\n")
  tryCatch({
    # Try with GeneSetCollection
    cat("Attempting GSVA with GeneSetCollection...\n")
    library(GSEABase)
    gsc <- GeneSetCollection(lapply(names(gene_sets), function(nm) {
      GeneSet(gene_sets[[nm]], setName=nm)
    }))
    scores <<- gsva(as.matrix(expr), gsc, method="ssgsea", kcdf="Gaussian", abs.ranking=TRUE, verbose=FALSE)
    cat("GSVA with GeneSetCollection successful!\n")
  }, error = function(e2) {
    # Fallback: simple mean expression implementation
    cat("GSVA failed, using fallback mean expression implementation\n")
    scores <<- matrix(0, nrow=length(gene_sets), ncol=ncol(expr))
    rownames(scores) <<- names(gene_sets)
    colnames(scores) <<- colnames(expr)
    for (i in seq_along(gene_sets)) {
      genes_in_set <- intersect(gene_sets[[i]], rownames(expr))
      if (length(genes_in_set) > 0) {
        scores[i,] <<- colMeans(expr[genes_in_set, , drop=FALSE], na.rm=TRUE)
        cat("  Module", names(gene_sets)[i], ":", length(genes_in_set), "genes found\n")
      }
    }
    cat("Fallback implementation complete\n")
  })
})

# Check if scores was created
if (is.null(scores)) {
  stop("Failed to create module scores")
}

scores_df <- as.data.frame(t(scores))
scores_df <- cbind(pheno, scores_df)

write.csv(scores_df, file=file.path(in_dir, paste0(gse_id, "_module_scores.csv")), row.names=FALSE)
cat("Wrote GEO module scores:", file.path(in_dir, paste0(gse_id, "_module_scores.csv")), "\n")
