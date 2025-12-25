suppressPackageStartupMessages({
  library(tidyverse)
  library(sva)
})

source("src/r/utils_gmt.R")
args <- commandArgs(trailingOnly=TRUE)
gse_id <- ifelse(length(args)>=1, args[1], "GSE19491")

raw_dir <- file.path("data","raw","geo",gse_id)
in_expr <- file.path(raw_dir,"expression.csv")
in_pheno <- file.path(raw_dir,"pheno.csv")
if (!file.exists(in_expr) || !file.exists(in_pheno)) stop("Missing GEO raw files. Run run_geo_download.R first.")

expr <- read.csv(in_expr, row.names=1, check.names=FALSE)
pheno <- read.csv(in_pheno, check.names=FALSE)

# Data cleaning: remove problematic values
expr_mat <- as.matrix(expr)

# Replace infinite values with NA
expr_mat[is.infinite(expr_mat)] <- NA

# Log transform if needed
mx <- max(expr_mat, na.rm=TRUE)
if (mx > 100) expr_mat <- log2(expr_mat + 1)

# Remove features with >50% missing values
na_prop <- rowMeans(is.na(expr_mat))
expr_mat <- expr_mat[na_prop < 0.5, ]
cat("Kept", nrow(expr_mat), "features after removing high-NA features\n")

# Impute remaining NAs with row median
for (i in 1:nrow(expr_mat)) {
  if (any(is.na(expr_mat[i,]))) {
    expr_mat[i, is.na(expr_mat[i,])] <- median(expr_mat[i,], na.rm=TRUE)
  }
}

# Remove zero-variance features
feature_var <- apply(expr_mat, 1, var, na.rm=TRUE)
expr_mat <- expr_mat[feature_var > 0 & !is.na(feature_var), ]
cat("Kept", nrow(expr_mat), "features after removing zero-variance features\n")

batch_candidates <- c("batch","plate","array","slide","run","center","site","source_name_ch1","platform_id")
batch_col <- pick_col(pheno, batch_candidates)
has_batch <- !is.na(batch_col)

# PCA before/after: save coordinates only (plot in python)
pca_before <- prcomp(t(expr_mat), center=TRUE, scale.=TRUE)
pca_df_before <- data.frame(PC1=pca_before$x[,1], PC2=pca_before$x[,2], sample=rownames(pca_before$x))
dir.create("reports/tables", recursive=TRUE, showWarnings=FALSE)
write.csv(pca_df_before, file=file.path("reports","tables",paste0(gse_id,"_pca_before.csv")), row.names=FALSE)

expr_adj <- expr_mat
if (has_batch) {
  b <- as.factor(pheno[[batch_col]])
  if (length(levels(b)) >= 2) {
    expr_adj <- ComBat(dat=expr_mat, batch=b, par.prior=TRUE, prior.plots=FALSE)
  }
}

pca_after <- prcomp(t(expr_adj), center=TRUE, scale.=TRUE)
pca_df_after <- data.frame(PC1=pca_after$x[,1], PC2=pca_after$x[,2], sample=rownames(pca_after$x))
write.csv(pca_df_after, file=file.path("reports","tables",paste0(gse_id,"_pca_after.csv")), row.names=FALSE)

out_dir <- file.path("data","interim","geo",gse_id)
dir.create(out_dir, recursive=TRUE, showWarnings=FALSE)
write.csv(expr_adj, file=file.path(out_dir, paste0(gse_id,"_expr_preprocessed.csv")))
write.csv(pheno, file=file.path(out_dir, paste0(gse_id,"_pheno.csv")), row.names=FALSE)

cat("Preprocess complete for", gse_id, "batch_col=", ifelse(has_batch, batch_col, "NA"), "\n")
