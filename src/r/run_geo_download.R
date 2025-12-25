suppressPackageStartupMessages({
  library(GEOquery)
  library(tidyverse)
})

args <- commandArgs(trailingOnly=TRUE)
gse_id <- ifelse(length(args) >= 1, args[1], "GSE19491")

out_dir <- file.path("data", "raw", "geo", gse_id)
dir.create(out_dir, recursive=TRUE, showWarnings=FALSE)

# Try to download with retries and timeout settings
max_retries <- 3
retry_count <- 0
success <- FALSE

while (retry_count < max_retries && !success) {
  tryCatch({
    cat("Attempt", retry_count + 1, "of", max_retries, "to download", gse_id, "\n")
    
    # Set longer timeout (10 minutes)
    options(timeout = 600)
    
    # Try getGEO with destdir to cache
    gse <- getGEO(gse_id, GSEMatrix=TRUE, destdir=out_dir, AnnotGPL=FALSE)
    gset <- gse[[1]]
    
    expr <- exprs(gset)
    pheno <- pData(gset)
    fdata <- fData(gset)
    
    write.csv(expr, file=file.path(out_dir, "expression.csv"))
    write.csv(pheno, file=file.path(out_dir, "pheno.csv"), row.names=FALSE)
    write.csv(fdata, file=file.path(out_dir, "features.csv"), row.names=FALSE)
    
    cat("Successfully downloaded", gse_id, "to", out_dir, "\n")
    cat("Samples:", ncol(expr), "Features:", nrow(expr), "\n")
    success <- TRUE
    
  }, error = function(e) {
    cat("Error on attempt", retry_count + 1, ":", conditionMessage(e), "\n")
    retry_count <<- retry_count + 1
    if (retry_count < max_retries) {
      cat("Waiting 10 seconds before retry...\n")
      Sys.sleep(10)
    }
  })
}

if (!success) {
  cat("FAILED: Could not download", gse_id, "after", max_retries, "attempts\n")
  cat("Please try:\n")
  cat("1. Check internet connection\n")
  cat("2. Try again later when GEO servers are less busy\n")
  cat("3. Manually download from https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=", gse_id, "\n", sep="")
  quit(status=1)
}

