suppressPackageStartupMessages({
  library(curatedTBData)
  library(SummarizedExperiment)
  library(GSVA)
  library(dplyr)
  library(sva)
})

source("src/r/utils_gmt.R")
gene_sets <- read_gmt("genesets/tb_modules.gmt")

pick_group_col2 <- function(df){
  cands <- c("disease_state","disease","status","phenotype","group")
  gc <- pick_col(df, cands)
  if (!is.na(gc)) return(gc)
  for (nm in names(df)){
    v <- df[[nm]]
    if (is.character(v) || is.factor(v)){
      u <- unique(tolower(as.character(v)))
      if (length(u)>=2 && length(u)<=6){
        if (any(grepl("tb", u)) || any(grepl("latent|ltbi", u)) || any(grepl("control|healthy|hc", u))){
          return(nm)
        }
      }
    }
  }
  return(NA)
}

pick_batch_col2 <- function(df){
  cands <- c("batch","plate","array","slide","run","center","site")
  bc <- pick_col(df, cands)
  if (is.na(bc)) return(NA)
  if (length(unique(df[[bc]])) < 2) return(NA)
  return(bc)
}

cohens_d <- function(x1, x0){
  n1 <- length(x1); n0 <- length(x0)
  m1 <- mean(x1, na.rm=TRUE); m0 <- mean(x0, na.rm=TRUE)
  s1 <- var(x1, na.rm=TRUE); s0 <- var(x0, na.rm=TRUE)
  sp <- sqrt(((n1-1)*s1 + (n0-1)*s0) / (n1+n0-2))
  d <- (m1 - m0) / sp
  se <- sqrt((n1+n0)/(n1*n0) + (d^2)/(2*(n1+n0-2)))
  return(c(d=d, se=se, n1=n1, n0=n0))
}

esets <- curatedTBData()
rows <- list()

for (nm in names(esets)){
  se <- esets[[nm]]
  expr <- as.matrix(assay(se))
  meta <- as.data.frame(colData(se))

  gc <- pick_group_col2(meta)
  if (is.na(gc)) next
  lab <- sapply(meta[[gc]], std_label)
  keep <- which(!is.na(lab) & lab %in% c("ATB","LTBI","HC"))
  if (length(keep) < 20) next

  lab <- lab[keep]
  expr <- expr[, keep, drop=FALSE]
  meta_k <- meta[keep, , drop=FALSE]

  bc <- pick_batch_col2(meta_k)
  if (!is.na(bc)) {
    batch <- as.factor(meta_k[[bc]])
    if (length(levels(batch)) >= 2) {
      expr <- ComBat(dat=expr, batch=batch, par.prior=TRUE, prior.plots=FALSE)
    }
  }

  scores <- tryCatch(gsva(expr, gene_sets, method="ssgsea", kcdf="Gaussian", abs.ranking=TRUE),
                     error=function(e) NULL)
  if (is.null(scores)) next

  for (mod in rownames(scores)){
    s <- as.numeric(scores[mod, ])
    atb <- s[lab=="ATB"]; ltbi <- s[lab=="LTBI"]; hc <- s[lab=="HC"]

    if (length(atb) >= 10 && length(ltbi) >= 10){
      est <- cohens_d(atb, ltbi)
      rows[[length(rows)+1]] <- data.frame(dataset=nm, module=mod, contrast="ATB_vs_LTBI",
                                           d=est["d"], se=est["se"], n1=est["n1"], n0=est["n0"], group_col=gc, batch_col=bc)
    }
    if (length(atb) >= 10 && length(hc) >= 10){
      est <- cohens_d(atb, hc)
      rows[[length(rows)+1]] <- data.frame(dataset=nm, module=mod, contrast="ATB_vs_HC",
                                           d=est["d"], se=est["se"], n1=est["n1"], n0=est["n0"], group_col=gc, batch_col=bc)
    }
  }
}

out <- bind_rows(rows)
dir.create("reports/tables", recursive=TRUE, showWarnings=FALSE)
write.csv(out, "reports/tables/curatedTBData_module_effects.csv", row.names=FALSE)
cat("Wrote curatedTBData_module_effects.csv rows=", nrow(out), "\n")
