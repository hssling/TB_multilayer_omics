read_gmt <- function(gmt_path){
  lines <- readLines(gmt_path, warn=FALSE)
  gs <- lapply(lines, function(x){
    parts <- strsplit(x, "\t")[[1]]
    list(name=parts[1], desc=parts[2], genes=unique(parts[3:length(parts)]))
  })
  names(gs) <- sapply(gs, `[[`, "name")
  lapply(gs, `[[`, "genes")
}

pick_col <- function(df, candidates){
  nms <- tolower(names(df))
  for (c in candidates){
    i <- which(nms == tolower(c))
    if (length(i)==1) return(names(df)[i])
  }
  for (c in candidates){
    for (nm in names(df)){
      if (grepl(tolower(c), tolower(nm))) return(nm)
    }
  }
  return(NA)
}

std_label <- function(x){
  s <- tolower(trimws(as.character(x)))
  s <- gsub("[_\\\\-]+", " ", s)
  if (s %in% c("active tb","atb","tb","active","pulmonary tuberculosis","ptb")) return("ATB")
  if (s %in% c("ltbi","latent","latent tb")) return("LTBI")
  if (s %in% c("control","healthy","hc","uninfected")) return("HC")
  if (grepl("latent|ltbi", s)) return("LTBI")
  if (grepl("control|healthy|hc|uninfected", s)) return("HC")
  if (grepl("active|pulmonary|ptb|tb", s)) return("ATB")
  return(NA)
}
