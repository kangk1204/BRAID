#!/usr/bin/env Rscript
# Real betAS ΔPSI intervals on the exported per-replicate counts.
#
# Faithfully reproduces betAS's estimator using the package's OWN internal
# functions: per replicate PSI ~ Beta(shape1=inc, shape2=exc) (betAS's
# `individualBetas_nofitting_incr`), zero counts replaced by
# `givenCovfindIncr(cov, maxDevSimulationN100)`, per-replicate draws pooled within
# a group, and ΔPSI = pool(ctrl) - pool(treat) (betAS's `jointBetas_nofitting`).
# Outputs a 1-alpha interval per event at several nominal levels via quantiles of
# the ΔPSI distribution -- the same quantity every other method reports.

args <- commandArgs(trailingOnly = TRUE)
# A frozen lookup is optional for offline replication. Never substitute a pseudocount.
if (length(args) == 5L) {
  maxdevRef <- read.delim(args[[5]])
  stopifnot(identical(maxdevRef$cov,1:100), all(is.finite(maxdevRef$maxIncr)), all(maxdevRef$maxIncr>0))
  givenCovfindIncr <- function(cov, maxDevRef) maxDevRef$maxIncr[cov]
} else {
  stopifnot(length(args) %in% 3:4)
  ns <- asNamespace("betAS")
  givenCovfindIncr <- get("givenCovfindIncr", envir = ns)
  maxdevRef <- get("maxDevSimulationN100", envir = ns)
}
counts_path <- args[[1]]
truth_path  <- args[[2]]
out_path    <- args[[3]]
npoints <- if (length(args) >= 4) as.integer(args[[4]]) else 2000L

counts <- read.delim(counts_path, stringsAsFactors = FALSE)
truth  <- read.delim(truth_path, stringsAsFactors = FALSE)

levels <- c(0.50, 0.80, 0.90, 0.95, 0.99)

safe_incr <- function(cov) {
  value <- givenCovfindIncr(cov = min(max(round(cov), 1), 100), maxDevRef = maxdevRef)
  stopifnot(length(value)==1, is.finite(value), value>0)
  value
}

group_pool <- function(sub) {
  # sub: data.frame rows for one event+group, columns inc, exc (per replicate)
  draws <- c()
  for (i in seq_len(nrow(sub))) {
    inc <- sub$inc[i]; exc <- sub$exc[i]
    if (inc == 0) inc <- safe_incr(exc)
    if (exc == 0) exc <- safe_incr(inc)
    if (inc <= 0) inc <- 1e-6
    if (exc <= 0) exc <- 1e-6
    draws <- c(draws, rbeta(npoints, shape1 = inc, shape2 = exc))
  }
  draws
}

set.seed(7)
keys <- truth$key
stopifnot(length(keys)>0, !anyDuplicated(keys), setequal(counts$key,keys),
          "replicate_values" %in% names(truth), is.numeric(counts$rep),
          all(is.finite(counts$rep)), all(counts$rep>=0), all(counts$rep==floor(counts$rep)),
          "source_sha256" %in% names(counts), "source_sha256" %in% names(truth),
          all(counts$source_sha256 == truth$source_sha256[match(counts$key,keys)]),
          all(is.finite(counts$inc)), all(is.finite(counts$exc)), all(counts$inc>=0),
          all(counts$exc>=0), all(counts$group %in% c("ctrl","treat")),
          !anyDuplicated(counts[c("key","group","rep")]), npoints>=2L)
truth <- truth[order(as.integer(sub("^ev","",keys))),]
keys <- truth$key
# Reconstruct the actual, ordered contrast before sampling anything.
for (i in seq_along(keys)) {
  x <- counts[counts$key == keys[i],]
  x <- x[order(x$group, x$rep),]
  stopifnot(all(c("ctrl","treat") %in% x$group))
  payload <- paste(sprintf("%s:%d:%.4f:%.4f", x$group, x$rep, x$inc, x$exc), collapse="|")
  stopifnot(identical(payload,truth$replicate_values[i]),
            all(x$inc==round(x$inc,4)), all(x$exc==round(x$exc,4)))
}
res <- data.frame(key = keys, source_sha256=truth$source_sha256,
                  is_positive=truth$is_positive, stringsAsFactors = FALSE)
res$dpsi_mean <- NA_real_
res$dpsi_std  <- NA_real_
for (lv in levels) {
  res[[sprintf("low_%.2f", lv)]] <- NA_real_
  res[[sprintf("high_%.2f", lv)]] <- NA_real_
}

for (k in keys) {
  cc <- counts[counts$key == k & counts$group == "ctrl", ]
  ct <- counts[counts$key == k & counts$group == "treat", ]
  stopifnot(nrow(cc) > 0, nrow(ct) > 0)
  cc <- cc[order(cc$rep),]
  ct <- ct[order(ct$rep),]
  poolC <- group_pool(cc)
  poolT <- group_pool(ct)
  m <- min(length(poolC), length(poolT))
  dpsi <- sample(poolC, m) - sample(poolT, m)
  ri <- which(res$key == k)
  res$dpsi_mean[ri] <- mean(dpsi)
  res$dpsi_std[ri]  <- sd(dpsi)
  for (lv in levels) {
    a <- 1 - lv
    res[[sprintf("low_%.2f", lv)]][ri]  <- as.numeric(quantile(dpsi, a / 2))
    res[[sprintf("high_%.2f", lv)]][ri] <- as.numeric(quantile(dpsi, 1 - a / 2))
  }
}

write.table(res, out_path, sep = "\t", quote = FALSE, row.names = FALSE)
cat(sprintf("wrote %d events -> %s\n", length(keys), out_path))
