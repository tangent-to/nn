# Base R references for nn's softmax, cross-entropy, layer normalization and
# embeddings: the formulas written out, on the inputs in
# tests/fixtures/layers-cases.json (row-major). Writes each case's objective
# value, and its output where it has one, to tests/fixtures/layers-r.json.

library(jsonlite)

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
fixtures <- file.path(here, "..", "fixtures")
spec <- fromJSON(file.path(fixtures, "layers-cases.json"), simplifyVector = FALSE)

# Row-major data as a matrix of `rows` × last axis.
rows_of <- function(t) {
  shape <- unlist(t$shape)
  d <- shape[length(shape)]
  matrix(unlist(t$data), ncol = d, byrow = TRUE)
}
flat <- function(m) as.vector(t(m)) # back to row-major

softmax_rows <- function(z) {
  e <- exp(z - apply(z, 1, max))
  e / rowSums(e)
}
log_softmax_rows <- function(z) {
  m <- apply(z, 1, max)
  z - m - log(rowSums(exp(z - m)))
}
cross_entropy <- function(z, y, w, soft) {
  ls <- log_softmax_rows(z)
  per <- if (soft) -rowSums(y * ls) else -ls[cbind(seq_len(nrow(z)), as.integer(y) + 1)]
  sum(w * per) / sum(w)
}

results <- lapply(spec$cases, function(cs) {
  inp <- cs$inputs
  out <- NULL
  value <- switch(cs$kind,
    softmax = {
      out <- softmax_rows(rows_of(inp$z))
      sum(unlist(inp$weight$data) * flat(out))
    },
    crossEntropy = {
      soft <- isTRUE(cs$args$soft)
      y <- if (soft) rows_of(inp$y) else unlist(inp$y$data)
      cross_entropy(rows_of(inp$z), y, unlist(inp$w$data), soft)
    },
    crossEntropyDense = {
      W <- rows_of(inp$W)
      z <- rows_of(inp$X) %*% W + matrix(unlist(inp$b$data), nrow(rows_of(inp$X)), ncol(W), byrow = TRUE)
      cross_entropy(z, unlist(inp$y$data), unlist(inp$w$data), FALSE)
    },
    layerNorm = {
      x <- rows_of(inp$x)
      mu <- rowMeans(x)
      v <- rowMeans((x - mu)^2)
      xhat <- (x - mu) / sqrt(v + cs$args$epsilon)
      out <- sweep(sweep(xhat, 2, unlist(inp$gamma$data), `*`), 2, unlist(inp$beta$data), `+`)
      sum(unlist(inp$weight$data) * flat(out))
    },
    embedding = {
      table <- rows_of(inp$table)
      out <- table[unlist(inp$index$data) + 1, , drop = FALSE]
      sum(unlist(inp$weight$data) * flat(out))
    }
  )
  r <- list(name = cs$name, value = value)
  if (!is.null(out)) r$output <- flat(out)
  r
})

meta <- list(generator = "layers_reference.R", R = R.version.string, dtype = "float64")
writeLines(
  toJSON(list(meta = meta, results = results), auto_unbox = TRUE, digits = NA, always_decimal = TRUE),
  file.path(fixtures, "layers-r.json")
)
cat(length(results), "cases written\n")
