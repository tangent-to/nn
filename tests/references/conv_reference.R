# Base R references for nn's 1D convolution and pooling: the sums written
# out as loops, each sequence alone, on the inputs and parameters of
# tests/fixtures/conv-cases.json (nn layout: W[j, c, o] row-major,
# kernelSize x F x filters). Output step t of a convolution is
#   b[o] + sum_j sum_c x[t * stride + j * dilation - left, c] * W[j, c, o]
# (0-based, x zero outside the sequence; 'same' pads dilation * (k - 1)
# steps, floor of half on the left); a pool takes the max or mean of
# x[t * stride + j, c], j < size. Writes the outputs and the objectives to
# tests/fixtures/conv-r.json.

library(jsonlite)

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
fixtures <- file.path(here, "..", "fixtures")
spec <- fromJSON(file.path(fixtures, "conv-cases.json"), simplifyVector = FALSE)

steps <- function(s) do.call(rbind, lapply(s, function(r) unlist(r))) # L x F
act <- list(linear = identity, tanh = tanh, relu = function(z) pmax(z, 0))

conv1d <- function(x, a, W, b) {
  L <- nrow(x)
  k <- a$kernelSize
  d <- a$dilation
  s <- a$stride
  total <- if (a$padding == "same") d * (k - 1) else 0
  left <- total %/% 2
  n_out <- (L + total - d * (k - 1) - 1) %/% s + 1
  out <- matrix(0, n_out, a$filters)
  for (t in 0:(n_out - 1)) {
    for (o in 1:a$filters) {
      z <- if (is.null(b)) 0 else b[o]
      for (j in 0:(k - 1)) {
        i <- t * s + j * d - left
        if (i >= 0 && i < L) z <- z + sum(x[i + 1, ] * W[j + 1, , o])
      }
      out[t + 1, o] <- act[[a$activation]](z)
    }
  }
  out
}

pool1d <- function(x, a, f) {
  n_out <- (nrow(x) - a$size) %/% a$stride + 1
  out <- matrix(0, n_out, ncol(x))
  for (t in 0:(n_out - 1)) {
    rows <- t * a$stride + 1:a$size
    out[t + 1, ] <- apply(x[rows, , drop = FALSE], 2, f)
  }
  out
}

results <- lapply(spec$cases, function(cs) {
  a <- cs$args
  W <- NULL
  b <- NULL
  if (cs$kind == "conv1d") {
    sh <- unlist(cs$params$W$shape) # k, F, filters, row-major
    W <- aperm(array(unlist(cs$params$W$data), dim = rev(sh)), 3:1)
    if (!is.null(cs$params$b)) b <- unlist(cs$params$b$data)
  }
  outs <- lapply(cs$x, function(s) {
    x <- steps(s)
    switch(cs$kind,
      conv1d = conv1d(x, a, W, b),
      maxPool1d = pool1d(x, a, max),
      avgPool1d = pool1d(x, a, mean)
    )
  })
  objective <- sum(mapply(function(o, w) sum(o * steps(w)), outs, cs$weight))
  list(name = cs$name, objective = objective, output = lapply(outs, function(o) lapply(seq_len(nrow(o)), function(t) o[t, ])))
})

meta <- list(generator = "conv_reference.R", R = R.version.string, dtype = "float64")
writeLines(
  toJSON(list(meta = meta, results = results), auto_unbox = TRUE, digits = NA, always_decimal = TRUE),
  file.path(fixtures, "conv-r.json")
)
cat(length(results), "cases written\n")
