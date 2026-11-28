# Base R references for nn's attention layers: scaled dot-product attention
# over heads, the transformer encoder block (post- and pre-norm), sinusoidal
# positional encoding and pooling, written out with R's matrix product, each
# sequence alone, on the inputs and parameters of
# tests/fixtures/attention-cases.json (row-major, nn layout). Writes the
# outputs to tests/fixtures/attention-r.json.

library(jsonlite)

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
fixtures <- file.path(here, "..", "fixtures")
spec <- fromJSON(file.path(fixtures, "attention-cases.json"), simplifyVector = FALSE)

tensor <- function(t) {
  data <- unlist(t$data)
  shape <- unlist(t$shape)
  if (length(shape) == 1) return(data)
  matrix(data, nrow = shape[1], ncol = shape[2], byrow = TRUE)
}
affine <- function(x, W, b) x %*% W + matrix(b, nrow(x), length(b), byrow = TRUE)
softmax_rows <- function(z) {
  e <- exp(z - apply(z, 1, max))
  e / rowSums(e)
}
layer_norm <- function(x, gamma, beta, eps = 1e-5) {
  mu <- rowMeans(x)
  v <- rowMeans((x - mu)^2)
  sweep(sweep((x - mu) / sqrt(v + eps), 2, gamma, `*`), 2, beta, `+`)
}
gelu_tanh <- function(x) 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))

# Self-attention of x (L × d) with h heads, parameters under `prefix`.
attention <- function(x, p, heads, prefix = "") {
  g <- function(k) p[[paste0(prefix, k)]]
  d <- ncol(x)
  dh <- d / heads
  Q <- affine(x, g("Wq"), g("bq"))
  K <- affine(x, g("Wk"), g("bk"))
  V <- affine(x, g("Wv"), g("bv"))
  out <- matrix(0, nrow(x), d)
  for (h in seq_len(heads)) {
    cols <- ((h - 1) * dh + 1):(h * dh)
    A <- softmax_rows(Q[, cols, drop = FALSE] %*% t(K[, cols, drop = FALSE]) / sqrt(dh))
    out[, cols] <- A %*% V[, cols, drop = FALSE]
  }
  affine(out, g("Wo"), g("bo"))
}

encoder <- function(x, p, s) {
  act <- if (s$activation == "relu") function(v) pmax(v, 0) else gelu_tanh
  ff <- function(v) affine(act(affine(v, p[["ff1/W"]], p[["ff1/b"]])), p[["ff2/W"]], p[["ff2/b"]])
  n1 <- function(v) layer_norm(v, p[["norm1/gamma"]], p[["norm1/beta"]])
  n2 <- function(v) layer_norm(v, p[["norm2/gamma"]], p[["norm2/beta"]])
  if (isTRUE(s$normFirst)) {
    x <- x + attention(n1(x), p, s$heads, "attention/")
    x + ff(n2(x))
  } else {
    x <- n1(x + attention(x, p, s$heads, "attention/"))
    n2(x + ff(x))
  }
}

positional <- function(x) {
  L <- nrow(x)
  d <- ncol(x)
  pe <- matrix(0, L, d)
  for (t in 0:(L - 1)) {
    for (j in 0:(d - 1)) {
      i <- j - j %% 2
      angle <- t / 10000^(i / d)
      pe[t + 1, j + 1] <- if (j %% 2 == 0) sin(angle) else cos(angle)
    }
  }
  x + pe
}

results <- lapply(spec$cases, function(cs) {
  params <- lapply(cs$params, function(p) lapply(p, tensor))
  outputs <- lapply(cs$x, function(seq) {
    h <- do.call(rbind, lapply(seq, unlist))
    pooled <- FALSE
    for (k in seq_along(cs$layers)) {
      s <- cs$layers[[k]]
      p <- params[[k]]
      h <- switch(s$kind,
        attention = attention(h, p, s$heads),
        encoder = encoder(h, p, s),
        positional = positional(h),
        pool = { pooled <- TRUE; matrix(if (s$mode == "mean") colMeans(h) else apply(h, 2, max), nrow = 1) },
        dense = affine(h, p$W, p$b)
      )
    }
    if (pooled) as.vector(h[1, ]) else lapply(seq_len(nrow(h)), function(t) h[t, ])
  })
  list(name = cs$name, output = outputs)
})

meta <- list(generator = "attention_reference.R", R = R.version.string, dtype = "float64")
writeLines(
  toJSON(list(meta = meta, results = results), auto_unbox = TRUE, digits = NA, always_decimal = TRUE),
  file.path(fixtures, "attention-r.json")
)
cat(length(results), "cases written\n")
