# Base R references for nn's recurrent layers: the GRU and LSTM equations
# written out with R's own matrix product, each sequence run alone from a zero
# state. An implementation independent of PyTorch's, on the parameters and
# inputs in tests/fixtures/rnn-cases.json (nn layout, row-major). Writes the
# outputs to tests/fixtures/rnn-r.json.
#
#   GRU   r, z = sigmoid(x W + bW + h U + bU) for their column blocks
#         n    = tanh(x W_n + bW_n + r * (h U_n + bU_n))
#         h'   = (1 - z) * n + z * h
#   LSTM  i, f, g, o = blocks of x W + h U + b;  c' = s(f) c + s(i) tanh(g)
#         h'   = s(o) tanh(c')

library(jsonlite)

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
fixtures <- file.path(here, "..", "fixtures")
spec <- fromJSON(file.path(fixtures, "rnn-cases.json"), simplifyVector = FALSE)

# A row-major { data, shape } as an R matrix (or a vector for rank 1).
tensor <- function(t) {
  data <- unlist(t$data)
  shape <- unlist(t$shape)
  if (length(shape) == 1) return(data)
  matrix(data, nrow = shape[1], ncol = shape[2], byrow = TRUE)
}
sigmoid <- function(v) 1 / (1 + exp(-v))
block <- function(v, k, h) v[((k - 1) * h + 1):(k * h)]

gru_step <- function(x, h, p) {
  H <- length(h)
  xw <- as.vector(x %*% p$W) + p$bW
  hu <- as.vector(h %*% p$U) + p$bU
  r <- sigmoid(block(xw, 1, H) + block(hu, 1, H))
  z <- sigmoid(block(xw, 2, H) + block(hu, 2, H))
  n <- tanh(block(xw, 3, H) + r * block(hu, 3, H))
  list(h = (1 - z) * n + z * h)
}

lstm_step <- function(x, h, c, p) {
  H <- length(h)
  a <- as.vector(x %*% p$W) + as.vector(h %*% p$U) + p$b
  i <- sigmoid(block(a, 1, H))
  f <- sigmoid(block(a, 2, H))
  g <- tanh(block(a, 3, H))
  o <- sigmoid(block(a, 4, H))
  c <- f * c + i * g
  list(h = o * tanh(c), c = c)
}

# One layer over a sequence (rows of `xs`): every step's output, as rows.
run_layer <- function(xs, cell, units, p) {
  h <- rep(0, units)
  c <- rep(0, units)
  out <- matrix(0, nrow(xs), units)
  for (t in seq_len(nrow(xs))) {
    s <- if (cell == "gru") gru_step(xs[t, , drop = FALSE], h, p) else lstm_step(xs[t, , drop = FALSE], h, c, p)
    h <- s$h
    if (cell == "lstm") c <- s$c
    out[t, ] <- h
  }
  out
}

# Both directions: the backward one runs on the reversed sequence and its
# outputs are reversed back, so row t holds [forward_t, backward_t].
run_bidirectional <- function(xs, cell, units, p) {
  direction <- function(prefix) {
    q <- p[startsWith(names(p), prefix)]
    names(q) <- sub(prefix, "", names(q), fixed = TRUE)
    q
  }
  fw <- run_layer(xs, cell, units, direction("forward/"))
  rev_rows <- rev(seq_len(nrow(xs)))
  bw <- run_layer(xs[rev_rows, , drop = FALSE], cell, units, direction("backward/"))[rev_rows, , drop = FALSE]
  cbind(fw, bw)
}

results <- lapply(spec$cases, function(cs) {
  params <- lapply(cs$params, function(p) lapply(p, tensor))
  outputs <- lapply(cs$x, function(seq) {
    xs <- do.call(rbind, lapply(seq, unlist))
    for (k in seq_along(cs$layers)) {
      layer <- cs$layers[[k]]
      if (isTRUE(layer$bidirectional)) {
        xs <- run_bidirectional(xs, layer$cell, layer$units, params[[k]])
        # The last output of each direction: forward at the end, backward at the start.
        if (!layer$returnSequences) xs <- matrix(c(xs[nrow(xs), 1:layer$units], xs[1, layer$units + 1:layer$units]), nrow = 1)
      } else {
        xs <- run_layer(xs, layer$cell, layer$units, params[[k]])
        if (!layer$returnSequences) xs <- xs[nrow(xs), , drop = FALSE]
      }
    }
    if (!is.null(cs$head)) {
      head <- params[[length(params)]]
      xs <- xs %*% head$W + matrix(head$b, nrow(xs), length(head$b), byrow = TRUE)
    }
    last <- cs$layers[[length(cs$layers)]]
    if (last$returnSequences) lapply(seq_len(nrow(xs)), function(t) xs[t, ]) else as.vector(xs[1, ])
  })
  list(name = cs$name, output = outputs)
})

# A target at every step: the weighted training objective over the real steps.
trained <- lapply(spec$trained, function(cs) {
  p <- lapply(cs$params[[1]], tensor)
  head <- lapply(cs$params[[2]], tensor)
  num <- 0
  den <- 0
  for (i in seq_along(cs$x)) {
    xs <- do.call(rbind, lapply(cs$x[[i]], unlist))
    h <- run_layer(xs, cs$cell, cs$units, p)
    out <- h %*% head$W + matrix(head$b, nrow(h), length(head$b), byrow = TRUE)
    w <- cs$sampleWeight[[i]]
    if (cs$loss == "mse") {
      y <- do.call(rbind, lapply(cs$y[[i]], unlist))
      num <- num + w * sum((out - y)^2)
      den <- den + w * length(y)
    } else {
      y <- unlist(cs$y[[i]])
      m <- apply(out, 1, max)
      ls <- out - m - log(rowSums(exp(out - m)))
      num <- num - w * sum(ls[cbind(seq_along(y), as.integer(y) + 1)])
      den <- den + w * length(y)
    }
  }
  list(name = cs$name, objective = num / den)
})

meta <- list(generator = "rnn_reference.R", R = R.version.string, dtype = "float64")
writeLines(
  toJSON(list(meta = meta, results = results, trained = trained), auto_unbox = TRUE, digits = NA, always_decimal = TRUE),
  file.path(fixtures, "rnn-r.json")
)
cat(length(results), "cases written\n")
