# Base R references for nn's random Fourier features: [cos(2 pi u), sin(2 pi u)]
# with u = x B on the last axis, the angle reduced exactly as u - round(u),
# on the inputs of tests/fixtures/fourier-cases.json (row-major). Writes each
# case's output and objective to tests/fixtures/fourier-r.json.

library(jsonlite)

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
fixtures <- file.path(here, "..", "fixtures")
spec <- fromJSON(file.path(fixtures, "fourier-cases.json"), simplifyVector = FALSE)

# Row-major data as a matrix of `rows` x last axis.
rows_of <- function(t) {
  shape <- unlist(t$shape)
  matrix(unlist(t$data), ncol = shape[length(shape)], byrow = TRUE)
}
flat <- function(m) as.vector(t(m)) # back to row-major

results <- lapply(spec$cases, function(cs) {
  inp <- cs$inputs
  u <- rows_of(inp$x) %*% rows_of(inp$B)
  r <- u - round(u)
  out <- cbind(cos(2 * pi * r), sin(2 * pi * r))
  list(name = cs$name, value = sum(unlist(inp$weight$data) * flat(out)), output = flat(out))
})

meta <- list(generator = "fourier_reference.R", R = R.version.string, dtype = "float64")
writeLines(
  toJSON(list(meta = meta, results = results), auto_unbox = TRUE, digits = NA, always_decimal = TRUE),
  file.path(fixtures, "fourier-r.json")
)
cat(length(results), "cases written\n")
