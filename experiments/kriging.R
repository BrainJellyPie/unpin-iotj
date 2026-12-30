# Ordinary kriging of all hours of a sequence with one variogram that gstat fits to all hours together
# usage: kriging.R <folder with points.csv and values.csv> <Exp or Sph> <grid points> <west> <east> <south> <north>
suppressPackageStartupMessages({
  library(sp)
  library(gstat)
})
a <- commandArgs(TRUE)
folder <- a[1]
model <- a[2]
n <- as.integer(a[3])
b <- as.numeric(a[4:7])
lonlat <- CRS("+proj=longlat +datum=WGS84")
P <- read.csv(file.path(folder, "points.csv"))
Z <- as.matrix(read.csv(file.path(folder, "values.csv"), header = FALSE))

step <- (b[2] - b[1]) / n
g <- expand.grid(x = b[1] + (seq_len(n) - 0.5) * step, y = b[4] - (seq_len(n) - 0.5) * (b[4] - b[3]) / n)
coordinates(g) <- ~ x + y
proj4string(g) <- lonlat

# standardized readings, pairs within the same hour
d <- do.call(rbind, lapply(seq_len(nrow(Z)), function(t) data.frame(P, t = t, z = (Z[t, ] - mean(Z[t, ])) / sd(Z[t, ]))))
coordinates(d) <- ~ x + y
proj4string(d) <- lonlat
v <- variogram(z ~ factor(t), d, dX = 0)
start <- vgm(0.8, model, max(v$dist) / 3, 0.2)
m <- tryCatch(suppressWarnings(fit.variogram(v, start)), error = function(e) start)
if (isTRUE(attr(m, "singular")) || any(m$psill < 0) || m$range[2] <= 0) m <- start

for (t in seq_len(nrow(Z))) {
  e <- data.frame(P, z = Z[t, ])
  coordinates(e) <- ~ x + y
  proj4string(e) <- lonlat
  k <- krige(z ~ 1, e, g, m, debug.level = 0)
  f <- file(file.path(folder, sprintf("k%02d.bin", t - 1)), "wb")
  writeBin(as.numeric(k$var1.pred), f, size = 4)
  close(f)
}
