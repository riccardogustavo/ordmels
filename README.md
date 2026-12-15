# ordmels

<!-- badges: start -->
<!-- badges: end -->

**ordmels** fits **ordinal mixed-effects location-scale (MELS) models** by
maximum likelihood. The model allows random effects in both the *location*
(the mean of the latent response) and the *scale* (the log variance of the 
latent response). All random effects may be correlated.

All derivatives (gradients and Hessians) are computed exactly via
**algorithmic differentiation with [CppAD](https://github.com/coin-or/CppAD)**
(see [Acknowledgements](#acknowledgements)).

> **Status:** This package is under active development.

## Features

- Ordinal outcomes with any number of categories, including binary outcomes as a special case.
- Logit and probit link.
- Several methods to approximate the marginal likelihood:
  - Gauss–Hermite quadrature (`method = "GH"`)
  - Quasi-Monte Carlo integration (`method = "QMC"`, Halton or Sobol points)
  - adaptive versions of both GH and QMC (`adaptive = TRUE`)
  - variational approximations (`VA = TRUE`), optionally combined with GH or
    QMC, and extended variational approximations (EVA; `VA = TRUE` without
    `method`)
- `summary()`, `coef()`, `vcov()`, `logLik()`, `nobs()` methods, and a
  simulation function for a random intercept-random slope model (in location and scale) `sim_ordmels_RIRS()`.

## Installation

```r
# install.packages("remotes")
remotes::install_github("richardwoermann/ordmels")
```

The package contains C++20 code, so a working compiler toolchain is required.

## The model

For observation $i$ in cluster $j$, the outcome is mapped to a continuous latent variable $\tilde{y}_{ij}$ via a set of ascending thresholds $\alpha$. Both the latent continuous outcome and its residual variance are identified in terms of their own linear mixed effects model:

$$
\tilde{y}_{ij} = \mathbf{x}_{ij}^\top \boldsymbol\beta + \mathbf{z}_{ij}^\top \mathbf{r}_j + \varepsilon_{ij}
$$

with 

$$
\mathrm{Var}\left(\varepsilon_{ij}\right) = \sigma^2_{\varepsilon_{ij}} = c \cdot \exp \left(\mathbf{w}^\top_{ij}\boldsymbol{\tau} + \mathbf{o}_{ij}^\top\mathbf{v}_j \right)
$$

with $(\mathbf{r}_j^\top, \mathbf{v}_j^\top)^\top \sim N(\mathbf{0}, \boldsymbol\Sigma)$, where $c = 1$ for the probit and $c = \pi^2/3$ for the logit link.

| Argument       | Part of the model                         | Example        |
|----------------|-------------------------------------------|----------------|
| `fixed`        | location, fixed effects $\boldsymbol\beta$ | `y ~ x`        |
| `random`       | location, random effects $\mathbf{r}_j$ and cluster id | `~ 1 + x \| id` |
| `fixed_scale`  | scale, fixed effects $\boldsymbol\tau$    | `~ x`          |
| `random_scale` | scale, random effects $\mathbf{v}_j$      | `~ 1 + x`      |

## Example

```r
library(ordmels)

set.seed(1234)
dat <- sim_ordmels_RIRS(n_clusters = 150, ni = 30)

fit <- ord_mels(
  fixed        = y ~ x,
  random       = ~ 1 + x | id,
  fixed_scale  = ~ x,
  random_scale = ~ 1 + x,
  data         = dat,
  link         = "probit",
  method       = "QMC",
  adaptive     = TRUE,
  nQMC         = 2000,
  QMCtype      = "ghalton"
)

summary(fit)
```

Other estimation methods only need different arguments, for example:

```r
# adaptive Gauss-Hermite quadrature
ord_mels(..., method = "GH", adaptive = TRUE, nPoints_loc = 5, nPoints_scale = 5)

# Variational approximations with Gauss-Hermite quadrature
ord_mels(..., method = "GH", VA = TRUE, nPoints_loc = 5, nPoints_scale = 5)
```

See `?ord_mels` for all arguments.

## Acknowledgements

This package strongly relies on **CppAD** by Bradley M. Bell, a
C++ library for algorithmic differentiation. The CppAD headers are included in
`inst/include` and are distributed under their original license
(EPL-2.0, with GPL-2.0-or-later as secondary license).

If you use this package, please also cite CppAD:

> Bell, B. M. (2026). *CppAD: a package for C++ algorithmic differentiation*
> (Version 20260430). <http://www.coin-or.org/CppAD>

```bibtex
@misc{bell_cppad_2026,
  title  = {{CppAD}: a package for {C}++ algorithmic differentiation (20260430)},
  author = {Bell, Brad},
  year   = {2026},
  month  = apr,
  url    = {http://www.coin-or.org/CppAD}
}
```

The package further builds on [Rcpp](https://CRAN.R-project.org/package=Rcpp),
[RcppEigen](https://CRAN.R-project.org/package=RcppEigen),
[trustOptim](https://CRAN.R-project.org/package=trustOptim),
[trust](https://CRAN.R-project.org/package=trust),
[qrng](https://CRAN.R-project.org/package=qrng) and
[fastGHQuad](https://CRAN.R-project.org/package=fastGHQuad).

## References

- Hedeker, D., Demirtas, H., & Mermelstein, R. J. (2009). A mixed ordinal
  location scale model for analysis of ecological momentary assessment (EMA)
  data. *Statistics and Its Interface, 2*(4), 391–401.
  <https://doi.org/10.4310/SII.2009.v2.n4.a1>
- González, J., Tuerlinckx, F., De Boeck, P., & Cools, R. (2006). Numerical
  integration in logistic-normal models. *Computational Statistics & Data
  Analysis, 51*(3), 1535–1548. <https://doi.org/10.1016/j.csda.2006.05.003>
- Stringer, A. (2025). Exact gradient evaluation for adaptive quadrature
  approximate marginal likelihood in mixed models for grouped data.
  *Statistics and Computing, 35*, 4. <https://doi.org/10.1007/s11222-024-10536-z>
- Ormerod, J. T., & Wand, M. P. (2012). Gaussian variational approximate
  inference for generalized linear mixed models. *Journal of Computational and
  Graphical Statistics, 21*(1), 2–17. <https://doi.org/10.1198/jcgs.2011.09118>
- Korhonen, P., Hui, F. K. C., Niku, J., & Taskinen, S. (2023). Fast and
  universal estimation of latent variable models using extended variational
  approximations. *Statistics and Computing, 33*, 26.
  <https://doi.org/10.1007/s11222-022-10189-w>

