#' Fitting ordinal mixed-effects location-scale models (MELS)
#'
#' @description
#' Fit a mixed-effects location-scale model for ordinal outcomes
#' via maximum likelihood. Fixed and random effects structures can be
#' specified separately for both the location
#' (mean of the latent response) and the scale (log variance of the latent
#' error). All random effects are allowed to be correlated.
#'
#' @details
#' \strong{Model.} For observation \eqn{i} in cluster \eqn{j}, the latent response is
#' \deqn{y^*_{ij} = x_{ij}^\top \beta + z_{ij}^\top r_j + \varepsilon_{ij}, \quad \mathrm{Var}(\varepsilon_{ij}) \propto \exp(w_{ij}^\top \tau + o_{ij}^\top v_j),}{y*_ij = x_ij' beta + z_ij' r_j + e_ij,   Var(e_ij) ~ exp(w_ij' tau + o_ij' v_j),}
#' with \eqn{(r_j, v_j) \sim N(0, \Sigma_u)}{(r_j, v_j) ~ N(0, Sigma_u)}. The observed category is
#' \eqn{k} if \eqn{\alpha_{k-1} < y^*_{ij} \le \alpha_k}{alpha_(k-1) < y*_ij <= alpha_k}.
#' For identification, the first threshold is fixed at 0 (the location
#' intercept is estimated instead) and the intercept of the fixed scale part is
#' fixed at 0 (an intercept in \code{fixed_scale} is dropped).
#'
#' \strong{Parametrisation.} The thresholds are parametrised as
#' log-spacings \eqn{\gamma}{gamma}, i.e.
#' \eqn{\alpha = (0, \exp(\gamma_1), \exp(\gamma_1) + \exp(\gamma_2), \dots)}{alpha = (0, exp(gamma_1), exp(gamma_1) + exp(gamma_2), ...)},
#' and \eqn{\Sigma_u}{Sigma_u} via a row-wise log-Cholesky decomposition.
#'
#' \strong{Estimation Methods.}
#' The (log) likelihood is an intractable integral over the random effects space.
#' This integral can be approximated via (adaptive) Gauss-Hermite quadrature (GH),
#' (adaptive) quasi-Monte Carlo integration (QMC) or variational approximations (VA).
#' In VA, the remaining intractable integral is again approximated via GH or QMC.
#' In GH, the number of quadrature points used can be specified separately for
#' the location and scale random effects structure via the arguments \code{nPoints_loc} and \code{nPoints_scale},
#' respectively. In QMC, the number of points can be specified via the argument \code{nQMC}.
#'
#' @param fixed Two-sided formula for the fixed effects of the location,
#'   e.g. \code{y ~ x}. The response must be numeric or a factor; its sorted
#'   unique values define the ordered categories (at least two). Only observed
#'   categories are used.
#' @param random One-sided formula of the form \code{~ <terms> | <cluster>} for
#'   the random effects of the location, e.g. \code{~ x | id}.
#'   Only one grouping variable is allowed.
#' @param fixed_scale One-sided formula for the fixed effects of the scale,
#'   e.g. \code{~ x}. The intercept specified in this formula will automatically be removed
#'   to ensure identifiabilty of the model. If missing, no fixed scale effects are estimated.
#' @param random_scale One-sided formula (with no grouping variable, so without \code{|}) for the random
#'   effects of the scale. Uses the same grouping variable as \code{random}.
#'   Defaults to a random scale intercept (\code{~ 1}).
#' @param data A \code{data.frame} containing all variables of the model.
#' @param link Character specifying the link function. As for now, only \code{"logit"}
#' and \code{"probit"} are available.
#' @param method \code{"GH"} (Gauss-Hermite quadrature) or \code{"QMC"}
#'   (quasi-Monte Carlo). Must be supplied unless \code{VA = TRUE}, in which case
#'   leaving it missing selects extended variational approximation (EVA).
#' @param VA Logical indicating if the log Likelihood should be approximated via
#' variational approximation in combination with the technique specified in 'method'.
#' @param adaptive Logical indicating if the quadrature or QMC points should be
#' centered and scaled around the random effects posterior modes.
#' @param nPoints_loc,nPoints_scale Numeric indicating how many GH quadrature points should be
#' used for each random effect in the location and scale part.
#' @param nQMC Numeric indicating how many QMC points should be used.
#' @param QMCtype Character indicating which method should be used to generate
#' QMC points.
#' See \code{\link[qrng]{ghalton}} and \code{\link[qrng]{sobol}}.
#' @param qrng_args A list containing additional arguments that should be passed to
#' \code{\link[qrng]{ghalton}} or \code{\link[qrng]{sobol}}.
#' @param starting_values Optional numeric vector containing starting values for the model parameters.
#' @param starting_modes Optional numeric matrix containing starting values for the random effects
#' posterior modes (only for adaptive methods).
#' @param starting_Xi Optional numeric vector containing starting values for the variational parameters.
#' @param trust_args Optional list containing additional arguments that should be passed
#' to the trust region optimizer for the inner optimization problem when using
#' adaptive methods. See \code{\link[trust]{trust}}.
#' @param nlminb_ctrl Optional list containing control arguments that should be passed
#' to the (outer) optimizer \code{nlminb} when using GH or QMC methods.
#' See \code{\link[stats]{nlminb}}.
#' @param trustOptim_ctrl Optional list containing additional arguments that should be passed
#' to the trust region optimizer used for variational approximations.
#' See \code{\link[trustOptim]{trust.optim}}.
#' @param pre_optim Optional list containing the number of steps as well as all standard parameters
#' for the Adam pre-optimization (only when using variational approximations).
#' @param trace Logical indicating if for each iteration a brief info should be printed in the
#' console during model fitting.
#' @param inner_mgc_tol,inner_gnorm_tol Numeric indicating the tolerance threshold for the maximum gradient component
#' and the gradient norm that are used to determine successful mode estimation for the random effects in adaptive methods.
#' @returns An object of class 'ordmels', a list containing (among others):
#' \describe{
#'  \item{\code{pl}}{List of parameters on the natural scale (\code{alpha},
#'     \code{beta}, \code{tau}, \code{Sigma_u}, ...).}
#'  \item{\code{info_list}}{Tables with estimates, standard errors, confidence
#'     bounds and Wald tests per parameter block.}
#'  \item{\code{nuisance_list}}{Posterior modes (adaptive) or variational
#'     parameters (VA); \code{NULL} otherwise.}
#'  \item{\code{opt_output}}{Raw output of the optimiser.}
#'  \item{\code{par_gradients}}{The gradients of parameters at the estimate.}
#'  \item{\code{parm_table}}{A \code{data.frame} mapping each element of the
#'     internal parameter vector to its block}
#' }
#'
#' @seealso \code{\link{summary.ordmels}}, \code{\link{sim_ordmels_RIRS}}, \code{\link{covmat}}
#'
#' @examples
#' library(ordmels)
#' set.seed(1234)
#' df <- sim_ordmels_RIRS(n_clusters = 50, ni = 100)$df
#' fit <- ord_mels(
#' fixed = y ~ x,
#' random = ~ x | id,
#' fixed_scale = ~ x,
#' random_scale = ~ x,
#' link = "probit",
#' method = "GH",
#' adaptive = TRUE,
#' data = df,
#' nPoints_loc = 1,
#' nPoints_scale = 1
#' )
#' summary(fit)
#' vcov(fit)[1:5, 1:5]
#' covmat(fit)
#'
#' @export
ord_mels <- function( fixed,
                      random,
                      fixed_scale,
                      random_scale = ~ 1,
                      data,
                      link = c( "logit", "probit" ),
                      method = c( "QMC", "GH" ),
                      VA = FALSE,
                      adaptive = FALSE,
                      nPoints_loc,
                      nPoints_scale,
                      nQMC,
                      QMCtype = c( "ghalton", "sobol" ),
                      qrng_args = NULL,
                      starting_values,
                      starting_modes,
                      starting_Xi,
                      trust_args = NULL,
                      nlminb_ctrl = NULL,
                      trustOptim_ctrl = NULL,
                      pre_optim = list( t_max = 1000, alpha = 0.01, beta_1 = 0.9,
                                        beta_2 = 0.99, epsilon = 1e-8),
                      trace = FALSE,
                      inner_mgc_tol = 1e-3,
                      inner_gnorm_tol = 1e-3
                      ) {

  # --------------------------------------
  # Argument- Checks
  # --------------------------------------

  t1 <- Sys.time( )

  if ( missing( data ) || !is.data.frame( data ) ) {
    stop( "'data' must be a data.frame" )
  }

  if ( missing( method ) ) {
    if ( VA ) {
      method <- "EVA"
      EVA <- TRUE
    } else {
      stop( "`method` must be provided as 'QMC' or 'GH', except when Using (extended) variational Approximations" )
    }
  } else {
    method <- match.arg( method )
    EVA <- FALSE
  }

  if ( !is.logical( adaptive ) || ( length( adaptive ) != 1 ) ) {
    stop( "`adaptive` must be logical with length 1" )
  }

  if ( !is.logical( VA ) || ( length( VA ) != 1 ) ) {
    stop( "`VA` must be logical with length 1" )
  }

  methodlist <- list(
    method = method,
    adaptive = adaptive,
    VA = VA
  )

  if ( method == "GH" ) {

    if ( missing( nPoints_loc ) || length( nPoints_loc ) != 1 || !is.numeric( nPoints_loc ) || is.na( nPoints_loc ) || nPoints_loc <= 0 ) {
      stop( "'nPoints_loc' must be provided as a single positive numeric value for GH-methods")
    }

    if ( missing( nPoints_scale ) || length( nPoints_scale ) != 1 || !is.numeric( nPoints_scale ) || is.na( nPoints_scale ) || nPoints_scale <= 0 ) {
      stop( "'nPoints_scale' must be provided as a single positive numeric value for GH-methods")
    }

    if ( !missing( QMCtype ) || !missing( nQMC ) || !missing( qrng_args ) ) {
      warning( "`QMCtype`, `nQMC`, `qrng_args` will be ignored when using GH-methods" )
    }

    methodlist$nPoints_loc <- nPoints_loc
    methodlist$nPoints_scale <- nPoints_scale

    nQMC <- QMCtype <- NULL

  } else if ( method == "QMC" ) {

    if ( missing( nQMC ) || length( nQMC ) != 1 || !is.numeric( nQMC ) || is.na( nQMC ) || nQMC <= 0 ) {
      stop( "'nQMC' must be provided as a single positive numeric value for QMC-methods" )
    }

    if ( missing( QMCtype ) ) {
      stop( "`QMCtype` must be provided as either 'ghalton' or 'sobol' for QMC-methods" )
    }

    if ( !missing( nPoints_loc ) || !missing( nPoints_scale )  ) {
      warning( "`nPoints_loc`, `nPoints_scale` will be ignored when using QMC-methods" )
    }

    methodlist$nQMC <- nQMC

    nPoints_loc <- nPoints_scale <- NULL

  } else if ( method == "EVA"  ) {

    if ( !missing( QMCtype ) || !missing( nQMC ) || !missing( qrng_args ) ) {
      warning( "`QMCtype`, `nQMC` and `qrng_args` will be ignored when using method 'EVA'" )
    }

    if ( !missing( nPoints_loc ) || !missing( nPoints_scale ) ) {
      warning( "`nPoints_loc` and `nPoints_scale` will be ignored when using method 'EVA'" )
    }

  }

  if ( VA ) {

    if ( !is.null( trust_args ) || !is.null( nlminb_ctrl ) ) {
      warning( " `trust_args` and `nlminb_ctrl` will be ignored when using VA-methods" )
    }

    if ( adaptive ) {
      stop("Adaptive GH and QMC methods are not available when using Variational Approximations (VA)")
    }

    if ( !is.null( nlminb_ctrl ) ) {
      warning( "'nlminb_ctrl' will be ignored when using Variational Approximations (VA)" )
    }

    trustOptim_ctrl <- makecheck_trustOptim_ctrl( trustOptim_ctrl = trustOptim_ctrl, trace = trace, EVA = EVA )
    if ( !is.list( pre_optim ) ) { stop( "`pre_optim` must be a list" ) }
    pre_optim_default <- eval( formals( sys.function() )$pre_optim )
    pre_optim <- utils::modifyList( pre_optim_default, pre_optim )
    pre_optim <- check_preoptim_args( pre_optim )

  } else {

    if ( adaptive ) {
      trust_args <- makecheck_trustargs( trust_args )
    }

    if ( trace ) {
      nlminb_ctrl$trace <- 1
    }

    if ( !is.null( trustOptim_ctrl ) ) {
      warning( "`trustOptim_ctrl` will be ignored when not using VA-Methods" )
    }

  }

  if ( missing( link ) ) {
    stop( "`link` must be provided" )
  }

  if ( ( !is.numeric( inner_mgc_tol ) ) | ( length( inner_mgc_tol ) > 1 ) ) {
    stop( "`inner_mgc_tol` must be a single numeric value" )
  }


  link <- match.arg( link )

  # make sure random and fixed are valid formulas
  fixed <- stats::as.formula( fixed )
  random <- stats::as.formula( random )
  if ( missing( fixed_scale ) ) {
    fixed_scale <- ~ 0
  } else {
    fixed_scale <- stats::as.formula( fixed_scale )
  }
  random_scale <- stats::as.formula( random_scale )

  # --------------------------------------
  # NA- handling
  # --------------------------------------

  # get rid of all NAs
  all_vars <- c(
    all.vars( fixed ),
    all.vars( random ),
    all.vars( fixed_scale ),
    all.vars( random_scale )
    )
  all_vars <- unique( all_vars )

  complete_cases <- stats::complete.cases( data[ , all_vars ] )
  n_omitted <- sum( !complete_cases )

  if ( n_omitted > 0 ) {
    message( n_omitted, " observations had missing data and were removed\n\n")
  }

  data <- data[ complete_cases, ]

  if ( nrow( data ) == 0 ) {
    stop( "all observations have missing values" )
  }

  # --------------------------------------
  # Build target and model matrices
  # --------------------------------------

  # extract target and make sure there is only one target
  target <- fixed[[ 2 ]]

  if ( length( target ) > 1 ) {
    stop( "Only one target variable should be specified in 'fixed'" )
  }

  y <- data[ , as.character( target ) ]

  y <- as.numeric( y )

  categ <- sort( unique( y ), decreasing = F )
  n_categ <- length( categ )

  # make y the indexes of categ (1st, 2nd, ..., ) categ
  y <- match( y, categ )

  if ( n_categ < 2 ) {
    stop( "Target must have at least two unique values")
  }

  if ( n_categ > 10 ) {
    warning( "Target Variable has more then 10 unique values. ",
         "Are you sure you want to treat it as ordinal?")
  }

  n_gamma <- n_categ - 2

  # extract Model matrix for predictors, no intercept
  X <- stats::model.matrix( fixed, data = data )
  names_beta <- colnames( X )
  X <- as.matrix( X )
  if ( ncol( X ) == 0 ) {
    stop("Atleast one Predictor (i. e. an Intercept) must be included in fixed location")
  }

  # extract cluster ids and make sure only one is provided
  #id <- random[[ 2 ]][[ 3 ]]
  if ( random[[2]][[1]] != '|' ) {
    stop( "'random' must be a formula of form ~ <random_effects> | <cluster_id>")
  }

  id <- random[[ 2 ]][[ 3 ]]

  if ( length( id ) > 1 ) {
    stop( "Only one cluster-id-Variable should be provided in 'random'" )
  }

  group_name <- as.character( random[[ 2 ]][[ 3 ]] )

  id <- data[ , as.character( id ) ]

  # create Model Matrix for location random effects
  Z <- stats::model.matrix( stats::as.formula( call( "~", random[[ 2 ]][[ 2 ]] ) ), data = data )


  # create Model Matrix for scale fixed effects
  W <- stats::model.matrix( fixed_scale, data = data )
  names_tau <- colnames( W )
  names_tau <- names_tau[ names_tau != "(Intercept)" ]

  if ( is.null( names_tau ) ) {
    names_tau <- character( 0 )
  }

  # remove Intercept
  W <- W[ , names_tau, drop = F ]
  W <- as.matrix( W )

  if ( "|" %in% all.names( random_scale ) ) {
    stop( "'random_scale' must be a formula of form ~ <random_effects>" )
  }
  O <- stats::model.matrix( random_scale, data = data )

  # --------------------------------------
  # Last preparations
  # --------------------------------------

  # make parm_table
  parm_table <- make_parm_table( X = X, Z = Z, W = W, O = O, n_gamma = n_gamma )

  n_par <- nrow( parm_table )

  n_fixef <- (n_gamma) + ncol( X ) + ncol( W )

  # make list of model matrices for clusters
  clusters <- unique( id )
  N <- length( clusters )

  n_r <- ncol( Z )
  n_v <- ncol( O )
  n_u <- n_r + n_v
  if ( n_r < 1 || n_v < 1 ) {
    stop( "atleast an Intercept must be estimated for both random location and random scale" )
  }

  Xis <- Zis <- Wis <- Ois <- yis <- vector( "list", N )

  clust_bool_ind <- vector( "list", N )

  for ( i in 1:N ) {

    clust_bool_ind[[ i ]] <- id == clusters[ i ]

    Xis[[ i ]] <- X[ clust_bool_ind[[ i ]], , drop = F ]
    Zis[[ i ]] <- Z[ clust_bool_ind[[ i ]], , drop = F ]
    Wis[[ i ]] <- W[ clust_bool_ind[[ i ]], , drop = F ]
    Ois[[ i ]] <- O[ clust_bool_ind[[ i ]], , drop = F ]
    yis[[ i ]] <- y[ clust_bool_ind[[ i ]] ]

  }

  n_level1 <- length( y )

  if ( method == "GH" || method == "QMC" ) {

    n_r <- ifelse( VA, 1, n_r )
    n_v <- ifelse( VA, 1, n_v )

    pts_list <- make_pts_list(
      method = method,
      n_r = n_r,
      n_v = n_v,
      nPoints_loc = nPoints_loc,
      nPoints_scale = nPoints_scale,
      nQMC = nQMC,
      QMCtype = QMCtype,
      qrng_args = qrng_args
    )
  } else {
    pts_list <- NULL
  }


  # for cpp:
  if ( link == "logit" ) {
    le_int <- 0
  } else if ( link == "probit" ) {
    le_int <- 1
  }

  # --------------------------------------
  # Estimate
  # --------------------------------------

  if ( missing( starting_values ) ) {

    parm <- c( rep( -1.5, n_gamma ), 1.5, rep( 0, n_par - ( n_gamma ) - 1 ) )

  } else {

    if ( ( !is.numeric( starting_values ) )  || length( starting_values ) != n_par ) {
      stop( "length of 'starting_values' must match the number of parameters
           that need to be estimated." )
    }
    parm <- starting_values

  }

  ADFunptr <- make_ADTapeSet(
    startparm = parm,
    n_gamma,
    Xis,
    Zis,
    Wis,
    Ois,
    yis,
    le_int,
    adaptive = adaptive,
    va = VA,
    eva = EVA
  )

  if ( VA ) {

    n_Sigma <- sum( parm_table$type == "Sigma_u")
    n_Xi_j <- ( n_u + n_Sigma )
    n_Xi <- N * ( n_Xi_j )

    if ( missing( starting_Xi ) ) {
      Xi_parm <- c( numeric( n_Xi ), parm )
    } else {
      if ( !is.numeric( starting_Xi ) || length( starting_Xi ) != n_Xi ) {
        stop( "`starting_Xi` is either not numeric or does not have appropriate length" )
      }
      Xi_parm <- c( starting_Xi, parm )
    }


    if ( EVA ) {

      obj <- make_Opt_Fun_simple(
        func = eval_eva
      )

      obj$fn <- eval_nll_eva

      Xi_parm <- preoptimize_eva( parm = Xi_parm, xptr = ADFunptr, trace = trace,
                                  t_max = pre_optim$t_max, alpha = pre_optim$alpha,
                                  beta_1 = pre_optim$beta_1, beta_2 = pre_optim$beta_2,
                                  epsilon = pre_optim$epsilon )

      opt_out <- trustOptim::trust.optim(
        x = Xi_parm, fn = obj$fn, gr = obj$gr, hs = obj$he,
        method = "Sparse", control = trustOptim_ctrl,
        xptr = ADFunptr
      )

    } else {

      obj <- make_Opt_Fun_simple(
         func = eval_gh_qmc_va
      )

      obj$fn <- eval_nll_gh_qmc_va

      Xi_parm <- preoptimize_va( parm = Xi_parm, pts = pts_list$pts,
                                 log_a = pts_list$log_wgh,
                                 xptr = ADFunptr, trace = trace,
                                 t_max = pre_optim$t_max, alpha = pre_optim$alpha,
                                 beta_1 = pre_optim$beta_1, beta_2 = pre_optim$beta_2,
                                 epsilon = pre_optim$epsilon )

      opt_out <- trustOptim::trust.optim(
        x = Xi_parm, fn = obj$fn, gr = obj$gr, hs = obj$he,
        method = "Sparse", control = trustOptim_ctrl,
        pts = pts_list$pts,
        log_a = pts_list$log_wgh,
        xptr = ADFunptr
      )
    }

    nll <- opt_out$fval

    par <- opt_out$solution[ ( n_Xi + 1 ):length( opt_out$solution ) ]

    par_grad <- opt_out$gradient[ ( n_Xi + 1 ):length( opt_out$gradient ) ]

    par_nhessian <- opt_out$hessian

    converged <- T
    if( opt_out$status != "Success" ) {
      mgc <- max( abs( opt_out$gradient ) )
      if ( mgc > 1e-5 ) {
        warning( "mgc for parameters was larger then 1e-5, namely: ", mgc )
        converged <- F
      }
      gnorm <- sqrt( sum( opt_out$gradient^2 ) )
      if ( gnorm > 1e-5 ) {
        warning( "gradient norm for parameters was larger then 1e-5, namely: ", gnorm )
        converged <- F
      }
    }

    nuisance_list <- list(
      Xi = opt_out$solution[ 1:n_Xi ]
    )

  } else {

    if ( adaptive ) {

      if ( missing( starting_modes ) ) {

        modes <- matrix( 0, nrow = N, ncol = n_u )

      } else {

        if ( !is.matrix( starting_modes ) || nrow( starting_modes ) != N || ncol( starting_modes ) != n_u  ) {
          stop( "'starting_modes' must be a matrix with N rows and the number of columns equaling the number of random effects" )
        } else {
          modes <- starting_modes
        }

      }

      # make opt functin
      obj <- make_Opt_Fun(
        func = eval_adaptive,
        argslist = list(
          nuisance_list = list(
            modes = modes
          ),
          pts_list = pts_list,
          ADFunptr = ADFunptr,
          trust_args = trust_args,
          inner_mgc_tol = inner_mgc_tol,
          inner_gnorm_tol = inner_gnorm_tol,
          trace = trace
        ),
        trace = trace
      )

      opt_out <- stats::nlminb( start = parm, objective = obj$fn,
                                gradient = obj$gr, control = nlminb_ctrl )

      nuisance_list <- obj$nuisance_list( opt_out$par )

    } else {

      obj <- make_Opt_Fun_simple(
        func = eval_gh_qmc_nonadapt
      )

      opt_out <- stats::nlminb( start = parm, objective = obj$fn,
                                gradient = obj$gr,
                                pts = pts_list$pts,
                                log_a = pts_list$log_wgh,
                                xptr = ADFunptr,
                                control = nlminb_ctrl )


      nuisance_list <- NULL

    }

    converged <- ifelse( opt_out$convergence == 0, T, F )
    nll <- opt_out$objective
    par <- opt_out$par

    if ( adaptive ) {

      par_grad <- obj$gr( par )
      par_nhessian <- nloptr::nl.jacobian( par, fn = obj$gr )

    } else {

      grad_hess_list <- eval_hess_gh_qmc_nonadapt( par, pts = pts_list$pts,
                             log_a = pts_list$log_wgh,
                             xptr = ADFunptr )

      par_grad <- grad_hess_list$gradient
      par_nhessian <- grad_hess_list$hessian

    }

  }

  if ( trace ) {
    if ( converged ) {
      message( "Converged" )
    }
  }
  if ( !converged ) {
    warning( "Non-Convergence!!!" )
  }

  pl <- make_parm_list( par, parm_table )
  parm_transf <- c( pl$gamma, pl$beta, pl$tau )
  for ( i in parm_table[ parm_table$type == "Sigma_u", ]$idx ) {
    parm_transf[ i ] <- pl$Sigma_u[ parm_table$pos1[ i ], parm_table$pos2[ i ] ]
  }

  SEs <- rep( NA, n_par )
  VC <- NULL

  tryCatch( {

    if ( VA ) {

      VC_raw <- compute_VC_va( N = N, n_Xi_j = n_Xi_j, n_Xi = n_Xi,
                               n_par = n_par, hessian = opt_out$hessian )

    } else {

      VC_raw <- solve( par_nhessian )

    }


    VC_raw <- make_pd( VC_raw )
    #VC_raw <- Matrix::nearPD( VC_raw )

    delta_jac <- jacobian_trasformations( parm = parm, gamma = pl$gamma,
                                          q = n_u, L = pl$L, beta = pl$beta,
                                          tau = pl$tau )

    VC <- delta_jac %*% VC_raw %*% t( delta_jac )

    #VC <- make_pd( VC )

    SEs <- suppressWarnings( sqrt( diag( VC ) ) )

    if ( any( is.na( SEs ) ) ) {
      stop( "Not all diagonal Elements in VC are positive!" )
    }

  }, error = function( e ) {

    warning( "VarCorr of estimates could not be generated: ", e$message )
    warning( "no standard errors can be provided for estimates" )

    SEs <<- rep( NA, n_par )
    VC <<- NULL

  })

  names_loc <- paste0( "loc:", colnames( Z ) )
  names_scale <- paste0( "scale:", colnames( O ) )
  if ( n_gamma == 0 ) {
    names_gamma <- character( 0 )
  } else { names_gamma <- paste0( "gamma", seq_len( n_gamma ) ) }


  xnames <- c( names_gamma,
                names_beta, names_tau,
               names_loc,
               names_scale  )
  info_list <- list()
  for ( parname in unique( parm_table$type ) ) {
    info_list[[ parname ]] <- make_output_table(
      parm_transf = parm_transf, SEs = SEs,
      parm_table = parm_table,
      varname = parname,
      xnames = xnames
    )
  }

  ## Standard errors bei parmtable mit ausgeben?
  # bei parm_table dann die Names mit reinpacken
  names( pl$beta ) <- names_beta
  names( pl$tau ) <- names_tau

  names_Sigma <- paste0( "cov_", info_list$Sigma_u$x1, "_", info_list$Sigma_u$x2 )

  coef_names <- c(
    names_gamma,
    paste0( "loc:", names_beta ),
    if ( length( names_tau ) > 0 ) { paste0( "scale:", names_tau ) } else { names_tau },
    names_Sigma
  )

  colnames( pl$Sigma_u ) <- rownames( pl$Sigma_u ) <- c( names_loc, names_scale )
  if ( !is.null( VC ) ) {
      rownames( VC ) <- colnames( VC ) <- coef_names
  }

  coeffic <- stats::setNames( parm_transf, coef_names )

  ll <- -nll
  AIC <- -2 * ll + 2 * n_par
  BIC <- -2 * ll + log( n_level1 ) * n_par

  t2 <- Sys.time( )
  time_secs <- as.numeric( as.numeric( difftime( t2, t1, units = "secs" ) ) )

  return(
    structure(
      list(
        call = match.call(),
        formulas = list(
          fixed = fixed,
          random = random,
          fixed_scale = fixed_scale,
          random_scale = random_scale
        ),
        converged = converged,
        time_secs = time_secs,
        link = link,
        method = methodlist,
        nobs = n_level1,
        ngroups = N,
        group_name = group_name,
        n_categ = n_categ,
        logLik = ll,
        AIC = AIC,
        BIC = BIC,
        pl = pl,
        info_list = info_list,
        opt_output = opt_out,
        coefficients = coeffic,
        vcov = VC,
        npar = n_par,
        nuisance_list = nuisance_list,
        par_gradients = par_grad,
        parm_table = parm_table
      ), class = "ordmels"
    )
  )

}
