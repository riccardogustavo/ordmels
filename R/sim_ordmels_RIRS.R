#' Simulate data from an ordinal Random Intercept-Random Slope MELS with one predictor
#'
#' @description
#' Simulate data from a Random Intercept-Random Slope mixed-effects location-scale (MELS)
#' cumulative link model with ordinal outcome
#' \code{y} and a single predictor \code{x}.
#'
#' @param n_clusters Positive integer indicating the number of clusters.
#' @param ni Positive integer indicating the number of observations per cluster.
#' Data are always simulated in a balanced way, so that each cluster has the exact
#' same number of observations.
#' @param xdist Specifies if predictor values should be drawn from a \code{"uniform"} or \code{"normal"}
#' distribution. Defaults to \code{"uniform"}.
#' @param xmin,xmax Distribution parameters for x when \code{xdist = "uniform"}.
#' @param xmean,xsd Distribution parameters for x when \code{xdist = "normal"}.
#' @param beta Numeric vector of length two, specifying the fixed location weights for the intercept and \code{x}.
#' @param tau Numeric of length one specifying the fixed scale weight for \code{x}.
#' @param gamma Numeric vector specifying the log differences between consecutive thresholds
#' (the first threshold is fixed at 0). The response has \code{length(gamma) + 2} categories;
#' \code{gamma = numeric(0)} yields a binary response.
#' @param Sigma_u 4x4 Covariance matrix for the random effects, ordered as follows: location intercept,
#' location weight for \code{x}, scale intercept, scale weight for \code{x}.
#' @param plot Logical indicating if a table for the outcome should be printed in the console
#' and if the outcome should be plotted (barplot).
#' @param link As for now, only the \code{"probit"} -link is available in this function.
#' @returns A \code{list} containing a \code{data.frame} with columns \code{id} (cluster), \code{y} (ordinal
#' outcome, coded 1, ..., K), \code{x} (predictor) and \code{y_star} (latent response). It also includes
#' a \code{matrix} containing the (true) random effects for each cluster.
#' @examples
#' library(ordmels)
#' d <- sim_ordmels_RIRS()
#' head(d$df)
#' head(d$ranef)
#' @export
sim_ordmels_RIRS <- function( n_clusters = 150, ni = 30,
                              xdist = c( "uniform", "normal" ),
                              xmin = 0, xmax = 7,
                             xmean = 3.38, xsd = 2.10,
                             beta = c( 2.20, 0.06 ),
                             tau = -0.12,
                             gamma = c( -0.12, -0.42, 0.23, 0.44, 0.61 ),
                             Sigma_u = matrix(
                               data = c(
                                 4.56, 0.07, 0.59, 0.08,
                                 0.07, 0.05, 0.00, 0.02,
                                 0.59, 0.00, 1.53, -0.16,
                                 0.08, 0.02, -0.16, 0.09
                               ),
                               nrow = 4, ncol = 4,
                               byrow = TRUE
                             ),
                             plot = FALSE,
                             link = c( "probit" )

) {


  if ( !is.logical( plot ) || length( plot ) != 1 ) {
    stop( "plot must be logical with length 1" )
  }

  link <- match.arg( link, "probit" )

  if ( !is.matrix( Sigma_u ) || ncol( Sigma_u ) != nrow( Sigma_u ) || ncol( Sigma_u ) != 4 ) {
    stop( "Sigma_u must be a matrix of dimension 4x4" )
  }

  if ( missing( xdist ) ) {
    xdist <- "uniform"
  }
  xdist <- match.arg( xdist, c( "uniform", "normal" ) )

  if ( xdist == "normal" ) {

    if ( !is.numeric( xmean ) || length( xmean ) > 1 || !is.finite( xmean ) ) {
      stop( "xmean must be numeric with length 1" )
    }

    if ( !is.vector( xsd ) || !is.numeric( xsd ) || length( xsd ) > 1 || !is.finite( xsd ) || !( xsd > 0 ) ) {
      stop( "xsd must be numeric with length 1 and must be greater than zero" )
    }

    xnormal <- TRUE

  } else {

    if ( !is.numeric( xmin ) || length( xmin ) > 1 || !is.finite( xmin ) ) {
      stop( "xmin must be numeric with length 1" )
    }

    if ( !is.numeric( xmax ) || length( xmax ) > 1 || !is.finite( xmax ) ) {
      stop( "xmax must be numeric with length 1" )
    }

    xnormal <- FALSE

  }

  if ( !is.vector( gamma ) || !is.numeric( gamma ) || any( !is.finite( gamma ) ) ) {
    stop( "gamma must be a numeric vector" )
  }

  if( !is.vector( beta ) || !is.numeric( beta ) || any( !is.finite( beta ) ) || length( beta ) != 2 ) {
    stop( "beta must be a numeric vector of length 2 " )
  }

  if ( !is.numeric( tau ) || length( tau ) != 1 || !is.finite( tau ) ) {
    stop( "tau must be numeric of length 1" )
  }

  if ( !is.numeric( n_clusters ) || length( n_clusters ) != 1 || !is.finite( n_clusters ) || n_clusters < 2 ) {
    stop( "n_clusters must be numeric of length one and cannot be smaller than 2" )
  }

  if ( !is.numeric( ni ) || length( ni ) != 1 || !is.finite( ni ) || ni < 1 ) {
    stop( "ni must be numeric of length 1 and cannot be smaller than 1" )
  }

  n_clusters <- round( n_clusters, 0 )
  ni <- round( ni, 0 )

  alpha <- c( 0, cumsum( exp( gamma  ) ) )

  n_alpha <- length( alpha )

  X <- numeric( 0 )
  y_star <- numeric( 0 )

  ranef <- mvtnorm::rmvnorm( n = n_clusters, mean = rep( 0, 4 ), sigma = Sigma_u )
  r <- ranef[ , 1:2 ]
  v <- ranef[ , 3:4, drop = F ]
  id <- numeric( 0 )

  for ( j in 1:n_clusters ) {

    id <- c( id, rep( j, times = ni ) )
    Xj <- matrix( c( rep( 1, times = ni ), rep( NA, times = ni ) ),
                      ncol = 2, nrow = ni, byrow = F )
    if ( xnormal ) {
      Xj[ , 2 ] <- stats::rnorm( n = ni, mean = xmean, sd = xsd )
    } else {
      Xj[ , 2 ] <- stats::runif( n = ni, min = xmin, max = xmax )
    }

    Zj <- Oj <- Xj
    Wj <- Xj[ , 2, drop = F ]
    y_star_sd <- exp( 0.5 * ( ( Wj  %*% tau ) + ( Oj %*% v[ j, ] ) ) )
    res_star_i <- stats::rnorm( n = ni, mean = 0, sd = y_star_sd )
    y_star <- c( y_star, Xj %*% beta + Zj %*% r[ j,  ] + res_star_i )
    X <- rbind( X, Xj )

  }

  y <- findInterval( y_star, alpha, left.open = TRUE ) + 1

  n_intended_categories <- length( gamma ) + 2
  n_filled_categories <- length( unique( y ) )
  if ( n_filled_categories != n_intended_categories ) {
    warning( "some of the intended ", n_intended_categories, " categories are never observed!
             The number of observed categories is ", n_filled_categories )
  }

  if ( plot ) {

    print( table( y ) )

    tryCatch({

      graphics::barplot( height = table( factor( y, levels = 1:( n_alpha + 1 ) ) ), names.arg = 1:( n_alpha + 1 ) )

    }, error = function(e) {

      message( e$message )

    })

  }

  df <- data.frame(
    id = id,
    y = y,
    x = X[ , 2 ],
    y_star = y_star
    )

  return( list(
    df = df,
    ranef = ranef
    )
  )

}
