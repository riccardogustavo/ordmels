#' Summarize an ordmels fit
#'
#' @param object A fitted model object of class \code{ordmels}.
#' @param x An object of class \code{summary.ordmels}.
#' @param digits Number of significant digits to print.
#' @param signif.stars Logical; print significance stars?
#' @param ... Currently not used.
#' @returns An object of class \code{summary.ordmels}, printed via its print method.
#' @exportS3Method summary ordmels
summary.ordmels <- function( object, ... ) {

  tabs <- object$info_list
  S    <- object$pl$Sigma_u

  to_coefmat <- function( tab ) {
    m <- as.matrix( tab[ , c( "estimate", "SE", "zval", "pval" ) ], drop = F )
    dimnames( m ) <- list( tab$x, c( "Estimate", "Std. Error", "z value", "Pr(>|z|)" ) )
    m
  }

  vc_table <- function( prefix ) {
    idx <- startsWith( rownames( S ), prefix )
    v   <- diag( S )[ idx ]
    data.frame(
      Groups     = c( object$group_name, rep( "", length( v ) - 1 ) ),
      Name       = sub( prefix, "", names( v ), fixed = TRUE ),
      Variance   = unname( v ),
      `Std.Dev.` = sqrt( unname( v ) ),
      check.names = FALSE
    )
  }

  if ( object$n_categ >= 3 ) {
    thresholds <- to_coefmat( tabs$gamma )[ , 1:2, drop = FALSE ]
  } else {
    thresholds <- NULL
  }

  if ( !is.null( tabs$tau ) ) {
    scale <- to_coefmat( tabs$tau )
  } else {
    scale <- NULL
  }

  out <- list(
    call       = object$call,
    link       = object$link,
    method     = object$method,
    converged  = object$converged,
    nobs       = object$nobs,
    ngroups    = object$ngroups,
    group_name = object$group_name,
    n_categ    = object$n_categ,
    fit_stats  = c( logLik = object$logLik,
                    AIC = object$AIC, BIC = object$BIC),
    vc_loc     = vc_table( "loc:" ),
    vc_scale   = vc_table( "scale:" ),
    corr       = stats::cov2cor( S ),
    location   = to_coefmat( tabs$beta ),
    scale      = scale,
    thresholds = thresholds
  )

  structure( out, class = "summary.ordmels" )
}

#' @importFrom stats logLik
#' @export
logLik.ordmels <- function( object, ... ) {
  return(
      structure(
        object$logLik,
        df    = object$npar,
        nobs  = object$nobs,
        class = "logLik"
      )
  )
}

#' @importFrom stats nobs
#' @export
nobs.ordmels <- function( object, ... ) {
  return( object$nobs )
}

#' @rdname summary.ordmels
#' @exportS3Method print summary.ordmels
print.summary.ordmels <- function( x,
                                   digits = max( 3L, getOption( "digits" ) - 3L ),
                                   signif.stars = getOption( "show.signif.stars" ),
                                   ... ) {

  cat( "Ordinal mixed-effects location-scale model\n" )
  cat( "Link:", x$link, "\n" )
  cat( "Estimation:", format_method( x$method ), "\n\n" )

  cat( "Call:\n" )
  print( x$call )
  cat( "\n" )

  print( round( x$fit_stats, 1 ) )
  cat( "\nNumber of obs: ", x$nobs, ", groups:  ", x$group_name, ", ", x$ngroups, "\n", sep = "" )

  cat( "\nNumber of categories in response:", x$n_categ, "\n" )

  if ( !is.null( x$thresholds ) ) {
    cat( "\nThresholds (log-spacings):\n" )
    stats::printCoefmat( x$thresholds, digits = digits, cs.ind = 1:2,
                  tst.ind = integer( 0 ), has.Pvalue = FALSE )
  }

  cat( "\nLocation model (random effects):\n" )
  print( x$vc_loc, digits = digits, row.names = FALSE )

  cat( "\nLocation model (fixed effects):\n" )
  stats::printCoefmat( x$location, digits = digits, signif.stars = signif.stars,
                has.Pvalue = TRUE, signif.legend = FALSE )

  cat( "\nScale model (random effects):\n" )
  print( x$vc_scale, digits = digits, row.names = FALSE )

  if ( !is.null( x$scale ) ) {
    cat( "\nScale model (fixed effects):\n" )
    stats::printCoefmat( x$scale, digits = digits, signif.stars = signif.stars,
                  has.Pvalue = TRUE, signif.legend = FALSE )
  }


  has_stars <- function( m ) { !is.null(m) && any( m[ , "Pr(>|z|)" ] < 0.1, na.rm = TRUE ) }
  if ( isTRUE( signif.stars ) && ( has_stars( x$location ) || has_stars( x$scale ) ) ) {
    cat( "\n---\nSignif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1\n---\n" )
  }

  cat( "\nRandom effects correlations:\n" )
  print_corr( x$corr, digits = 2 )

  if ( !x$converged ) {
    cat( "\nWARNING: model did not converge!!!",
         "Estimates are unreliable!!!\n\n", sep = "\n" )
  }

  invisible( x )
}

format_method <- function( m ) {
  s <- m$method
  if ( isTRUE( m$adaptive ) ) s <- paste( "adaptive", s )
  if ( isTRUE( m$VA ) && s != "EVA" ) s <- paste( s, "with variational approximation" )
  if ( !is.null( m$nQMC ) ) s <- paste0( s, " (", m$nQMC, " points)" )
  if ( !is.null( m$nPoints_loc ) ) {
    s <- paste0( s, " (", m$nPoints_loc, " points per dim (location); ", m$nPoints_scale, " points per dim (scale))" )
    if ( isTRUE( m$adaptive ) && m$nPoints_loc == 1 && m$nPoints_scale == 1 ) {
      s <- "Laplace method (AGHQ with 1 point per dimension)"
    }
  }
  return( s )
}

print_corr <- function( R, digits = 2 ) {

  nm   <- colnames( R )
  part <- ifelse( startsWith( nm, "loc:" ), "location", "scale" )
  term <- sub( "^(loc|scale):", "", nm )
  part_lab <- ifelse( duplicated( part ), "", part )

  vals <- formatC( R, format = "f", digits = digits )
  vals[ upper.tri( vals ) ] <- ""

  w   <- max( nchar( c( term, part_lab, vals ) ) )
  rw1 <- max( nchar( part_lab ) )
  rw2 <- max( nchar( term ) )

  left  <- function( s, w ) formatC( s, width = -w )
  right <- function( s, w ) formatC( s, width =  w )

  cat( left( "", rw1 ), left( "", rw2 ), paste( right( part_lab, w ), collapse = " " ), "\n" )
  cat( left( "", rw1 ), left( "", rw2 ), paste( right( term, w ),     collapse = " " ), "\n" )
  for ( i in seq_along( nm ) ) {
    cat( left( part_lab[ i ], rw1 ), left( term[ i ], rw2 ),
         paste( right( vals[ i, ], w ), collapse = " " ), "\n" )
  }

  invisible( R )
}


#' @importFrom stats vcov
#' @export
vcov.ordmels <- function( object, ... ) {
  if ( is.null( object$vcov ) ) {
    warning( "Covariance matrix of the estimates is not available ",
             "(Hessian could not be inverted during fitting)." )
    return( NULL )
  }
  object$vcov
}

#' @importFrom stats coef
#' @export
coef.ordmels <- function( object,
                          ... ) {

  return( object$coefficients )

}

#' Extract estimated random effects covariance matrix from an ordmels object
#'
#' @param object A fit object of class \code{ordmels}.
#' @param ... Currently not used.
#' @returns A symmetric matrix.
#' @export
covmat <- function( object, ... ) {
  UseMethod( "covmat", object )
}

#' @rdname covmat
#' @export
covmat.ordmels <- function( object, ... ) {
  object$pl$Sigma_u
}
