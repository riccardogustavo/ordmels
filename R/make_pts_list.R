
make_pts_list <- function( method, n_r, n_v, nPoints_loc, nPoints_scale, nQMC, QMCtype, qrng_args ) {

  n_u <- n_r + n_v

  if ( method == "GH" | method == "aGH" | method == "VA_GH" ) {

    ### 1. Ein Gitter an statischen Quadraturpunkten erstellen ###

    # Gridmatrix über die möglichen Kombinationen an Quadraturpunkten erstellen
    idx <- as.matrix( expand.grid( c( rep( list( 1:nPoints_loc ), n_r ), rep( list( 1:nPoints_scale ), n_v ) ) ) )

    n_grid <- nPoints_loc^( n_r ) * nPoints_scale^( n_v )

    # Einmal Quadraturpunkte und Gewichte erstellen (dise sind für jede n_u gleich)
    val_loc <- fastGHQuad::gaussHermiteData( nPoints_loc )
    val_scale <- fastGHQuad::gaussHermiteData( nPoints_scale )

    # Gitter an Quadraturpunkten erstellen
    pts_loc <- matrix( val_loc$x[ idx[ , 1:( n_r ) ] ], nrow = nrow( idx ), ncol = n_r )
    pts_scale <- matrix( val_scale$x[ idx[ , ( n_r + 1 ):n_u ] ], nrow = nrow( idx ), ncol = n_v )

    pts <- cbind( pts_loc, pts_scale )

    # Ersten Schritt der Umskalierung vornehmen, also mit sqrt(2) multiplizieren
    pts <- sqrt( 2 ) * pts

    # Gitter an Gewichten erstellen
    wgh_loc <- matrix( val_loc$w[ idx[ , 1:( n_r ) ] ], nrow = nrow( idx ), ncol = n_r )
    wgh_scale <- matrix( val_scale$w[ idx[ , ( n_r + 1 ):n_u ] ], nrow = nrow( idx ), ncol = n_v )
    wgh <- cbind( wgh_loc, wgh_scale )

    # driekt log der Gewichte errechnen und aufsummieren
    log_wgh <- rowSums( log( wgh ) ) - ( n_u / 2 ) * log( pi )

  } else if ( method == "QMC" | method == "aQMC" | method == "VA_QMC" ) {

    #qrng-args
    if ( !is.null( qrng_args$n ) | ( !is.null( qrng_args$d ) ) ) {
      stop( "arguments `n` and `d` for quasi-random sequence generation with qrng
          will automatically be generated and should not be provided!" )
    }

    qrng_args$n <- nQMC
    qrng_args$d <- n_u

    # draw uniformly distributed sequences
    if ( QMCtype == "ghalton" ) {

      tmp_pts <- do.call( qrng::ghalton, qrng_args )

    } else if ( QMCtype == "sobol" ) {

      tmp_pts <- do.call( qrng::sobol, qrng_args )

    } else {

      stop( "Method to obtain QMC points not available." )

    }

    # convert uniformly distributed sequences to standard normal distributed sequence
    # ( like inversion sampling )
    # to avoid -Inf or Inf values, get rid of potential zeros ore ones in the sequence
    tmp_pts <- pmin(
      pmax(tmp_pts, .Machine$double.eps),
      1 - .Machine$double.eps
    )

    pts <- as.matrix( stats::qnorm( tmp_pts, mean = 0, sd = 1 ) )

    log_wgh <- rep( -log( nQMC ), nQMC )

  }


  return(
    list(
      pts = pts,
      log_wgh = log_wgh
    )
    )

}
