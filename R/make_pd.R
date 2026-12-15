make_pd <- function( H, tol_factor = 1e-6 ) {
  eig        <- eigen( H, symmetric = TRUE )
  if ( any( eig$values < tol_factor ) ) {
    warning( "Covariance matrix of estimates needed to be adjusted" )
    eig$values <- pmax( eig$values, tol_factor )
    H_pd       <- eig$vectors %*% diag( eig$values ) %*% t( eig$vectors )
  } else {
    return ( H )
  }

  return( H_pd )
}
