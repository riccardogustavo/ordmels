threshold_jacobian <- function( gamma ) {
  k <- length( gamma )
  J <- matrix( 0, nrow = k, ncol = k )

  # restliche Spalten
  eg <- exp( gamma )
  for ( j in seq_len( k ) ) {
    J[ j:k, j ] <- eg[ j ]
  }

  return( J )
}

vech_rowwise <- function( M ) {
  q <- nrow( M )
  out <- numeric( q * ( q + 1 ) / 2 )
  idx <- 1

  for ( i in 1:q ) {
    for ( j in 1:i ) {
      out[ idx ] <- M[ i, j ]
      idx <- idx + 1
    }
  }

  return( out )
}

jacobian_logchol_vech_rowwise <- function( q, L ) {
  p <- q * ( q + 1 ) / 2
  J <- matrix( 0, nrow = p, ncol = p )
  idx <- 1

  for ( i in 1:q ) {
    for ( j in 1:i ) {
      dL <- matrix( 0, q, q )

      if ( i == j ) {
        # Log-Cholesky-Diagonale: d exp(theta)/d theta = exp(theta) = L[i,i]
        dL[ i, i ] <- L[ i, i ]
      } else {
        # Unterdiagonal-Element direkt
        dL[ i, j ] <- 1
      }

      dSigma <- dL %*% t( L ) + L %*% t( dL )
      J[ , idx] <- vech_rowwise( dSigma )


      idx <- idx + 1
    }
  }

  return( J )
}

jacobian_trasformations <- function( parm, gamma, q, L, beta, tau ) {

  n_par <- length( parm )

  # jac_thresh <- threshold_jacobian( thresh_raw )
  jac_gamma <- diag( length( gamma ) )

  jac_Sigma <- jacobian_logchol_vech_rowwise( q = q, L = L )

  J <- as.matrix(
    Matrix::bdiag(
      jac_gamma,
      diag( length( beta ) +  length( tau ) ),
      jac_Sigma
    )
  )

  return( J )

}
