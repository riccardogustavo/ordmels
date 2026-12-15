
make_parm_list <- function( parm, parm_table ) {

  # --------------------------------------
  # unpack parameters
  # --------------------------------------

  gamma_idx <- parm_table[ parm_table$type == "gamma", ]$idx
  gamma <- parm[ gamma_idx ]
  n_gamma <- length( gamma )

  beta_idx <- parm_table[ parm_table$type == "beta", ]$idx
  beta <- parm[ beta_idx ]

  tau_idx <- parm_table[ parm_table$type == "tau", ]$idx
  tau <- parm[ tau_idx ]

  Sigma_u_dim <- max( parm_table[ parm_table$type == "Sigma_u", ]$pos1 )
  l <- matrix( 0, ncol = Sigma_u_dim, nrow = Sigma_u_dim )

  for ( i in parm_table[ parm_table$type == "Sigma_u", ]$idx ) {
    l[ parm_table$pos1[ i ], parm_table$pos2[ i ] ] <- parm[ i ]
  }


  # --------------------------------------
  # parametrize
  # --------------------------------------

  # sum-exp - parametrization for gammaolds
  alpha <- c( 0, cumsum( exp( gamma ) ) )

  # Log-Cholesky parametrization for RE-Covariances
  L <- l
  diag( L ) <- exp( diag( l ) )
  Sigma_u <- L %*% t( L )

  return( list( gamma = gamma,
                alpha = alpha,
                beta = beta,
                tau = tau,
                l = l,
                L = L,
                Sigma_u = Sigma_u
          )
  )

}
