vectorize_logchol_inv <- function( hess, n_Sigma ) {

    L <- chol( solve( hess ) )
    diag( L ) <- log( diag( L ) )

  return( L[ upper.tri( L, diag = TRUE ) ] )

}

find_startparm_VA <- function( ADFunptr, N, n_u, n_Sigma, trust_args, parm ) {

  # careful! In make opt Fun EVA now ll_f has to be included!
  # To Do:
  # makecheck_trustargs in VA
  # ll_f has to be included in Cpp in makeADTS!!!

  trust_args$objfun <- eval_nll_single_cluster
  trust_args$xptr <- ADFunptr
  trust_args$parm <- parm

  n_VA_j <- n_u + n_Sigma

  startVA <- numeric( N * n_VA_j )

  for ( j in 1:N ) {

    trust_args$parinit <- numeric( n_u )
    trust_args$cluster_num <- j

    trust_output <- do.call( trust::trust, trust_args )

    offset <- ( j - 1 ) * n_VA_j

    startVA[ offset + 1:(n_VA_j) ] <- tryCatch( {

      startVA_j <- numeric( n_VA_j )
      startVA_j[ n_u + 1:n_Sigma ] <- vectorize_logchol_inv( trust_output$hessian, n_Sigma )
      startVA_j[ 1:n_u ] <- trust_output$argument

      startVA_j

    }, error = function( e ) {

      warning( "Hessian not positive definite for cluster ", j,
               "; using default starting values", call. = FALSE )
      return( numeric( n_u + n_Sigma ) )

    } )


  }

  return( startVA )

}
