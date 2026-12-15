compute_VC_va <- function( N, n_Xi_j, n_Xi, n_par, hessian ) {

  VC <- as.matrix(
    hessian[ ( n_Xi + 1 ):nrow( hessian ),
                ( n_Xi + 1 ):nrow( hessian ) ]
  )

  index <- 1:n_Xi_j
  col_ind_par <- 1:n_Xi_j
  row_ind_par <- ( n_Xi + 1 ):( n_Xi + n_par )

  for ( i in 1:N ) {

    H <- as.matrix( hessian[ index, index ] )
    S <- as.matrix( hessian[ row_ind_par, col_ind_par ] )

    VC <- VC - ( S %*% solve( H, t( S ) ) )

    index <- index + n_Xi_j
    col_ind_par <- col_ind_par + n_Xi_j

  }

  return( solve( VC ) )

}
