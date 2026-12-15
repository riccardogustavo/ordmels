make_parm_table <- function( X, W, Z, O, n_gamma ) {

  n_beta <- ncol( X )
  n_r <- ncol( Z )
  n_tau <- ncol( W )
  n_v <- ncol( O )

  # calc number of covariances, random scale effect included
  n_u <- n_r + n_v
  n_Sigma_u <- ( n_u * ( n_u + 1 ) ) / 2

  # create type-column
  type <- c( rep( "gamma", n_gamma ) )
  type <- c( type, rep( "beta", n_beta ) )
  type <- c( type, rep( "tau", n_tau ) )
  type <- c( type, rep( "Sigma_u", n_Sigma_u ) )

  # create pos1 and pos2 columns
  pos1 <- c( seq_len( n_gamma ), seq_len( n_beta ), seq_len( n_tau ) )
  pos2 <- c( rep( 1, n_gamma ), rep( 1, n_beta ), rep( 1, n_tau ) )

  # for ( i in 1:n_u ) {
  #
  #   pos1 <- c( pos1, i:n_u )
  #   pos2 <- c( pos2, rep( i, times = n_u + 1 - i) )
  #
  # }

  indcount <- 1
  pos1_S <- numeric( n_u )
  pos2_S <- numeric( n_u )
  for ( row_ in 1:n_u ) {
    for ( col_ in 1:row_ ) {
      pos1_S[ indcount ] <- row_
      pos2_S[ indcount ] <- col_
      indcount <- indcount + 1
    }
  }

  pos1 <- c( pos1, pos1_S )
  pos2 <- c( pos2, pos2_S )

  idx <- 1:length( type )

  parm_table <- data.frame(
    type = type,
    pos1 = pos1,
    pos2 = pos2,
    idx = idx
  )

  return( parm_table )

}
