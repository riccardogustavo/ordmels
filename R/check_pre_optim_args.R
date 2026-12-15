check_preoptim_args <- function( l ) {

  if ( !is.list( l ) ) stop( "`pre_optim` must be a list" )

  needed <- c( "t_max", "alpha", "beta_1", "beta_2", "epsilon" )

  for ( nm in needed ) {
    e <- l[[ nm ]]
    if ( !is.numeric( e ) || length( e ) != 1 || !is.finite( e ) ) {
      stop( "`pre_optim$", nm, "` must be a single finite numeric value" )
    }
  }

  if ( l$t_max < 0 ) stop( "`pre_optim$t_max` must be >= 0" )

  if ( l$alpha <= 0 || l$epsilon <= 0 ) stop( "`alpha` and `epsilon` must be > 0" )

  if ( l$beta_1 < 0 || l$beta_1 >= 1 || l$beta_2 < 0 || l$beta_2 >= 1 ) {
    stop( "`beta_1` and `beta_2` must be in [0, 1)" )
  }

  l$t_max <- round( l$t_max )

  return( l )

}
