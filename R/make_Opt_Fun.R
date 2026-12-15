
make_Opt_Fun_simple <- function( func ) {

  # the cache
  last_parm <- NULL
  last_val <- NULL

  eval_cached <- function( parm, ... ) {

    if ( !identical( parm, last_parm ) ) {

      last_parm <<- parm

      last_val <<- func( parm, ... )

    }

    return ( last_val )
  }

  # returns a list of functions
  return( list (
    fn = function( parm, ... ) eval_cached( parm, ... )$objective,
    gr = function( parm, ... ) eval_cached( parm, ... )$gradient,
    he = function( parm, ... ) eval_cached( parm, ... )$hessian
  ))

}

make_Opt_Fun <- function( func, argslist = NULL, trace = T ) {

  # the cache
  last_parm <- NULL
  last_val <- NULL

  last_good_val <- NULL

  eval_cached <- function( parm ) {

    if ( !identical( parm, last_parm ) ) {

      last_parm <<- parm

      #last_val <<- do.call( func, c( list( parm = parm ), argslist ) )
      # try-catch-block
      tryCatch( {

        if ( !is.null( last_good_val$nuisance_list ) ) {
          argslist$nuisance_list <- last_good_val$nuisance_list
        }

        last_val <<- do.call( func, c( list( parm = parm ), argslist ) )
        last_good_val <<- last_val

      }, error = function( e ) {

        if ( is.null( last_good_val ) ) {
          stop( "Error in first iteration: ", e$message)
        }

        if ( trace ) {
          message( "inner-Estimation did not succeed: ", e$message)
        }

        last_val <<- list(
          objective = NA,
          gradient = last_good_val$gradient,
          hessian = last_good_val$hessian,
          nuisance_list = last_good_val$nuisance_list
        )
      } )
    }

    return ( last_val )
  }

  # returns a list of functions
  return( list (
    fn = function( parm ) eval_cached( parm )$objective,
    gr = function( parm ) eval_cached( parm )$gradient,
    he = function( parm ) eval_cached( parm )$hessian,
    nuisance_list = function( parm ) eval_cached( parm )$nuisance_list
  ))

}
