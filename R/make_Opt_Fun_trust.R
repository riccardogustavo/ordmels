make_Opt_Fun_trust <- function( func, argslist ) {

  # the cache
  last_parm <- NULL
  last_val <- NULL

  last_good_val <- NULL

  # function to check if parm has changed
  # if parm has change, reevaluate
  # this function can always access the cache, because
  # its scope
  eval_cached <- function( parm ) {

    if ( !identical( parm, last_parm ) ) {

      last_parm <<- parm

      #last_val <<- do.call( func, c( list( parm = parm ), argslist ) )
      # try-catch-block
      tryCatch( {

        last_val <<- do.call( func, c( list( parm = parm ), argslist ) )
        last_good_val <<- last_val

      }, error = function( e ) {

        if ( is.null( last_good_val ) ) {
          stop("Inner-Estimation: Erster Aufruf fehlgeschlagen: ", e$message)
        }

        message("inner-Estimation message:", e$message)
        last_val <<- list(
          value = Inf,
          gradient = NULL,
          hessian = NULL
        )
      } )
    }

    return ( last_val )
  }

  # returns a function
  return(
    eval_cached
  )

}
