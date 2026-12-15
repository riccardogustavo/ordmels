makecheck_trustargs <- function( trust_args ) {

  trust_args$minimize <- TRUE

  if ( is.null( trust_args$fterm ) ) {
    trust_args$fterm <- 1e-16
  }

  if ( is.null( trust_args$mterm ) ) {
    trust_args$mterm <- 1e-16
  }

  if ( is.null( trust_args$rinit ) ) {
    trust_args$rinit <- 0.5
  }

  if ( is.null( trust_args$rmax ) ) {
    trust_args$rmax <- 10
  }

  trust_args$objfun <- eval_nll_single_cluster

  return( trust_args )

}
