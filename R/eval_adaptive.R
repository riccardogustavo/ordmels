eval_adaptive <- function( parm, nuisance_list, pts_list, ADFunptr, trust_args, inner_mgc_tol, inner_gnorm_tol, trace ) {

  N <- nrow( nuisance_list$modes )
  mgc <- 0
  gnorm <- 0

  trust_args$objfun <- eval_nll_single_cluster
  trust_args$xptr <- ADFunptr
  trust_args$parm <- parm

  for ( j in 1:N ) {

    trust_args$parinit <- nuisance_list$modes[ j, ]
    trust_args$cluster_num <- j

    trust_output <- do.call( trust::trust, trust_args )

    nuisance_list$modes[ j, ] <- trust_output$argument

    mgc <- max( mgc, abs( trust_output$gradient ) )
    gnorm <- gnorm + sum( trust_output$gradient^2 )

  }

  gnorm <- sqrt( gnorm )

  if ( gnorm > inner_gnorm_tol ) {
    stop( "Inner-Optimization Step: norm of gradient was, greater than inner_gnorm_tol: ", gnorm )
  }

  if ( mgc > inner_mgc_tol ) {
    stop( "Inner-Optimization Step: maximum gradient component was, greater than inner_mgc_tol: ", mgc )
  }

  if ( trace )
  {
    message( "Mode Estimation --- \t Inner mgc: ", mgc, "\t Inner gnorm: ", gnorm )
  }

  nuisance_list$mgc <- mgc
  nuisance_list$gnorm <- gnorm

  eval <- eval_grad_gh_qmc_adapt(
    parm = parm,
    modes = nuisance_list$modes,
    pts = pts_list$pts,
    log_a = pts_list$log_wgh,
    xptr = ADFunptr
  )

  eval$nuisance_list <- nuisance_list

  eval$gnorm <- gnorm
  eval$mgc <- mgc

  # Estimate the gradient
  return(
    eval
  )

}
