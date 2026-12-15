make_output_table <- function( parm_transf, SEs, parm_table, varname, xnames, varpar = F )  {

  idx <- parm_table[ parm_table$type == varname, ]$idx

  nam <- xnames[ idx ]
  nam <- nam[ !is.na( nam ) ]

  estimates <- parm_transf[ idx ]

  outSEs <- SEs[ idx ]

  upper_bounds <- estimates + ( 1.96 * outSEs )
  lower_bounds <- estimates - ( 1.96 * outSEs )

  zvals <- estimates / outSEs
  pvals <- ifelse( zvals <= 0, stats::pnorm( zvals ), stats::pnorm( -zvals ) ) * 2


  if ( varname == "Sigma_u" ) {

    return(
      data.frame(
        x1 = nam[ parm_table$pos1[ idx ] ],
        x2 = nam[ parm_table$pos2[ idx ] ],
        estimate = estimates,
        SE = outSEs,
        upper_bound = upper_bounds,
        lower_bound = lower_bounds,
        zval = zvals,
        pval = pvals
      )
    )

  }

  return(
    data.frame(
      x = nam,
      estimate = estimates,
      SE = outSEs,
      upper_bound = upper_bounds,
      lower_bound = lower_bounds,
      zval = zvals,
      pval = pvals
    )
  )

}
