makecheck_trustOptim_ctrl <- function( trustOptim_ctrl, trace, EVA ) {


  if ( is.null( trustOptim_ctrl$start.trust.radius ) ) {
    trustOptim_ctrl$start.trust.radius <- 0.5
  }

  if ( is.null( trustOptim_ctrl$report.level ) ) {

    if ( trace ) {
      trustOptim_ctrl$report.level <- 3
    } else {
      trustOptim_ctrl$report.level <- 0
    }
  }

  if ( is.null( trustOptim_ctrl$maxit ) ) {
    if ( EVA ) {
      trustOptim_ctrl$maxit <- 1000
    } else {
      trustOptim_ctrl$maxit <- 300
    }

  }

  return( trustOptim_ctrl )

}

