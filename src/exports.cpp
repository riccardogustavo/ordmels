#include "headers.hpp"

// [[Rcpp::export]]
SEXP make_ADTapeSet(
    const Eigen::VectorXd &startparm,
    const size_t n_gamma,
    const Rcpp::List &X_js,
    const Rcpp::List &Z_js,
    const Rcpp::List &W_js,
    const Rcpp::List &O_js,
    const Rcpp::List &y_js,
    const int le_int,
    const bool adaptive,
    const bool va,
    const bool eva
)
{
    // specifying 'true' in 2nd argument ensures clean up via R/Rcpp
    Rcpp::XPtr<ADTapeSet> xptr(
        new ADTapeSet(
            startparm,
            n_gamma,
            X_js,
            Z_js,
            W_js,
            O_js,
            y_js,
            le_int,
            adaptive
        ),
        true
    );
    ADTapeSet *ADTS_ptr = xptr.get();

    if ( !eva )
    {
        if (va)
        {
            ADTS_ptr->record_va();
            ADTS_ptr->record_ll_f_expanded(
                startparm,
                n_gamma,
                X_js,
                Z_js,
                W_js,
                O_js,
                y_js,
                le_int
            );
        }
        else
        {
            ADTS_ptr->record_ll_f(
                startparm,
                n_gamma,
                X_js,
                Z_js,
                W_js,
                O_js,
                y_js,
                le_int
            );            
        }

    }

    // record ll_f_u and 
    if (adaptive | eva)
    {

        ADTS_ptr->record_ll_f_u(
            startparm,
            n_gamma,
            X_js,
            Z_js,
            W_js,
            O_js,
            y_js,
            le_int
        );

        if ( adaptive )
        {
            ADTS_ptr->record_df2_dudtheta(
                eval_grad_ll_f_u,
                startparm
            );            
        }
        else
        {
            ADTS_ptr->record_eva(
                startparm
            );
        }
    }

    return xptr;
}

// [[Rcpp::export]]
Rcpp::List eval_nll_single_cluster(
    const Eigen::VectorXd &u,
    const Eigen::VectorXd &parm,
    const int cluster_num,
    const SEXP xptr     
)
{
    if (cluster_num < 1)
        Rcpp::stop("'cluster_num' must be greater than 0");

    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);
    return eval_nll_single_cluster_(
        u,
        parm,
        size_t(cluster_num - 1),
        ADTS_ptr
    );
}

// [[Rcpp::export]]
Rcpp::List eval_hess_gh_qmc_nonadapt(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    const SEXP xptr     
)
{
    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);
    return eval_hess_nonadapt_(
        parm,
        pts,
        log_a,
        ADTS_ptr
    );
}

// [[Rcpp::export]]
Rcpp::List eval_gh_qmc_nonadapt(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    const SEXP xptr     
)
{

    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);
    return eval_nonadapt_(
        parm,
        pts,
        log_a,
        ADTS_ptr
    );
}

/*
// [[Rcpp::export]]
Eigen::VectorXd eval_grad_gh_qmc_nonadapt(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    const SEXP xptr     
)
{
    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);
    return eval_gh_qmc_nonadapt_(
        parm,
        pts,
        log_a,
        ADTS_ptr
    )["gradient"];
}
*/


/*
// [[Rcpp::export]]
Eigen::MatrixXd eval_nhess_gh_qmc_nonadapt(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    const SEXP xptr     
)
{
    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);

    if (ADTS_ptr->init_grad_eval())
        Rcpp::stop("tried to evaluate Hessian before first function/gradient eval");

    if (std::abs((ADTS_ptr->get_cached_parm() - parm).maxCoeff()) > 1e-12)
        Rcpp::stop("tried to evaluate Hessian for different parameters then preceeding function/gradient eval");

    return eval_nhess_gh_qmc_nonadapt_(
        parm,
        ADTS_ptr
    );
}
*/


// [[Rcpp::export]]
Rcpp::List eval_grad_gh_qmc_adapt(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &modes,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    const SEXP xptr     
)
{
    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);
    return eval_grad_gh_qmc_adapt_(
        parm,
        modes,
        pts,
        log_a,
        ADTS_ptr
    );
}


// [[Rcpp::export]]
Rcpp::List eval_gh_qmc_va(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    const SEXP xptr     
)
{
    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);
    return eval_gh_qmc_va_(
        parm,
        pts,
        log_a,
        ADTS_ptr
    );
}

// [[Rcpp::export]]
double eval_nll_gh_qmc_va(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    const SEXP xptr
)
{
    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);
    return eval_nll_gh_qmc_va_(
        parm,
        pts,
        log_a,
        ADTS_ptr
    );
}

// [[Rcpp::export]]
Eigen::VectorXd preoptimize_va(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    const SEXP xptr,
    const bool trace,    
    const size_t t_max = 100,
    const double alpha = 0.001,
    const double beta_1 = 0.9,
    const double beta_2 = 0.999,
    const double epsilon = 1e-8
)
{
    Rcpp::XPtr<ADTapeSet> xp(xptr);
    ADTapeSet *ADTS_ptr = xp.checked_get();

    return adam_va(
        parm,
        [&pts, &log_a, ADTS_ptr](const Eigen::VectorXd &x, Eigen::VectorXd &grad) -> double
        {
            return eval_nllgrad_gh_qmc_va_(grad, x, pts, log_a, ADTS_ptr);
        },
        t_max, alpha, beta_1, beta_2, epsilon, trace
    );
}

// [[Rcpp::export]]
Rcpp::List eval_nllgrad_gh_qmc_va(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    const SEXP xptr
)
{
    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);

    Eigen::VectorXd grad(parm.size());

    double obj = eval_nllgrad_gh_qmc_va_(grad, parm, pts, log_a, ADTS_ptr);

    return Rcpp::List::create(
        Rcpp::Named("objective") = obj,
        Rcpp::Named("gradient") = grad
    );

}

// [[Rcpp::export]]
Eigen::VectorXd preoptimize_eva(
    const Eigen::VectorXd &parm,
    const SEXP xptr,
    const bool trace,    
    const size_t t_max = 100,
    const double alpha = 0.001,
    const double beta_1 = 0.9,
    const double beta_2 = 0.999,
    const double epsilon = 1e-8
)
{
    Rcpp::XPtr<ADTapeSet> xp(xptr);
    ADTapeSet *ADTS_ptr = xp.checked_get();

    const size_t n = parm.size();
    if (n != ADTS_ptr->get_n_Xi() + ADTS_ptr->get_n_par())
        Rcpp::stop("preoptimize_eva: falsche Länge des Xi_parm Vektors!!!");

    return adam_va(
        parm,
        [ADTS_ptr, n](const Eigen::VectorXd &x, Eigen::VectorXd &grad) -> double
        {
            d_vector x_vec = get_parms<Eigen::VectorXd, d_vector>(x, n);
            const double ll = ADTS_ptr->eva_forward(x_vec)[0];
            d_vector g_vec = ADTS_ptr->eva_reverse();
            grad = -Eigen::Map<Eigen::VectorXd>(g_vec.data(), n);
            return -ll;
        },
        t_max, alpha, beta_1, beta_2, epsilon, trace
    );
}

// [[Rcpp::export]]
Rcpp::List eval_eva(
    const Eigen::VectorXd &parm,
    const SEXP xptr     
)
{
    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);
    return eval_eva_(
        parm,
        ADTS_ptr
    );
}

// [[Rcpp::export]]
double eval_nll_eva(
    const Eigen::VectorXd &parm,
    const SEXP xptr     
)
{
    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);
    return eval_nll_eva_(
        parm,
        ADTS_ptr
    );
}

// Test exports!

// [[Rcpp::export]]
Eigen::MatrixXd eval_df2_dudthetasigma(
    const Eigen::VectorXd &u,
    const Eigen::VectorXd &parm,
    const int cluster_num,
    const SEXP xptr     
)
{
    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);
    return eval_df2_dudthetasigma_(
        u,
        parm,
        size_t(cluster_num - 1),
        ADTS_ptr
    );
}

// [[Rcpp::export]]
void record_dchol_ninv_hess_duparm(
    const Eigen::MatrixXd &modes,
    const Eigen::VectorXd &parm,
    const SEXP xptr     
)
{

    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);
    ADTS_ptr->record_dchol_ninv_hess_duparm(
        modes, parm
    );
}

// [[Rcpp::export]]
Eigen::MatrixXd eval_dchol_ninv_hess_duparm(
    const Eigen::VectorXd &u,
    const Eigen::VectorXd &parm,
    const size_t cluster_num,
    const size_t parm_index,
    const SEXP xptr 
)
{
    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);

    size_t p = ADTS_ptr->get_p();
    size_t n_par = ADTS_ptr->get_n_par();
    std::vector<Eigen::MatrixXd> dchol_hess_ninv_du(p, Eigen::MatrixXd::Zero(p, p));
    std::vector<Eigen::MatrixXd> dchol_hess_ninv_dparm(n_par, Eigen::MatrixXd::Zero(p, p));
    eval_dchol_hess_ninv_duparm(
            u, parm, (cluster_num - 1), dchol_hess_ninv_du, dchol_hess_ninv_dparm, ADTS_ptr
        );

    const size_t ind = parm_index - 1;
    Eigen::MatrixXd out;

    if (ind >= (p + n_par))
        Rcpp::stop("the given index is too big!");

    if (ind < p)
        out = dchol_hess_ninv_du[ind];
    else
        out = dchol_hess_ninv_dparm[ind - p];

    return out;
}

// [[Rcpp::export]]
double pnorm_cpp_(
    const double x
)
{
    return pnorm_cpp<double>(x);
}

// [[Rcpp::export]]
double cppad_log_PMIN()
{
    return CppAD::log( double( PMIN ) );
}

// [[Rcpp::export]]
double eval_ll_f_single_cluster(
    const Eigen::VectorXd &u,
    const Eigen::VectorXd &parm,
    const size_t cluster_num,
    const SEXP xptr
)
{
    if (cluster_num < 1)
        Rcpp::stop("'cluster_num' must be greater than zero");

    Rcpp::XPtr<ADTapeSet> ADTS_ptr(xptr);

    size_t j = cluster_num - 1;

    size_t n_Sigma = ADTS_ptr->get_n_Sigma();
    size_t p = ADTS_ptr->get_p();
    size_t n_par_woSigma = ADTS_ptr->get_n_par_woSigma();

    // make the following an exchangeable function giving back a struct (?)
    ADd1_vector u_ADd1 = get_parms<Eigen::VectorXd, ADd1_vector>(
        u, p
    );

    ADd1_vector theta_ADd1 = get_parms<Eigen::VectorXd, ADd1_vector>(
        parm, n_par_woSigma
    );

    ADTS_ptr->ll_f_u_new_dynamic(j, theta_ADd1);

    double ll_j = CppAD::Value(ADTS_ptr->ll_f_u_Forward(j, u_ADd1)[0]);

    return ll_j;
}