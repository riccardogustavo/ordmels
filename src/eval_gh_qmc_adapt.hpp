// adaptive gh / qmc
Rcpp::List eval_grad_gh_qmc_adapt_(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &modes,
    const Eigen::MatrixXd &pts,
    const Eigen::MatrixXd &log_a,
    ADTapeSet *ADTS_ptr
)
{
    if (ADTS_ptr->init_eval())
    {
        ADTS_ptr->record_dchol_ninv_hess_duparm(
            modes, parm
        );
    }

    size_t n_par = ADTS_ptr->get_n_par();
    size_t N = ADTS_ptr->get_N();
    size_t p = ADTS_ptr->get_p();
    size_t n_Sigma = ADTS_ptr->get_n_Sigma();
    size_t n_par_p_theta = ADTS_ptr->get_n_par_p_theta();
    size_t n_par_woSigma = ADTS_ptr->get_n_par_woSigma();

    size_t M = log_a.size();

    Eigen::MatrixXd l = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd L = Eigen::MatrixXd::Zero(p, p);
    size_t parm_ind = n_par_woSigma;
    unpack_Sigma<Eigen::VectorXd, Eigen::VectorXd, Eigen::MatrixXd>(
        parm, p, n_Sigma, l, L, parm_ind
    );
    Eigen::LDLT<Eigen::MatrixXd> Sigma_ldlt = (L * L.transpose()).ldlt();
    
    double Sigma_logdet = logchol_to_logdet(l);

    std::vector<Eigen::MatrixXd> dSigma_inv_dx = L_to_dSigma_inv_dx(
        L, Sigma_ldlt, n_Sigma
    );

    d_vector p_theta(n_par_p_theta);
    for (size_t i = 0; i < n_par_p_theta; ++i)
        p_theta[i] = (i < p) ? 0.0 : parm(i - p);
        
    ADd1_vector theta_ADd1 = get_parms<Eigen::VectorXd, ADd1_vector>(
        parm, n_par_woSigma
    );

    Eigen::VectorXd half_sumsq = 0.5 * pts.rowwise().squaredNorm();

    double ll = 0.0;
    Eigen::VectorXd grad = Eigen::VectorXd::Zero(n_par);

    for (size_t j = 0; j < N; ++j)
    {
        Eigen::VectorXd lls_j(M);
        Eigen::MatrixXd grads_j(M, n_par);

        ADd1_vector u_ADd1 = get_parms<Eigen::RowVectorXd, ADd1_vector>(
            modes.row(j), p
        );

        const auto modes_j = modes.row(j).transpose();

        ADTS_ptr->ll_f_u_new_dynamic(j, theta_ADd1);
        Eigen::MatrixXd hess_u_j = ADTS_ptr->ll_f_u_Hessian_MXD(j, u_ADd1);
        //hess_u_j -= Sigma_inv;
        hess_u_j -= Sigma_ldlt.solve(Eigen::MatrixXd::Identity(p, p));

        Eigen::MatrixXd hess_u_chol_ninv = ninv_llt<double>(hess_u_j);

        Eigen::MatrixXd df2_dudthetasigma = eval_df2_dudthetasigma_(
            modes_j, parm, j, ADTS_ptr
        );
        Eigen::MatrixXd dmodes_dthetasigma = hess_u_j.ldlt().solve(-df2_dudthetasigma);

        std::vector<Eigen::MatrixXd> dchol_hess_ninv_du(p, Eigen::MatrixXd::Zero(p, p));
        std::vector<Eigen::MatrixXd> dchol_hess_ninv_dparm(n_par, Eigen::MatrixXd::Zero(p, p));
        eval_dchol_hess_ninv_duparm(
            modes_j, parm, j, dchol_hess_ninv_du, dchol_hess_ninv_dparm, ADTS_ptr
        );

        for (size_t m = 0; m < M; ++m)
        {
            const auto pts_m = pts.row(m).transpose();
            Eigen::VectorXd d = modes_j + (hess_u_chol_ninv * pts_m);

            for (size_t i = 0; i < p; ++i)
                p_theta[i] = d(i);

            lls_j(m) = ADTS_ptr->ll_f_Forward_zero(j, p_theta)[0];
            lls_j(m) += log_mvdnorm(p, Sigma_logdet, d, Sigma_ldlt);
            lls_j(m) += half_sumsq(m) + log_a(m);

            d_vector grad_m_j_dvector = ADTS_ptr->ll_f_Reverse_one(j);
            MapVXd grad_m_j(grad_m_j_dvector.data(), n_par_p_theta);
            auto grad_u_j = grad_m_j.head(p);
            // grad_u_j -= (Sigma_inv * d).transpose();
            grad_u_j -= Sigma_ldlt.solve(d).transpose();

            grads_j.row(m).head(n_par_woSigma) = grad_m_j.tail(n_par_woSigma);

            // Add Sigma parameters!
            grads_j.row(m).tail(n_Sigma) = dlmvdnorm_dSigma(
                n_Sigma, p, d, dSigma_inv_dx, l
            );

            Eigen::MatrixXd J = dtransfpts_dpar_adapt(
                p, n_par, pts_m, dmodes_dthetasigma, dchol_hess_ninv_dparm, dchol_hess_ninv_du
            );

            // add term that depends on modes!!!
            grads_j.row(m) += grad_u_j.transpose() * J;
  
        }

        double ll_j;
        Eigen::VectorXd grad_j(n_par);
        log_sum_exp(lls_j, grads_j, ll_j, grad_j);

        ll_j += (double(p) / 2.0) * std::log(2.0 * std::numbers::pi);
        ll_j += hess_u_chol_ninv.diagonal().array().log().sum();

        ll += ll_j;
        
        Eigen::VectorXd dlogdet_hess_u_chninv = dlogdet_hess_u_chninv_dpar(
            n_par, p, hess_u_chol_ninv, dmodes_dthetasigma, dchol_hess_ninv_dparm, dchol_hess_ninv_du
        );

        grad_j += dlogdet_hess_u_chninv;

        grad += grad_j;
        
    }

    return Rcpp::List::create(
        Rcpp::Named("objective") = -ll,
        Rcpp::Named("gradient") = -grad
    );
}