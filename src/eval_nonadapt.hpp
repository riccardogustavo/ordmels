Rcpp::List eval_nonadapt_(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    ADTapeSet *ADTS_ptr
)
{
    const size_t N = ADTS_ptr->get_N();
    const size_t p = ADTS_ptr->get_p();
    const size_t n_par   = ADTS_ptr->get_n_par();
    const size_t n_Sigma = ADTS_ptr->get_n_Sigma();
    const size_t n_par_p_theta = ADTS_ptr->get_n_par_p_theta();
    const size_t n_par_woSigma = ADTS_ptr->get_n_par_woSigma();

    const size_t M = log_a.size();

    Eigen::MatrixXd l = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd L = Eigen::MatrixXd::Zero(p, p);
    size_t parm_ind = n_par_woSigma;
    unpack_Sigma<Eigen::VectorXd, Eigen::VectorXd, Eigen::MatrixXd>(
        parm, p, n_Sigma, l, L, parm_ind
    );

    std::vector<Eigen::MatrixXd> grads_parm(N, Eigen::MatrixXd::Zero(M, n_par));
    d_vector grad_m_j_dvector(n_par_p_theta);
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(p, n_Sigma);

    d_vector p_theta(n_par_p_theta);
    for (size_t i = 0; i < n_par_p_theta; ++i)
        p_theta[i] = (i < p) ? 0.0 : parm(i - p);

    LogSumExp& lse = ADTS_ptr->get_LSE(pts);

    for (size_t m = 0; m < M; ++m)
    {
        const auto pts_m = pts.row(m).transpose();

        Eigen::VectorXd d = L * pts_m;

        for (size_t i = 0; i < p; ++i)
            p_theta[i] = d(i);

        update_Jacobian_pts_Sigma(
            J, p, L, pts_m
        );

        for (size_t j = 0; j < N; ++j)
        {
            lse.ll_(j, m) = ADTS_ptr->ll_f_Forward_zero(j, p_theta)[0] + log_a(m);

            grad_m_j_dvector = ADTS_ptr->ll_f_Reverse_one(j);
            MapVXd grad_m_j(grad_m_j_dvector.data(), n_par_p_theta);

            grads_parm[j].row(m).head(n_par_woSigma) = grad_m_j.tail(n_par_woSigma);
            grads_parm[j].row(m).tail(n_Sigma) = grad_m_j.head(p).transpose() * J;
        }
    }
    
    // log sum exp
    lse();

    Eigen::VectorXd grad = Eigen::VectorXd::Zero(n_par);
    for (size_t j = 0; j < N; ++j)
    {
        grad += (lse.exp_.row(j) * grads_parm[j]).transpose() / lse.sum_exp_(j);
    }

    ADTS_ptr->init_eval();
    ADTS_ptr->cache_parm(parm);

    return Rcpp::List::create(
        Rcpp::Named("objective") = -lse.ll,
        Rcpp::Named("gradient") = -grad
    );
}

Rcpp::List eval_hess_nonadapt_(
    const Eigen::VectorXd &parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    ADTapeSet *ADTS_ptr
)
{
    const bool parm_changed = (ADTS_ptr->get_cached_parm() - parm).cwiseAbs().maxCoeff() > 1e-12;

    if (ADTS_ptr->init_eval() || parm_changed)
        eval_nonadapt_(parm, pts, log_a, ADTS_ptr);

    LogSumExp& lse = ADTS_ptr->get_LSE(pts);

    const size_t N = ADTS_ptr->get_N();
    const size_t p = ADTS_ptr->get_p();
    const size_t n_par = ADTS_ptr->get_n_par();
    const size_t n_Sigma = ADTS_ptr->get_n_Sigma();
    const size_t n_par_p_theta = ADTS_ptr->get_n_par_p_theta();
    const size_t n_par_woSigma = ADTS_ptr->get_n_par_woSigma();

    const size_t M = log_a.size();

    Eigen::MatrixXd l = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd L = Eigen::MatrixXd::Zero(p, p);
    size_t parm_ind = n_par_woSigma;
    unpack_Sigma<Eigen::VectorXd, Eigen::VectorXd, Eigen::MatrixXd>(
        parm, p, n_Sigma, l, L, parm_ind
    );

    d_vector p_theta(n_par_p_theta);
    for (size_t i = 0; i < n_par_p_theta; ++i)
        p_theta[i] = (i < p) ? 0.0 : parm(i - p);

    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(p, ADTS_ptr->get_n_Sigma());

    std::vector<Eigen::MatrixXd> hessians(
        N, Eigen::MatrixXd::Zero(n_par, n_par)
    );

    d_vector x_d(n_par_p_theta, 0.0);
    d_vector f1(n_par_p_theta * 2);

    Eigen::MatrixXd hess_m_j(n_par, n_par);
    Eigen::MatrixXd hess_m_j_s(n_par_p_theta, n_par_p_theta);
    
    std::vector<Eigen::MatrixXd> grads_u(N, Eigen::MatrixXd::Zero(M, p));
    std::vector<Eigen::MatrixXd> grads_parm(N, Eigen::MatrixXd::Zero(M, n_par));

    for (size_t m = 0; m < M; ++m)
    {
        const auto pts_m = pts.row(m).transpose();

        Eigen::VectorXd d = L * pts_m;

        for (size_t i = 0; i < p; ++i)
            p_theta[i] = d(i);

        update_Jacobian_pts_Sigma(
            J, p, L, pts_m
        );

        for (size_t j = 0; j < N; ++j)
        {
            ADTS_ptr->ll_f_Forward_zero(j, p_theta);

            for (size_t k = 0; k < n_par_p_theta; ++k)
            {
                x_d[k] = 1.0;

                ADTS_ptr->ll_f_Forward_one(j, x_d);
                f1 = ADTS_ptr->ll_f_Reverse_two(j);
                if (k == 0)
                {
                    for (size_t i = 0; i < p; ++i)
                        grads_u[j](m, i) = f1[i * 2];

                    for (size_t i = p; i < n_par_p_theta; ++i)
                        grads_parm[j](m, i - p) = f1[i * 2];
                }

                for (size_t i = 0; i < n_par_p_theta; ++i)
                    hess_m_j_s(i, k) = f1[(i * 2) + 1];

                x_d[k] = 0.0;
            }

            hess_m_j.block(0, 0, n_par_woSigma, n_par_woSigma)
            = hess_m_j_s.block(p, p, n_par_woSigma, n_par_woSigma);

            hess_m_j.block(n_par_woSigma, 0, n_Sigma, n_par_woSigma)
            = J.transpose() * hess_m_j_s.block(0, p, p, n_par_woSigma);

            hess_m_j.block(0, n_par_woSigma, n_par_woSigma, n_Sigma)
            = hess_m_j.block(n_par_woSigma, 0, n_Sigma, n_par_woSigma).transpose();

            hess_m_j.block(n_par_woSigma, n_par_woSigma, n_Sigma, n_Sigma)
            = J.transpose() * hess_m_j_s.block(0, 0, p, p) * J;

            //lse.grads_u[j].row(m) = grad_m_j.head(p);
            //lse.grads_parm[j].row(m).head(n_par_woSigma) = grad_m_j.tail(n_par_woSigma);
            grads_parm[j].row(m).tail(n_Sigma) = grads_u[j].row(m) * J;

            for (size_t k = 0; k < p; ++k)
            {
                size_t ind = (k * (k + 3) / 2);
                size_t indh = ind + n_par_woSigma;
                hess_m_j(indh, indh) += grads_u[j](m, k) * J(k, ind);
            }

            const auto grad_m_j = grads_parm[j].row(m);
            hessians[j] += lse.exp_(j, m) * (hess_m_j + (grad_m_j.transpose() * grad_m_j));
        }
    }

    Eigen::VectorXd grad = Eigen::VectorXd::Zero(n_par);
    Eigen::MatrixXd hess = Eigen::MatrixXd::Zero(n_par, n_par);

    Eigen::RowVectorXd clust_grads_j(n_par);
    for (size_t j = 0; j < N; ++j)
    {
        clust_grads_j = (lse.exp_.row(j) * grads_parm[j]) / lse.sum_exp_(j);
        grad += clust_grads_j.transpose();
        hess += (hessians[j] / lse.sum_exp_(j)) - (clust_grads_j.transpose() * clust_grads_j);
    }
        

    return Rcpp::List::create(
        Rcpp::Named("objective") = -lse.ll,
        Rcpp::Named("gradient") = -grad,
        Rcpp::Named("hessian") = -hess
    );
}

