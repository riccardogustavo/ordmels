Rcpp::List eval_gh_qmc_va_(
    const Eigen::VectorXd &Xi_parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    ADTapeSet *ADTS_ptr
)
{
    if (pts.cols() != NPTSVA)
        throw std::runtime_error("When using VA, only pts of dimension 2 need to be given!!!");

    const size_t N = ADTS_ptr->get_N();
    const size_t p = ADTS_ptr->get_p();
    const size_t n_par = ADTS_ptr->get_n_par();
    const size_t n_Sigma = ADTS_ptr->get_n_Sigma();
    const size_t n_par_woSigma = ADTS_ptr->get_n_par_woSigma();
    const size_t n_Xi = ADTS_ptr->get_n_Xi();
    const size_t n_Xi_j = p + n_Sigma;
    const size_t n_Xi_theta = n_Xi + n_par_woSigma;
    const size_t n_all = n_Xi + n_par;

    const size_t M = log_a.size();

    Eigen::VectorXd wgh = log_a.array().exp();

    const size_t n_Xi_j_Sigma = n_Xi_j + n_Sigma;
    d_vector a_j_A_j_Sigma(n_Xi_j_Sigma);
    for (size_t i = 0; i < n_Xi_j_Sigma; ++i)
        a_j_A_j_Sigma[i] = (i < n_Xi_j) ? 0.0 : Xi_parm[n_Xi + n_par_woSigma + (i - n_Xi_j)];

    const size_t n_Xi_j_theta = n_Xi_j + n_par_woSigma;
    d_vector a_j_A_j_theta(n_Xi_j_theta);
    for (size_t i = 0; i < n_Xi_j_theta; ++i)
        a_j_A_j_theta[i] = (i < n_Xi_j) ? 0.0 : Xi_parm(n_Xi + (i - n_Xi_j));

    // set up sparse matrix
    size_t n_triplets = 0;
    n_triplets += 2 * n_pairs(n_Xi_j);
    n_triplets += n_pairs(n_par_woSigma) + n_pairs(n_Sigma);
    n_triplets += n_Sigma * n_Xi_j;
    n_triplets += n_par_woSigma * n_Xi_j;
    n_triplets *= N;

    std::vector<Trip_d> tripletList;
    tripletList.reserve(n_triplets);

    size_t Xi_ind_next = 0;
    size_t Xi_ind = 0;

    double ll = 0.0;
    Eigen::VectorXd grad = Eigen::VectorXd::Zero(n_Xi + n_par);

    for (size_t j = 0; j < N; ++j)
    {
        // extract a_j and A_j
        for (size_t i = 0; i < n_Xi_j; ++i)
        {
            a_j_A_j_Sigma[i] = Xi_parm[Xi_ind_next];
            a_j_A_j_theta[i] = Xi_parm[Xi_ind_next];
            ++Xi_ind_next;
        }

        ll += ADTS_ptr->va_Forward_zero(a_j_A_j_Sigma)[0];

        Eigen::VectorXd grad_Xi_j(n_Xi_j);
        Eigen::VectorXd grad_Sigma_j(n_Sigma);
        Eigen::VectorXd grad_theta_j = Eigen::VectorXd::Zero(n_par_woSigma);

        
        d_vector w_d(1, 1.0);
        d_vector x_d(n_Xi_j_Sigma, 0.0);

        for (size_t k = 0; k < n_Xi_j_Sigma; ++k)
        {
            x_d[k] = 1.0;

            ADTS_ptr->va_Forward_one(
                x_d
            );
            d_vector f1 = ADTS_ptr->va_Reverse_two(
                w_d
            );

            if (k == 0)
            {
                for (size_t i = 0; i < n_Xi_j; ++i)
                    grad_Xi_j(i) = f1[i * 2];

                for (size_t i = n_Xi_j; i < n_Xi_j_Sigma; ++i)
                    grad_Sigma_j(i - n_Xi_j) = f1[i * 2];                
            }

            if (k < n_Xi_j)
            {
                size_t col = Xi_ind + k;  
                // only lower triangle 
                for (size_t i = k; i < n_Xi_j; ++i)
                    tripletList.push_back(Trip_d(Xi_ind + i, col, f1[(i * 2) + 1]));

                for (size_t i = n_Xi_j; i < n_Xi_j_Sigma; ++i)
                    tripletList.push_back(Trip_d(n_Xi_theta + (i - n_Xi_j), col, f1[(i * 2) + 1]));                
                          
            }
            else
            {
                size_t col = n_Xi_theta + (k - n_Xi_j);
                for (size_t i = k; i < n_Xi_j_Sigma; ++i)
                    tripletList.push_back(Trip_d(n_Xi_theta + (i - n_Xi_j), col, f1[(i * 2) + 1]));
            }

            x_d[k] = 0.0;
        }
      
        Eigen::MatrixXd H_j = Eigen::MatrixXd::Zero(n_Xi_j_theta, n_Xi_j_theta);

        for (size_t m = 0; m < M; ++m)
        {           
            d_vector pts_m_vec = get_parms<Eigen::RowVectorXd, d_vector>(
                pts.row(m), NPTSVA
            );

            ADTS_ptr->ll_f_expanded_new_dynamic(j, pts_m_vec);
            d_vector ll_j_m = ADTS_ptr->ll_f_expanded_Forward_zero(j, a_j_A_j_theta);

            double wgh_m = wgh(m);
            double ll_jm = 0.0;

            //d_vector w_d(n_ij, 0.0);
            size_t n_ij = ll_j_m.size();
            for (size_t i = 0; i < n_ij; ++i)
                ll_jm += ll_j_m[i];

            d_vector w_d(n_ij, wgh_m);
            d_vector x_d(n_Xi_j_theta, 0.0);
            // übera alle outputs aufsummieren

            for (size_t k = 0; k < n_Xi_j_theta; ++k)
            {
                x_d[k] = 1.0;
                ADTS_ptr->ll_f_expanded_Forward_one(
                    j,
                    x_d
                );

                d_vector f1 = ADTS_ptr->ll_f_expanded_Reverse_two(
                    j,
                    w_d
                );

                if (k == 0)
                {
                    for (size_t i = 0; i < n_Xi_j; ++i)
                        grad_Xi_j[i] += f1[(i * 2)];
                        
                    for (size_t i = n_Xi_j; i < n_Xi_j_theta; ++i)
                        grad_theta_j[i - n_Xi_j] += f1[(i * 2)];
                }

                for (size_t i = k; i < n_Xi_j_theta; ++i)
                    H_j(i, k) += f1[2 * i + 1];

                x_d[k] = 0.0;
            }

            ll += ll_jm * wgh_m;
        }

        auto glob = [&](size_t i) {
            return (i < n_Xi_j) ? Xi_ind + i : n_Xi + (i - n_Xi_j);
        };
        for (size_t k = 0; k < n_Xi_j_theta; ++k)
            for (size_t i = k; i < n_Xi_j_theta; ++i)
                tripletList.push_back(Trip_d(glob(i), glob(k), H_j(i, k)));
        
        grad.segment(Xi_ind, n_Xi_j) += grad_Xi_j;
        grad.segment(n_Xi, n_par_woSigma) += grad_theta_j;
        grad.tail(n_Sigma) += grad_Sigma_j;

        Xi_ind += n_Xi_j; 
    }
    
    Eigen::SparseMatrix<double> mat_lower(n_all, n_all);
    mat_lower.setFromTriplets(tripletList.begin(), tripletList.end());

    return Rcpp::List::create(
        Rcpp::Named("objective") = -ll,
        Rcpp::Named("gradient") = -grad,
        Rcpp::Named("hessian") = Eigen::SparseMatrix<double>((-mat_lower).selfadjointView<Eigen::Lower>())
    );
}

double eval_nll_gh_qmc_va_(
    const Eigen::VectorXd &Xi_parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    ADTapeSet *ADTS_ptr
)
{
    if (pts.cols() != NPTSVA)
        throw std::runtime_error("When using VA, only pts of dimension 2 need to be given!!!");

    const size_t N = ADTS_ptr->get_N();
    const size_t p = ADTS_ptr->get_p();
    const size_t n_Sigma = ADTS_ptr->get_n_Sigma();
    const size_t n_par_woSigma = ADTS_ptr->get_n_par_woSigma();
    const size_t n_Xi = ADTS_ptr->get_n_Xi();
    const size_t n_Xi_j = p + n_Sigma;

    const size_t M = log_a.size();

    Eigen::VectorXd wgh = log_a.array().exp();

    const size_t n_Xi_j_Sigma = n_Xi_j + n_Sigma;
    d_vector a_j_A_j_Sigma(n_Xi_j_Sigma);
    for (size_t i = 0; i < n_Xi_j_Sigma; ++i)
        a_j_A_j_Sigma[i] = (i < n_Xi_j) ? 0.0 : Xi_parm[n_Xi + n_par_woSigma + (i - n_Xi_j)];

    const size_t n_Xi_j_theta = n_Xi_j + n_par_woSigma;
    d_vector a_j_A_j_theta(n_Xi_j_theta);
    for (size_t i = 0; i < n_Xi_j_theta; ++i)
        a_j_A_j_theta[i] = (i < n_Xi_j) ? 0.0 : Xi_parm(n_Xi + (i - n_Xi_j));

    double ll = 0.0;

    size_t Xi_ind_next = 0;

    for (size_t j = 0; j < N; ++j)
    {
        // extract a_j and A_j
        for (size_t i = 0; i < n_Xi_j; ++i)
        {
            a_j_A_j_Sigma[i] = Xi_parm[Xi_ind_next];
            a_j_A_j_theta[i] = Xi_parm[Xi_ind_next];
            ++Xi_ind_next;
        }

        ll += ADTS_ptr->va_Forward_zero(a_j_A_j_Sigma)[0];

        for (size_t m = 0; m < M; ++m)
        {           
            d_vector pts_m_vec = get_parms<Eigen::RowVectorXd, d_vector>(
                pts.row(m), NPTSVA
            );

            ADTS_ptr->ll_f_expanded_new_dynamic(j, pts_m_vec);
            d_vector ll_j_m = ADTS_ptr->ll_f_expanded_Forward_zero(j, a_j_A_j_theta);

            double wgh_m = wgh(m);
            double ll_jm = 0.0;

            //d_vector w_d(n_ij, 0.0);
            size_t n_ij = ll_j_m.size();
            for (size_t i = 0; i < n_ij; ++i)
                ll_jm += ll_j_m[i];

            ll += ll_jm * wgh_m;
        }
    }

    return -ll;
}

double eval_nllgrad_gh_qmc_va_(
    Eigen::VectorXd &grad,
    const Eigen::VectorXd &Xi_parm,
    const Eigen::MatrixXd &pts,
    const Eigen::VectorXd &log_a,
    ADTapeSet *ADTS_ptr
)
{
    if (pts.cols() != NPTSVA)
        throw std::runtime_error("When using VA, only pts of dimension 2 need to be given!!!");

    grad = Eigen::VectorXd::Zero(Xi_parm.size());

    const size_t N = ADTS_ptr->get_N();
    const size_t p = ADTS_ptr->get_p();
        const size_t n_par = ADTS_ptr->get_n_par();
    const size_t n_Sigma = ADTS_ptr->get_n_Sigma();
    const size_t n_par_woSigma = ADTS_ptr->get_n_par_woSigma();
    const size_t n_Xi = ADTS_ptr->get_n_Xi();
    const size_t n_Xi_j = p + n_Sigma;
    const size_t n_Xi_j_Sigma = n_Xi_j + n_Sigma;
    const size_t n_Xi_j_theta = n_Xi_j + n_par_woSigma;

    if (Xi_parm.size() != (n_Xi +  n_par))
    {
        Rcpp::stop("falsche Länge des Xi_parm Vektors!!!");
    }

    const size_t M = log_a.size();

    Eigen::VectorXd wgh = log_a.array().exp();

    d_vector a_j_A_j_Sigma(n_Xi_j_Sigma);
    for (size_t i = 0; i < n_Xi_j_Sigma; ++i)
        a_j_A_j_Sigma[i] = (i < n_Xi_j) ? 0.0 : Xi_parm[n_Xi + n_par_woSigma + (i - n_Xi_j)];


    d_vector a_j_A_j_theta(n_Xi_j_theta);
    for (size_t i = 0; i < n_Xi_j_theta; ++i)
        a_j_A_j_theta[i] = (i < n_Xi_j) ? 0.0 : Xi_parm(n_Xi + (i - n_Xi_j));

    double ll = 0.0;
    Eigen::VectorXd grad_Xi_j(n_Xi_j);

    size_t Xi_ind_next = 0;
    size_t Xi_ind = 0;

    for (size_t j = 0; j < N; ++j)
    {
        // extract a_j and A_j
        for (size_t i = 0; i < n_Xi_j; ++i)
        {
            a_j_A_j_Sigma[i] = Xi_parm[Xi_ind_next];
            a_j_A_j_theta[i] = Xi_parm[Xi_ind_next];
            ++Xi_ind_next;
        }

        ll += ADTS_ptr->va_Forward_zero(a_j_A_j_Sigma)[0];

        d_vector grad_Xi_j_Sigma_j_vec = ADTS_ptr->va_reverse_one();
        MapVXd grad_Xi_j_Sigma_j(grad_Xi_j_Sigma_j_vec.data(), n_Xi_j + n_Sigma);
        grad_Xi_j = grad_Xi_j_Sigma_j.head(n_Xi_j);
        grad.tail(n_Sigma) += grad_Xi_j_Sigma_j.tail(n_Sigma);

        Eigen::VectorXd grad_theta_j = Eigen::VectorXd::Zero(n_par_woSigma);

        for (size_t m = 0; m < M; ++m)
        {           
            d_vector pts_m_vec = get_parms<Eigen::RowVectorXd, d_vector>(
                pts.row(m), NPTSVA
            );

            ADTS_ptr->ll_f_expanded_new_dynamic(j, pts_m_vec);
            d_vector ll_j_m = ADTS_ptr->ll_f_expanded_Forward_zero(j, a_j_A_j_theta);

            double wgh_m = wgh(m);
            double ll_jm = 0.0;            
            size_t n_ij = ll_j_m.size();
            for (size_t i = 0; i < n_ij; ++i)
                ll_jm += ll_j_m[i];

            ll += ll_jm * wgh_m;

            d_vector w_d(n_ij, wgh_m);
            d_vector grad_Xi_j_theta_j_vec = ADTS_ptr->ll_f_expanded_Reverse_one(j, w_d);

            // continue here
            MapVXd grad_Xi_j_theta_j(grad_Xi_j_theta_j_vec.data(), n_Xi_j_theta);

            grad_theta_j += grad_Xi_j_theta_j.tail(n_par_woSigma);
            grad_Xi_j += grad_Xi_j_theta_j.head(n_Xi_j);
        }

        grad.segment(Xi_ind, n_Xi_j) += grad_Xi_j;
        grad.segment(n_Xi, n_par_woSigma) += grad_theta_j;
        Xi_ind += n_Xi_j;
    }

    grad = -grad;
    return -ll;
}