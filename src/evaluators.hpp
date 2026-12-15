ADd1_vector eval_grad_ll_f_u(
    const size_t j,
    const ADd1_vector &u_AD1,
    const ADd1_vector &theta_AD1,
    ADTapeSet *ADTS_ptr
)
{
    // you can make a conditional with a new indicator variable
    // to determine weather this should be done or weather gradient should
    // be computed analytically
    ADTS_ptr->ll_f_u_new_dynamic(
        j, theta_AD1
    );

    ADTS_ptr->ll_f_u_Forward(
        j, u_AD1
    );

    return ADTS_ptr->ll_f_u_Reverse(j);
}

// ATTENTION !!! WORK TO BE DONE MAYBE
// later maybe change this to optionally taking a function that evaluates analytically
// maybe create a struct "basic info" that contains n_Sigma, p, n_par_woSigma, ... etc etc!
// ADTS könnte einen std::vector mit einem struct beinhalten, der für jedes Cluster die Matrizen
// abspeichert, aber nur, falls iwo kein AD aufgenommen wird!!!
// Der Function-Pointer könnte auch ein Attribut der Klasse sein!
Rcpp::List eval_nll_single_cluster_(
    const Eigen::VectorXd &u,
    const Eigen::VectorXd &parm,
    const size_t j,
    ADTapeSet *ADTS_ptr
)
{
    size_t n_Sigma = ADTS_ptr->get_n_Sigma();
    size_t p = ADTS_ptr->get_p();
    size_t n_par_woSigma = ADTS_ptr->get_n_par_woSigma();

    Eigen::MatrixXd l = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd L = Eigen::MatrixXd::Zero(p, p);

    size_t parm_ind = ADTS_ptr->get_n_par() - n_Sigma;
    unpack_Sigma<Eigen::VectorXd, Eigen::VectorXd, Eigen::MatrixXd>(
        parm,
        p,
        n_Sigma,
        l,
        L,
        parm_ind
    );
    Eigen::LDLT<Eigen::MatrixXd> Sigma_ldlt = (L * L.transpose()).ldlt();

    double Sigma_logdet = logchol_to_logdet<double>(l);

    // make the following an exchangeable function giving back a struct (?)
    ADd1_vector u_ADd1 = get_parms<Eigen::VectorXd, ADd1_vector>(
        u, p
    );

    ADd1_vector theta_ADd1 = get_parms<Eigen::VectorXd, ADd1_vector>(
        parm, n_par_woSigma
    );

    ADTS_ptr->ll_f_u_new_dynamic(j, theta_ADd1);

    double ll_j = CppAD::Value(ADTS_ptr->ll_f_u_Forward(j, u_ADd1)[0]);

    ADd1_vector grad_u_j_ADd = ADTS_ptr->ll_f_u_Reverse(j);
    Eigen::VectorXd grad_u_j(p);
    for (size_t i = 0; i < p; ++i)
        grad_u_j(i) = CppAD::Value(grad_u_j_ADd.data()[i]);

    // !!! for more complex functions, this can be Optimized using Reverse_2
    // (like in variational approximations)
    Eigen::MatrixXd hess_u_j = ADTS_ptr->ll_f_u_Hessian_MXD(j, u_ADd1);

    ll_j += log_mvdnorm(p, Sigma_logdet, u, Sigma_ldlt);

    //grad_u_j -= Sigma_inv * u;
    grad_u_j -= Sigma_ldlt.solve(u);

    //hess_u_j -= Sigma_inv;
    hess_u_j -= Sigma_ldlt.solve(Eigen::MatrixXd::Identity(p, p));

    return Rcpp::List::create(
        Rcpp::Named("value") = -ll_j,
        Rcpp::Named("gradient") = -grad_u_j,
        Rcpp::Named("hessian") = -hess_u_j
    );
}

Eigen::MatrixXd eval_df2_dudthetasigma_(
    const Eigen::VectorXd &u,
    const Eigen::VectorXd &parm,
    const size_t j,
    ADTapeSet *ADTS_ptr
)
{
    size_t n_par = ADTS_ptr->get_n_par();
    size_t p = ADTS_ptr->get_p();
    size_t n_Sigma = ADTS_ptr->get_n_Sigma();
    size_t n_par_woSigma = ADTS_ptr->get_n_par_woSigma();

    Eigen::MatrixXd l = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd L = Eigen::MatrixXd::Zero(p, p);
    size_t parm_ind = n_par - n_Sigma;
    unpack_Sigma<Eigen::VectorXd, Eigen::VectorXd, Eigen::MatrixXd>(
        parm,
        p,
        n_Sigma,
        l,
        L,
        parm_ind
    );
    Eigen::LDLT<Eigen::MatrixXd> Sigma_ldlt = (L * L.transpose()).ldlt();


    std::vector<Eigen::MatrixXd> dSigma_inv_dx = L_to_dSigma_inv_dx(
        L, Sigma_ldlt, n_Sigma
    );

    // from here maybe replace this with analytic function (?)
    d_vector u_d = get_parms<Eigen::VectorXd, d_vector>(
        u, p
    );

    d_vector theta_d = get_parms<Eigen::VectorXd, d_vector>(
        parm, n_par_woSigma
    );

    d_vector df2_dudtheta_d = ADTS_ptr->df2_dudtheta_Jacobian(
        j, u_d, theta_d
    );
    RowMajorMapMXd df2_dudtheta(df2_dudtheta_d.data(), p, n_par_woSigma);

    Eigen::MatrixXd df2_dudthetaSigma(p, n_par);
    df2_dudthetaSigma.leftCols(n_par_woSigma) = df2_dudtheta;
    for (size_t col = n_par_woSigma; col < n_par; ++col)
        df2_dudthetaSigma.col(col) = -(dSigma_inv_dx[col - n_par_woSigma] * u);

    return df2_dudthetaSigma;

}

void eval_dchol_hess_ninv_duparm(
    const Eigen::VectorXd &u,
    const Eigen::VectorXd &parm,
    const size_t j,
    std::vector<Eigen::MatrixXd> &dchol_hess_ninv_du_tensor,
    std::vector<Eigen::MatrixXd> &dchol_hess_ninv_dparm_tensor,
    ADTapeSet *ADTS_ptr
)
{
    size_t n_par = ADTS_ptr->get_n_par();
    size_t p = ADTS_ptr->get_p();
    size_t tens_len = p + n_par;

    d_vector u_theta_Sigma(tens_len);
    for (size_t i = 0; i < tens_len; ++i)
        u_theta_Sigma[i] = (i < p) ? u(i) : parm(i - p);

    d_vector dchol_hess_ninv_duparm_vector
        = ADTS_ptr->dchol_hess_ninv_duparm_Jacobian(
            j, u_theta_Sigma
        );

    size_t ind = 0;
    for (size_t row = 0; row < p; ++row)
    {
        for (size_t col = 0; col <= row; ++col)
        {
            for (size_t par_ind = 0; par_ind < tens_len; ++par_ind)
            {
                // aufspalten in kleiner p vs. größer p, zwei Tensoren
                if (par_ind < p)
                {
                    dchol_hess_ninv_du_tensor[par_ind](row, col)
                        = dchol_hess_ninv_duparm_vector[ind++];
                }
                else
                {
                    dchol_hess_ninv_dparm_tensor[par_ind - p](row, col)
                        = dchol_hess_ninv_duparm_vector[ind++];
                }
            }
        }
    }
}

Rcpp::List eval_eva_(
    const Eigen::VectorXd &Xi_parm,
    ADTapeSet *ADTS_ptr
)
{
    const size_t n_Xi_parm = Xi_parm.size();

    if (n_Xi_parm != (ADTS_ptr->get_n_Xi() +  ADTS_ptr->get_n_par()))
    {
        Rcpp::stop("falsche Länge des Xi_parm Vektors!!!");
    }

    d_vector Xi_parm_vec = get_parms<Eigen::VectorXd, d_vector>(
        Xi_parm, n_Xi_parm
    );

    double ll = ADTS_ptr->eva_forward(Xi_parm_vec)[0];

    d_vector grad_vec = ADTS_ptr->eva_reverse();
    MapVXd grad(grad_vec.data(), n_Xi_parm);

    Eigen::SparseMatrix<double, Eigen::ColMajor> H = ADTS_ptr->eva_sparsehess(
        Xi_parm_vec
    );

    return Rcpp::List::create(
        Rcpp::Named("objective") = -ll,
        Rcpp::Named("gradient") = -grad,
        Rcpp::Named("hessian") = -H
    );
}

double eval_nll_eva_(
    const Eigen::VectorXd &Xi_parm,
    ADTapeSet *ADTS_ptr
)
{
    const size_t n_Xi_parm = Xi_parm.size();

    if (n_Xi_parm != (ADTS_ptr->get_n_Xi() +  ADTS_ptr->get_n_par()))
    {
        Rcpp::stop("falsche Länge des Xi_parm Vektors!!!");
    }

    d_vector Xi_parm_vec = get_parms<Eigen::VectorXd, d_vector>(
        Xi_parm, n_Xi_parm
    );

    double ll = ADTS_ptr->eva_forward(Xi_parm_vec)[0];

    return -ll;
}