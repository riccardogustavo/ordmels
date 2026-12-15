void ADTapeSet::record_ll_f(
    const Eigen::VectorXd &parm,
    const int n_gamma,
    const Rcpp::List &X_js,
    const Rcpp::List &Z_js,
    const Rcpp::List &W_js,
    const Rcpp::List &O_js,
    const Rcpp::List &y_js,
    const int le_int
)
{
    this->ADFuns_ll_f.resize(this->N);

    ADd1_vector u_theta(this->n_par_p_theta);
    for (size_t i = 0; i < this->n_par_p_theta; ++i)
        u_theta[i] = (i < this->p) ? 0.0 : parm(i - this->p);
        
    for (size_t j = 0; j < this->N; ++j)
    {
        // maybe put this in Function get_Design_matrices
        // with nullable W_js for RI-Only models
        const MatrixXADd1 X_j = Rcpp::as<MapMXd>(X_js[j]).cast<ADd1>();
        const MatrixXADd1 Z_j = Rcpp::as<MapMXd>(Z_js[j]).cast<ADd1>();
        const MatrixXADd1 W_j = Rcpp::as<MapMXd>(W_js[j]).cast<ADd1>();
        const MatrixXADd1 O_j = Rcpp::as<MapMXd>(O_js[j]).cast<ADd1>();

        const Rcpp::IntegerVector y_j = y_js[j];

        AbortRecordingOnExit<double> abortTapeOnError;
        CppAD::Independent(u_theta);

        VectorXADd1 alpha(this->n_gamma + 1);
        VectorXADd1 beta(this->n_beta);
        VectorXADd1 tau(this->n_tau);
        VectorXADd1 d(this->p);

        size_t parm_ind = 0;

        unpack_parms<ADd1_vector, VectorXADd1>(
            u_theta,
            d,
            alpha,
            beta,
            tau,
            parm_ind
        );          

        ADd1_vector ll_j = ll_f<ADd1>(
            d,
            Z_j,
            O_j,
            y_j,
            X_j,
            W_j,
            alpha,
            beta,
            tau,
            le_int
        );

        CppAD::ADFun<double> f(u_theta, ll_j);

        f.optimize();

        this->ADFuns_ll_f[j] = f;
    }
}

void ADTapeSet::record_ll_f_expanded(
    const Eigen::VectorXd &parm,
    const int n_gamma,
    const Rcpp::List &X_js,
    const Rcpp::List &Z_js,
    const Rcpp::List &W_js,
    const Rcpp::List &O_js,
    const Rcpp::List &y_js,
    const int le_int
)
{
    size_t n_pts_va = NPTSVA;

    this->ADFuns_ll_f_expanded.resize(this->N);

    size_t n_Xi_j = this->p + this->n_Sigma;
    size_t n_Xi_j_theta = n_Xi_j + this->n_par_woSigma;
    ADd1_vector a_j_A_j_theta(n_Xi_j_theta);
    for (size_t i = 0; i < n_Xi_j_theta; ++i)
        a_j_A_j_theta[i] = (i < n_Xi_j ? 0.0 : parm(i - n_Xi_j));

    ADd1_vector pts_m_vec(n_pts_va);
    for (size_t i = 0; i < n_pts_va; ++i)
        pts_m_vec[i] = 0.0;
        
    for (size_t j = 0; j < this->N; ++j)
    {
        const MatrixXADd1 X_j = Rcpp::as<MapMXd>(X_js[j]).cast<ADd1>();
        const MatrixXADd1 Z_j = Rcpp::as<MapMXd>(Z_js[j]).cast<ADd1>();
        const MatrixXADd1 W_j = Rcpp::as<MapMXd>(W_js[j]).cast<ADd1>();
        const MatrixXADd1 O_j = Rcpp::as<MapMXd>(O_js[j]).cast<ADd1>();

        const Rcpp::IntegerVector y_j = y_js[j];

        AbortRecordingOnExit<double> abortTapeOnError;
        CppAD::Independent(a_j_A_j_theta, pts_m_vec);

        MapVXADd1 pts_m(pts_m_vec.data(), n_pts_va);

        MapVXADd1 a_j(a_j_A_j_theta.data(), this->p);

        size_t parm_ind = this->p;

        MatrixXADd1 l_A_j = MatrixXADd1::Zero(p, p);
        MatrixXADd1 L_A_j = MatrixXADd1::Zero(p, p);
        unpack_Sigma<ADd1_vector, VectorXADd1, MatrixXADd1>(
            a_j_A_j_theta, this->p, this->n_Sigma,
            l_A_j, L_A_j, parm_ind
        );
        MatrixXADd1 A_j = L_A_j * L_A_j.transpose();

        VectorXADd1 alpha(this->n_gamma + 1);
        VectorXADd1 beta(this->n_beta);
        VectorXADd1 tau(this->n_tau);
        unpack_parms<ADd1_vector, VectorXADd1>(
            a_j_A_j_theta,
            alpha,
            beta,
            tau,
            parm_ind
        );          

        ADd1_vector ll_j = ll_f<ADd1>(
            pts_m,
            a_j,
            A_j,
            Z_j,
            O_j,
            y_j,
            X_j,
            W_j,
            alpha,
            beta,
            tau,
            le_int
        );

        CppAD::ADFun<double> f(a_j_A_j_theta, ll_j);

        f.optimize();

        this->ADFuns_ll_f_expanded[j] = f;
    }
}

void ADTapeSet::record_ll_f_u(
    const Eigen::VectorXd &parm,
    const int n_gamma,
    const Rcpp::List &X_js,
    const Rcpp::List &Z_js,
    const Rcpp::List &W_js,
    const Rcpp::List &O_js,
    const Rcpp::List &y_js,
    const int le_int
)
{
    this->ADFuns_ll_f_u.resize(this->N);

    ADd2_vector u_AD2(this->p, ADd1(0.0));

    ADd2_vector theta_AD2 = get_parms<Eigen::VectorXd, ADd2_vector>(
        parm, this->n_par_woSigma
    );

    for (size_t j = 0; j < this->N; ++j)
    {
        const MatrixXADd2 X_j = Rcpp::as<MapMXd>(X_js[j]).cast<ADd2>();
        const MatrixXADd2 Z_j = Rcpp::as<MapMXd>(Z_js[j]).cast<ADd2>();
        const MatrixXADd2 W_j = Rcpp::as<MapMXd>(W_js[j]).cast<ADd2>();
        const MatrixXADd2 O_j = Rcpp::as<MapMXd>(O_js[j]).cast<ADd2>();
        const Rcpp::IntegerVector y_j = y_js[j];

        AbortRecordingOnExit<ADd1> abortTapeOnError;
        CppAD::Independent(u_AD2, theta_AD2);
        
        MapVXADd2 u_AD2_eigen(u_AD2.data(), this->p);

        VectorXADd2 alpha_2(n_gamma + 1);
        VectorXADd2 beta_2(n_beta);
        VectorXADd2 tau_2(n_tau);                

        // unpack theta_AD
        size_t ind = 0;
        unpack_parms<ADd2_vector, VectorXADd2>(
            theta_AD2,
            alpha_2,
            beta_2,
            tau_2,
            ind
        );
        
        ADd2_vector ll_j = ll_f<ADd2>(
            u_AD2_eigen,
            Z_j,
            O_j,
            y_j,
            X_j,
            W_j,
            alpha_2,
            beta_2,
            tau_2,
            le_int
        );

        CppAD::ADFun<ADd1> f(u_AD2, ll_j);

        f.optimize();
        
        this->ADFuns_ll_f_u[j] = f;
    }

}

// Der Function-Pointer könnte auch ein Attribut der Klasse sein?
void ADTapeSet::record_df2_dudtheta(
    eval_grad_ll_f_u_Fun eval_grad_ll_f_u,
    const Eigen::VectorXd &parm
)
{
    this->ADFuns_df2_dudtheta.resize(this->N);

    ADd1_vector u_AD1(this->p, 0.0);

    ADd1_vector theta_AD1 = get_parms<Eigen::VectorXd, ADd1_vector>(
        parm, this->n_par_woSigma
    );

    for (size_t j = 0; j < this->N; ++j)
    {
        AbortRecordingOnExit<double> abortTapeOnError;
        CppAD::Independent(theta_AD1, u_AD1);

        ADd1_vector df2_dudtheta = eval_grad_ll_f_u(
            j, u_AD1, theta_AD1, this
        );

        CppAD::ADFun<double> f(theta_AD1, df2_dudtheta);

        f.optimize();

        this->ADFuns_df2_dudtheta[j] = f;
    }

}

void ADTapeSet::record_dchol_ninv_hess_duparm(
    const Eigen::MatrixXd &modes,
    const Eigen::VectorXd &parm
)
{
    // Careful! Tape for Hessian (ll_f_u) has to be recorded befor calling this function!
    if (this->ADFuns_ll_f_u.size() != this->N)
        throw std::runtime_error("ll_f_u ADFunction have not been recorded yet!!!");

    this->ADFuns_dchol_hess_ninv_dparm.resize(this->N);

    ADd1_vector u_theta_Sigma_AD1(this->p + this->n_par);
    for (size_t i = 0; i < this->n_par; ++i)
        u_theta_Sigma_AD1[i + this->p] = parm(i);

    for (size_t j = 0; j < this->N; ++j)
    {
        if (this->ADFuns_ll_f_u[j].size_var() == 0)
            throw std::runtime_error("ll_f_u ADFunctions have not been recorded yet!!!");

        for (size_t i = 0; i < this->p; ++i)
            u_theta_Sigma_AD1[i] = modes(j, i);

        AbortRecordingOnExit<double> abortTapeOnError;
        CppAD::Independent(u_theta_Sigma_AD1);

        size_t parm_ind = 0;
        ADd1_vector u_AD1 = get_parms<ADd1_vector, ADd1_vector>(
            u_theta_Sigma_AD1, this->p, parm_ind
        );
        ADd1_vector theta_AD1 = get_parms<ADd1_vector, ADd1_vector>(
            u_theta_Sigma_AD1, this->n_par_woSigma, parm_ind
        );

        this->ADFuns_ll_f_u[j].new_dynamic(theta_AD1);

        ADd1_vector hess_u_j_AD1_vec = this->ll_f_u_Hessian(j, u_AD1);

        MapMXADd1 hess_u_j(hess_u_j_AD1_vec.data(), p, p);

        size_t ind = this->n_par_p_theta;
        MatrixXADd1 l(p, p);
        MatrixXADd1 L(p, p);
        unpack_Sigma<ADd1_vector, VectorXADd1, MatrixXADd1>(
            u_theta_Sigma_AD1, p, n_Sigma,
            l, L, ind            
        );       
        Eigen::LDLT<MatrixXADd1> Sigma_ldlt = (L * L.transpose()).ldlt();
        if (Sigma_ldlt.info() != Eigen::Success) {
            throw std::runtime_error("Bad starting values for Sigma! Sigma is numerically not solvable");
        }

        //hess_u_j -= Sigma_inv;
        hess_u_j -= Sigma_ldlt.solve(MatrixXADd1::Identity(p, p));

        MatrixXADd1 chol_hess_u_j_ninv = ninv_llt<ADd1>(hess_u_j);

        ADd1_vector chol_hess_u_j_ninv_outvector(this->n_Sigma);
        size_t i = 0;
        for (size_t row = 0; row < p; ++row)
            for (size_t col = 0; col <= row; ++col)
                chol_hess_u_j_ninv_outvector[i++] = chol_hess_u_j_ninv(row, col);

        CppAD::ADFun<double> f(u_theta_Sigma_AD1, chol_hess_u_j_ninv_outvector);

        f.optimize();

        this->ADFuns_dchol_hess_ninv_dparm[j] = f;
    }
}

void ADTapeSet::record_va()
{
    const size_t n_par = this->p + (2 * this->n_Sigma);
    ADd1_vector par_AD(n_par);
    for (size_t i = 0; i < n_par; ++i)
        par_AD[i] = 0.0;

    AbortRecordingOnExit<double> abortTapeOnError;
    CppAD::Independent(par_AD);

    VectorXADd1 a_j = get_parms<ADd1_vector, VectorXADd1>(
        par_AD, this->p
    );

    size_t parm_ind = p;
    MatrixXADd1 l_A_j = MatrixXADd1::Zero(this->p, this->p);
    MatrixXADd1 L_A_j = MatrixXADd1::Zero(this->p, this->p);
    unpack_Sigma<ADd1_vector, VectorXADd1, MatrixXADd1>(
        par_AD, this->p, this->n_Sigma, l_A_j, L_A_j, parm_ind
    );
    MatrixXADd1 A_j = L_A_j * L_A_j.transpose();
    ADd1 logdet_A_j = logchol_to_logdet<ADd1>(l_A_j);

    MatrixXADd1 l = MatrixXADd1::Zero(this->p, this->p);
    MatrixXADd1 L = MatrixXADd1::Zero(this->p, this->p);
    unpack_Sigma<ADd1_vector, VectorXADd1, MatrixXADd1>(
        par_AD, this->p, this->n_Sigma, l, L, parm_ind
    );

    ADd1 logdet_Sigma = logchol_to_logdet<ADd1>(l);
    Eigen::LDLT<MatrixXADd1> Sigma_ldlt = (L * L.transpose()).ldlt();

    ADd1_vector ll_j(1);
    ll_j[0] = logdet_A_j - logdet_Sigma;
    ll_j[0] += ADd1(this->p);
    ll_j[0] -= Sigma_ldlt.solve(A_j + (a_j * a_j.transpose())).trace();
    ll_j[0] *= ADd1(0.5);

    CppAD::ADFun<double> f(par_AD, ll_j);

    f.optimize();

    this->ADFun_va = f;

}

void ADTapeSet::record_eva(
    const Eigen::VectorXd &parm
)
{
    // Careful! Tape for Hessian (ll_f_u) has to be recorded befor calling this function!
    if (this->ADFuns_ll_f_u.size() != this->N)
        throw std::runtime_error("ll_f_u ADFunction have not been recorded yet!!!");

    size_t n_all_par = this->n_Xi + this->n_par;

    ADd1_vector Xi_parm_ADd1(n_all_par);
    for (size_t i = 0; i < this->n_Xi; ++i)
        Xi_parm_ADd1[i] = 0.0;
    for (size_t i = 0; i < this->n_par; ++i)
        Xi_parm_ADd1[this->n_Xi + i] = parm(i);

    AbortRecordingOnExit<double> abortTapeOnError;
    CppAD::Independent(Xi_parm_ADd1);

    size_t parm_ind = this->n_Xi;

    ADd1_vector theta_vec = get_parms<ADd1_vector, ADd1_vector>(
        Xi_parm_ADd1, this->n_par_woSigma, parm_ind
    );

    MatrixXADd1 l = MatrixXADd1::Zero(this->p, this->p);
    MatrixXADd1 L = MatrixXADd1::Zero(this->p, this->p);
    unpack_Sigma<ADd1_vector, VectorXADd1, MatrixXADd1>(
        Xi_parm_ADd1,
        this->p,
        this->n_Sigma,
        l,
        L,
        parm_ind
    );

    ADd1 logdet_Sigma = logchol_to_logdet<ADd1>(l);
    Eigen::LDLT<MatrixXADd1> Sigma_ldlt = (L * L.transpose()).ldlt();

    ADd1_vector ll(1);
    ll[0] = 0.0;

    size_t Xi_cluster_ind = 0;

    for (size_t j = 0; j < this->N; ++j)
    {
        // get a_j and A_j
        ADd1_vector a_j_vec = get_parms<ADd1_vector, ADd1_vector>(
            Xi_parm_ADd1, this->p, Xi_cluster_ind
        );
        MapVXADd1 a_j(a_j_vec.data(), this->p);

        MatrixXADd1 l_A_j = MatrixXADd1::Zero(this->p, this->p);
        MatrixXADd1 L_A_j = MatrixXADd1::Zero(this->p, this->p);
        unpack_Sigma<ADd1_vector, VectorXADd1, MatrixXADd1>(
            Xi_parm_ADd1, this->p, this->n_Sigma, l_A_j, L_A_j, Xi_cluster_ind
        );

        MatrixXADd1 A_j = L_A_j * L_A_j.transpose();
        ADd1 logdet_A_j = logchol_to_logdet<ADd1>(l_A_j);

        this->ADFuns_ll_f_u[j].new_dynamic(theta_vec);
        
        ll[0] += this->ADFuns_ll_f_u[j].Forward(0, a_j_vec)[0];
        
        ADd1_vector hess_j_vec = this->ADFuns_ll_f_u[j].Hessian(a_j_vec, 0);
        MapMXADd1 hess_j(hess_j_vec.data(), p, p);

        //MatrixXADd1 hess_j_pd = -make_pd_chol(-hess_j);

        //ADd1 ll_j = (hess_j_pd * A_j).trace();

        ADd1 ll_j = softminZero<ADd1>((hess_j * A_j).trace());
        ll_j += logdet_A_j - logdet_Sigma;
        ll_j -= (Sigma_ldlt.solve(A_j + (a_j * a_j.transpose()))).trace();
        ll_j += this->p;
        ll_j *= 0.5;
        ll[0] += ll_j;

    }

    CppAD::ADFun<double> f(Xi_parm_ADd1, ll);
    f.optimize();

    b_vector select_domain(n_all_par);
    for (size_t i = 0; i < n_all_par; ++i)
        select_domain[i] = true;

    b_vector select_range(1);
    select_range[0] = true;

    f.for_hes_sparsity(
        select_domain, select_range, false, this->hes_pattern
    );

    CppAD::sparse_rcv<s_vector, d_vector> sset(this->hes_pattern);
    this->subset = sset;

    this->coloring = "cppad.symmetric";

    this->ADFun_eva = f;

}