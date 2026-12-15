template<typename T>
CppAD::vector<T> ll_f(
    const Eigen::Vector<T, Eigen::Dynamic> &u,
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &Z_j,
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &O_j,
    const Rcpp::IntegerVector &y_j,
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &X_j,
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &W_j,
    const Eigen::Vector<T, Eigen::Dynamic> &alpha,
    const Eigen::Vector<T, Eigen::Dynamic> &beta,
    const Eigen::Vector<T, Eigen::Dynamic> &tau,
    const int le_int
)
{
    const int n_alpha = alpha.size();
    const size_t n_j = y_j.size();
    const size_t n_r = Z_j.cols();
    const size_t n_v = O_j.cols();

    const Eigen::Vector<T, Eigen::Dynamic> r = u.head(n_r);
    const Eigen::Vector<T, Eigen::Dynamic> v = u.tail(n_v);

    CppAD::vector<T> ll_j(1);
    ll_j[0] = T(0.0);        

    for (size_t i = 0; i < n_j; ++i)
    {

        T aa_ij = X_j.row(i).dot(beta) + (Z_j.row(i).dot(r));
        T b_ij = CppAD::exp( -0.5 * (W_j.row(i).dot(tau) + (O_j.row(i).dot(v))));
        
        ll_j[0] += calc_log_p_ij<T>(
            y_j(i) - 1,
            aa_ij,
            b_ij,
            alpha,
            n_alpha,
            le_int
        );
    }

    return ll_j;
}

template<typename T>
CppAD::vector<T> ll_f(
    const Eigen::Vector<T, Eigen::Dynamic> &pts_m,
    const Eigen::Vector<T, Eigen::Dynamic> &a_j,
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &A_j,
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &Z_j,
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &O_j,
    const Rcpp::IntegerVector &y_j,
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &X_j,
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &W_j,
    const Eigen::Vector<T, Eigen::Dynamic> &alpha,
    const Eigen::Vector<T, Eigen::Dynamic> &beta,
    const Eigen::Vector<T, Eigen::Dynamic> &tau,
    const int le_int
)
{
    const int n_alpha = alpha.size();
    const size_t n_j = y_j.size();
    const size_t n_r = Z_j.cols();
    const size_t n_v = O_j.cols();

    const Eigen::Vector<T, Eigen::Dynamic> a_j_r = a_j.head(n_r);
    const Eigen::Vector<T, Eigen::Dynamic> a_j_v = a_j.tail(n_v);

    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> A_j_rr = A_j.block(
        0, 0, n_r, n_r
    );

    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> A_j_rv = A_j.block(
        0, n_r, n_r, n_v
    );

    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> A_j_vv = A_j.block(
        n_r, n_r, n_v, n_v
    );

    Eigen::Vector<T, Eigen::Dynamic> mu_adj(2);
    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> cov_adj(2, 2);

    CppAD::vector<T> ll_j(n_j);       

    for (size_t i = 0; i < n_j; ++i)
    {
        const auto Z_ij = Z_j.row(i);
        const auto O_ij = O_j.row(i);

        mu_adj(0) = Z_ij.dot(a_j_r);
        mu_adj(1) = O_ij.dot(a_j_v);

        cov_adj(0, 0) = (Z_ij * A_j_rr * Z_ij.transpose())(0, 0);
        cov_adj(1, 0) = cov_adj(0, 1) = (Z_ij * A_j_rv * O_ij.transpose())(0, 0);
        cov_adj(1, 1) = (O_ij * A_j_vv * O_ij.transpose())(0, 0);

        Eigen::LLT<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> cov_adj_llt = cov_adj.llt();

        if (cov_adj_llt.info() != Eigen::Success)
            throw std::runtime_error("adjusted Covariance-Matrix was not positive definite while recording tape!");

        // now Cholesky
        //Eigen::Vector<T, 2> d = mu_adj + (cov_adj.llt().matrixL() * pts_m);
        Eigen::Vector<T, 2> d = mu_adj + (cov_adj_llt.matrixL() * pts_m);

        T aa_ij = X_j.row(i).dot(beta) + d(0);
        T b_ij = CppAD::exp( -0.5 * (W_j.row(i).dot(tau) + d(1)));
        
        ll_j[i] = calc_log_p_ij<T>(
            y_j(i) - 1,
            aa_ij,
            b_ij,
            alpha,
            n_alpha,
            le_int
        );
    }

    return ll_j;
}