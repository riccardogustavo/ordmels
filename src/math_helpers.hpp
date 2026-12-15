size_t n_pairs(
    const size_t x
)
{
    return x * (x + 1) / 2;
}

template<typename T>
inline T plogis_cpp(const T &x)
{
    return CppAD::CondExpGt(
        x,
        T(0.0),
        T(1.0) / (T(1.0) + CppAD::exp(-x)),
        CppAD::exp(x) / (T(1.0) + CppAD::exp(x))
    );
}

template<typename T>
inline T dnorm_cpp(const T &x)
{
    static const T inv_sqrt_2pi = T(1.0) / CppAD::sqrt(T(2.0) * T(M_PI));
    T result = inv_sqrt_2pi * CppAD::exp(T(-0.5) * x * x);
    return result;
}

template<typename T>
inline T pnorm_cpp(const T &x)
{
    // T result = T(0.5) * (T(1.0) + CppAD::erf(x / CppAD::sqrt(T(2.0))));
    return T(0.5) * CppAD::erfc(-x / T(std::numbers::sqrt2));;
}

template<typename T>
T response_fun(int le_int, const T &eta_ij)
{
    switch(le_int)
    {
        case 0:
            return plogis_cpp<T>(eta_ij);
            break;
        case 1:
            return pnorm_cpp<T>(eta_ij);
            break;
        default:
            Rcpp::stop("le_int must be either 0 or 1");
            return T(0.0);
    }
}

template<typename T>
T calc_log_p_ij(
    const int y_ij,
    const T &aa_ij,
    const T &b_ij,
    const Eigen::Vector<T, Eigen::Dynamic> &alpha,
    const int n_alpha,
    const int le_int
)
{
    T p_ij;
    T eta_ij;
    T F_ij;

    auto calc_fy = [&](const int k_ij) -> void
    {
        T a_ij = alpha(k_ij) - aa_ij;
        eta_ij = a_ij * b_ij;
        //F_ij = response_fun<T>(le_int, eta_ij);
    };

    if (y_ij == 0)
    {
        calc_fy(y_ij);
        p_ij = response_fun<T>(le_int, eta_ij);
    }
    else
    {
        calc_fy(y_ij - 1);

        if (y_ij == n_alpha)
        {
            p_ij = response_fun<T>(le_int, -eta_ij);
        }
        else
        {
            // T F_ij_m1 = response_fun<T>(le_int, eta_ij);
            T eta_ij_lo = eta_ij;
            calc_fy(y_ij);
            T eta_ij_hi = eta_ij;
            //F_ij = response_fun<T>(le_int, eta_ij);
            //p_ij = F_ij - F_ij_m1;
            p_ij = CppAD::CondExpGt(
                eta_ij_lo, T(0.0),
                response_fun<T>(le_int, -eta_ij_lo) - response_fun<T>(le_int, -eta_ij_hi),
                response_fun<T>(le_int,  eta_ij_hi) - response_fun<T>(le_int,  eta_ij_lo)
            );
        }
    }

    p_ij = CppAD::CondExpGt(p_ij, T(PMIN), p_ij, T(PMIN));

    return CppAD::log(p_ij);
}

void update_Jacobian_pts_Sigma(
    Eigen::MatrixXd &J,
    const size_t &p,
    const Eigen::MatrixXd &L,
    const Eigen::VectorXd &dd
)
{
    size_t col_ind = 0;
    for (size_t row = 0; row < p; ++row)
    {
        for (size_t col = 0; col <= row; ++col)
        {
            J(row , col_ind++) = (row == col) ? L(row, col) * dd(col) : dd(col);
        }
    }    
}

template<typename T>
T logchol_to_logdet(
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &l
)
{
    return T(2.0) * l.diagonal().sum();
}


double log_mvdnorm(
    const double p,
    const double Sigma_logdet,
    const Eigen::VectorXd &y,
    const Eigen::LDLT<Eigen::MatrixXd> &Sigma_ldlt
)
{
    double ll = (p * std::log(2.0 * std::numbers::pi)) + Sigma_logdet;
    //ll += (y.transpose() * Sigma_inv * y)(0);
    ll += y.dot(Sigma_ldlt.solve(y));
    ll *= -0.5;
    return ll;
}

Eigen::VectorXd dlmvdnorm_dSigma(
    const size_t n_Sigma,
    const size_t p,
    const Eigen::VectorXd &y,
    const std::vector<Eigen::MatrixXd> &dSigma_inv_dx,
    const Eigen::MatrixXd &l
)
{
    Eigen::VectorXd grad = Eigen::VectorXd::Zero(n_Sigma);

    for (size_t i = 0; i < n_Sigma; ++i)
        grad(i) = -0.5 * y.dot(dSigma_inv_dx[i] * y);

    // logdet-Term
    for (size_t i = 0; i < p; ++i)
        grad((i * (i + 3)) / 2) -= 1.0;

    return grad;
}

std::vector<Eigen::MatrixXd> L_to_dSigma_dx(
    const Eigen::MatrixXd &L,
    const size_t n_Sigma
)
{
    size_t p = L.cols();    
    
    std::vector<Eigen::MatrixXd> dSigma_dx(
        n_Sigma, Eigen::MatrixXd::Zero(p, p)
    );

    size_t i = 0;

    for (size_t row = 0; row < p; ++row)
    {
        for (size_t col = 0; col <= row; ++col)
        {
            if (row == col)
                dSigma_dx[i].col(row) = L(row, col) * L.col(col);
            else
                dSigma_dx[i].col(row) = L.col(col);

            dSigma_dx[i].row(row) += dSigma_dx[i].col(row).transpose();

            ++i;
        }
    }

    return dSigma_dx;
}

std::vector<Eigen::MatrixXd> L_to_dSigma_inv_dx(
    const Eigen::MatrixXd &L,
    const Eigen::LDLT<Eigen::MatrixXd> &Sigma_ldlt,
    const size_t n_Sigma
)
{
    std::vector<Eigen::MatrixXd> dSigma_inv_dx(n_Sigma);

    std::vector<Eigen::MatrixXd> dSigma_dx_ = L_to_dSigma_dx(
        L, n_Sigma
    );

    for (size_t i = 0; i < n_Sigma; ++i)
    {
            Eigen::MatrixXd Z = Sigma_ldlt.solve(dSigma_dx_[i]);
            dSigma_inv_dx[i] = -Sigma_ldlt.solve(Z.transpose()).transpose();
    }

    return dSigma_inv_dx;
}

double log_sum_exp(
    const Eigen::RowVectorXd &lls
)
{
    const double max_ = lls.maxCoeff();
    const Eigen::VectorXd exp_ = (lls.array() - max_).exp();
    const double sum_exp_ = exp_.sum();

    return max_ + std::log(sum_exp_);
}

void log_sum_exp(
    const Eigen::VectorXd &lls,
    const Eigen::MatrixXd &grads,
    double &ll,
    Eigen::VectorXd &grad
)
{
    const double max_ = lls.maxCoeff();
    const Eigen::VectorXd exp_ = (lls.array() - max_).exp();
    const double sum_exp_ = exp_.sum();

    ll = max_ + std::log(sum_exp_);

    grad = (exp_.transpose() * grads) / sum_exp_;
}

void LogSumExp::operator()()
{
    ll = 0.0;
    for (size_t j = 0; j < N; ++j)
    {
        double max_j = ll_.row(j).maxCoeff();
        exp_.row(j) = (ll_.row(j).array() - max_j).exp();
        sum_exp_(j) = exp_.row(j).sum();

        ll += max_j + std::log(sum_exp_(j));
    }
}

template<typename T>
Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> ninv_llt(
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &A
)
{
    const size_t n = A.cols();

    Eigen::LDLT<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> ldlt(-A);
    if (ldlt.info() != Eigen::Success)
        throw std::runtime_error("Cluster-Hessian is not negative definite");

    Eigen::LLT<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>> llt(ldlt.solve(Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>::Identity(n, n)));
    if (llt.info() != Eigen::Success)
        throw std::runtime_error("Cluster-Hessian is not negative definite");

    return llt.matrixL();
}

Eigen::MatrixXd dtransfpts_dpar_adapt(
    const size_t p,
    const size_t n_par,
    const auto pts_m,
    const Eigen::MatrixXd &dmodes_dthetasigma,
    const std::vector<Eigen::MatrixXd> &dchol_hess_ninv_dparm,
    const std::vector<Eigen::MatrixXd> &dchol_hess_ninv_du
)
{
    Eigen::MatrixXd J(p, n_par);

    for (size_t i = 0; i < n_par; ++i)
        J.col(i) = dchol_hess_ninv_dparm[i] * pts_m;

    Eigen::MatrixXd J_du = Eigen::MatrixXd::Identity(p, p);
    for (size_t i = 0; i < p; ++i)
        J_du.col(i) += dchol_hess_ninv_du[i] * pts_m;
    J += J_du * dmodes_dthetasigma;

    return J;
}

Eigen::VectorXd dlogdet_hess_u_chninv_dpar(
    const size_t n_par,
    const size_t p,
    const Eigen::MatrixXd &hess_u_chol_ninv,
    const Eigen::MatrixXd &dmodes_dthetasigma,
    const std::vector<Eigen::MatrixXd> &dchol_hess_ninv_dparm,
    const std::vector<Eigen::MatrixXd> &dchol_hess_ninv_du
)
{
    Eigen::VectorXd dlogdet_hess_u_chninv = Eigen::VectorXd::Zero(n_par);
    Eigen::RowVectorXd diag_du(p);

    for (size_t diag_el = 0; diag_el < p; ++diag_el)
    {
        for (size_t u_el = 0; u_el < p; ++u_el)
            diag_du(u_el) = dchol_hess_ninv_du[u_el](diag_el, diag_el);

        Eigen::RowVectorXd grad_diag_el = (diag_du * dmodes_dthetasigma);

        for (size_t par_el = 0; par_el < n_par; ++par_el)
            grad_diag_el(par_el) += dchol_hess_ninv_dparm[par_el](diag_el, diag_el);

        dlogdet_hess_u_chninv += grad_diag_el.transpose() / hess_u_chol_ninv(diag_el, diag_el);
    }

    return dlogdet_hess_u_chninv;
}

/*
MatrixXADd1 choleskyLower(const MatrixXADd1 &A)
{
    const size_t n = A.rows();

    MatrixXADd1 L = MatrixXADd1::Zero(n, n);

    for (size_t i = 0; i < n; ++i)
    {
        for (size_t j = 0; j <= i; ++j)
        {
            ADd1 sum = 0.0;

            for (int k = 0; k < j; ++k)
            {
                sum += L(i, k) * L(j, k);
            }

            if (i == j)
            {
                ADd1 val = A(i, i) - sum;

                if (CppAD::Value(val) <= 0.0) 
                    throw std::runtime_error("Hessian-Matrix is not positive definite");

                L(i, j) = CppAD::sqrt(val);
            }
            else
            {
                L(i, j) = (A(i, j) - sum) / L(j, j);
            }
        }
    }

    return L;
}
*/
MatrixXADd1 make_pd_chol(const MatrixXADd1 &A)
{
    const size_t n = A.rows();

    //ADd1 eps = 1e-12;

    ADd1 alpha = 1e6;
    ADd1 lo = 1e-6; // for Boltzmann
    //ADd1 lo = 1e-12; // for logsumexp

    MatrixXADd1 L = MatrixXADd1::Zero(n, n);

    for (size_t i = 0; i < n; ++i)
    {
        for (size_t j = 0; j <= i; ++j)
        {
            ADd1 sum = 0.0;

            for (size_t k = 0; k < j; ++k)
            {
                sum += L(i, k) * L(j, k);
            }

            if (i == j)
            {
                ADd1 val = A(i, i) - sum;

                // first, naive approach
                /*
                ADd1 pos_val = 
                    CppAD::CondExpGt(val, eps, val, CppAD::exp(val));                
                */

                // "Boltzmann" softmax
                
                ADd1 pos_val =
                    CppAD::CondExpGt(
                        val, ADd1(1e-4), val,
                        (val * CppAD::exp(val * alpha) + lo * CppAD::exp(lo * alpha)) /
                        (CppAD::exp(val * alpha) + CppAD::exp(lo * alpha))
                    );                
                

                // logsumexp softmax
                /*
                ADd1 pos_val =
                    CppAD::CondExpGt(
                        val, ADd1(1e-4), val,
                        CppAD::log(CppAD::exp(val * alpha) + CppAD::exp(lo * alpha)) /
                        alpha
                    );                
                */


                // to put Information about positive-definiteness in gradient, do:
                // L(i, j) = CppAD::CondExpGt(val, CppAD::AD<double>(0.0), CppAD::sqrt(val), CppAD::exp(val));
                L(i, j) = CppAD::sqrt(pos_val);

            }
            else
            {
                L(i, j) = (A(i, j) - sum) / L(j, j);
            }
        }
    }

    return L * L.transpose();
}


// try -1.0, -5, -10
template<typename T>
T softminZero(const T &x)
{

    T alpha = -3.0;
    return CppAD::CondExpLt(
        x, T(-100),
        x,
        CppAD::log1p(CppAD::exp(x * alpha)) / alpha
    );
}