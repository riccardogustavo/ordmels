template<typename F>
Eigen::VectorXd adam_va(
    Eigen::VectorXd parm,
    F &&f,
    const size_t t_max,
    double alpha,
    const double beta_1,
    const double beta_2,
    const double epsilon,
    const bool trace
)
{
    // default values:
    // alpha = 0.001
    // beta_1 = 0.9
    // beta_2 = 0.999
    // epsilon = 1e-8
    // maybe change the arguments to being functors or function pointers,
    // to make it more flexible!!

    const size_t n = parm.size();

    Eigen::VectorXd parm_new = parm;
    Eigen::VectorXd parm_best = parm;

    Eigen::VectorXd g(n);

    Eigen::VectorXd m = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd v = Eigen::VectorXd::Zero(n);

    double beta_1_powt = 1.0;
    double beta_2_powt = 1.0;

    double x_old = std::numeric_limits<double>::infinity();
    double x_best = std::numeric_limits<double>::infinity();

    for (size_t t = 1; t <= t_max; ++t)
    {

        // get function value and gradient
        const double x = f(parm_new, g);
        
        if (!std::isfinite(x) || !g.allFinite())
            break;                                   // -> return parm_best

        if (x < x_best) {
            x_best    = x;
            parm_best = parm_new;
        }

        if ((g.norm() < 1e-3) || (std::abs(x - x_old) < 1e-6))
            break;

        x_old = x;
        parm = parm_new;

        // memory or velocity, beta_1 is the "memory factor"
        m = (beta_1 * m) + ((1.0 - beta_1) * g);
        // adapt the learning rate in dependence of squared gradient
        v = (beta_2 * v) + ((1.0 - beta_2) * g.cwiseAbs2());

        // bias correction
        beta_1_powt *= beta_1;
        beta_2_powt *= beta_2;
        Eigen::VectorXd m_hat = m / (1.0 - beta_1_powt);
        Eigen::VectorXd v_hat = v / (1.0 - beta_2_powt);

        parm_new = parm.array() - (alpha * (m_hat.array() / (v_hat.array().sqrt() + epsilon)));

        if (trace && (t % 10 == 0))
            Rcpp::Rcout << "after " << t << " adam-steps (pre-optimization); objective = " << x << "\n";
    }

    return parm_best;
}