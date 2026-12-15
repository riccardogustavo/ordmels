class ADTapeSet
{
    private:

        const bool adaptive;

        std::vector<CppAD::ADFun<double>> ADFuns_ll_f;
        std::vector<CppAD::ADFun<ADd1>> ADFuns_ll_f_u;
        std::vector<CppAD::ADFun<double>> ADFuns_df2_dudtheta;
        std::vector<CppAD::ADFun<double>> ADFuns_dchol_hess_ninv_dparm;
        CppAD::ADFun<double> ADFun_eva;
        std::vector<CppAD::ADFun<double>> ADFuns_ll_f_expanded;
        CppAD::ADFun<double> ADFun_va;

        CppAD::sparse_rc<s_vector> hes_pattern;
        CppAD::sparse_rcv<s_vector, d_vector> subset;
        CppAD::sparse_hes_work work;
        std::string coloring;

        Eigen::VectorXd cached_parm;
        Rcpp::List cached_list;

        d_vector w_d = d_vector(1);
        ADd1_vector w_ADd1 = ADd1_vector(1);

        size_t N;
        size_t n_par;
        size_t p;
        size_t n_gamma;
        size_t n_beta;
        size_t n_tau;
        size_t n_Sigma;
        size_t n_par_p_theta;
        size_t n_par_woSigma;
        size_t n_Xi;
        bool is_first_eval = true;

        std::unique_ptr<LogSumExp> LSE;

    public:

        ADTapeSet(
            const Eigen::VectorXd &parm,
            const size_t n_gamma_,
            const Rcpp::List &X_js,
            const Rcpp::List &Z_js,
            const Rcpp::List &W_js,
            const Rcpp::List &O_js,
            const Rcpp::List &y_js,
            const int le_int,
            const bool adaptive_
        )
            : adaptive(adaptive_), n_gamma(n_gamma_)
        {
            this->w_d[0] = 1.0;
            this->w_ADd1[0] = ADd1(1.0);

            this->N = y_js.size();
            this->n_par = parm.size();

            const size_t n_r = Rcpp::as<MapMXd>(Z_js[0]).cols();
            const size_t n_v = Rcpp::as<MapMXd>(O_js[0]).cols();
            this->p = n_r + n_v;

            this->n_beta = Rcpp::as<MapMXd>(X_js[0]).cols();
            this->n_tau = Rcpp::as<MapMXd>(W_js[0]).cols();
            this->n_Sigma = n_pairs(this->p);
            this->n_par_woSigma = this->n_par - this->n_Sigma;
            this->n_par_p_theta = this->p + size_t(n_gamma) + n_beta + n_tau;
            this->n_Xi = this->N * (this->p + this->n_Sigma);

            this->cached_parm = Eigen::VectorXd::Zero(n_par);

        }

        void record_ll_f(
            const Eigen::VectorXd &parm,
            const int n_gamma,
            const Rcpp::List &X_js,
            const Rcpp::List &Z_js,
            const Rcpp::List &W_js,
            const Rcpp::List &O_js,
            const Rcpp::List &y_js,
            const int le_int
        );

        void record_ll_f_expanded(
        const Eigen::VectorXd &parm,
        const int n_gamma,
        const Rcpp::List &X_js,
        const Rcpp::List &Z_js,
        const Rcpp::List &W_js,
        const Rcpp::List &O_js,
        const Rcpp::List &y_js,
        const int le_int
        );
        
        void record_ll_f_u(
            const Eigen::VectorXd &parm,
            const int n_gamma,
            const Rcpp::List &X_js,
            const Rcpp::List &Z_js,
            const Rcpp::List &W_js,
            const Rcpp::List &O_js,
            const Rcpp::List &y_js,
            const int le_int
        );

        void ll_f_u_new_dynamic(
            const size_t j,
            const ADd1_vector &theta
        )
        {
            this->ADFuns_ll_f_u[j].new_dynamic(theta);
        }

        ADd1_vector ll_f_u_Forward(
            const size_t j,
            const ADd1_vector &u
        )
        {
            return this->ADFuns_ll_f_u[j].Forward(0, u);
        }

        ADd1_vector ll_f_u_Reverse(
            const size_t j
        )
        {
            return this->ADFuns_ll_f_u[j].Reverse(1, this->w_ADd1);
        }

        ADd1_vector ll_f_u_Hessian(
            const size_t j,
            const ADd1_vector &u
        )
        {
            return this->ADFuns_ll_f_u[j].Hessian(u, 0);
        }        

        Eigen::MatrixXd ll_f_u_Hessian_MXD(
            const size_t j,
            const ADd1_vector &u
        )
        {
            ADd1_vector hess_u_j_ADd1 = this->ADFuns_ll_f_u[j].Hessian(u, 0);
            Eigen::MatrixXd hess_u_j(this->p, this->p);
            for (size_t row = 0; row < this->p; ++row)
                for (size_t col = 0; col <= row; ++col)
                    hess_u_j(row, col) = hess_u_j(col, row) = CppAD::Value(hess_u_j_ADd1.data()[(row * this->p) + col]);
            return hess_u_j;
        } 



        void record_df2_dudtheta(
            eval_grad_ll_f_u_Fun eval_grad_ll_f_u,
            const Eigen::VectorXd &parm
        );

        d_vector df2_dudtheta_Jacobian(
            const size_t j,
            const d_vector &u,
            const d_vector &theta
        )
        {
            this->ADFuns_df2_dudtheta[j].new_dynamic(u);
            return this->ADFuns_df2_dudtheta[j].Jacobian(theta);
        }

        void record_dchol_ninv_hess_duparm(
            const Eigen::MatrixXd &modes,
            const Eigen::VectorXd &parm
        );

        d_vector dchol_hess_ninv_duparm_Jacobian(
            const size_t j,
            const d_vector &u_tehta_Sigma
        )
        {
            return this->ADFuns_dchol_hess_ninv_dparm[j].Jacobian(u_tehta_Sigma);
        }

        d_vector ll_f_Forward_zero(
            const size_t j,
            const d_vector &p_theta
        )
        {
            return this->ADFuns_ll_f[j].Forward(0, p_theta);
        }

        void ll_f_Forward_one(
            const size_t j,
            const d_vector &x1
        )
        {
            this->ADFuns_ll_f[j].Forward(1, x1);
        }

        d_vector ll_f_Reverse_two(
            const size_t j
        )
        {
            return this->ADFuns_ll_f[j].Reverse(2, this->w_d);
        }

        d_vector ll_f_Reverse_one(
            const size_t j
        )
        {
            return this->ADFuns_ll_f[j].Reverse(1, this->w_d);
        }

        d_vector ll_f_Hessian(
            const size_t j,
            const d_vector &p_theta
        )
        {
            return this->ADFuns_ll_f[j].Hessian(p_theta, 0);
        }

        d_vector eva_forward(
            const d_vector &Xi_parm
        )
        {
            return this->ADFun_eva.Forward(0, Xi_parm);
        }

        d_vector eva_reverse()
        {
            return this->ADFun_eva.Reverse(1, this->w_d);
        }

        Eigen::SparseMatrix<double, Eigen::ColMajor> eva_sparsehess(
            d_vector &Xi_parm
        )
        {
            this->ADFun_eva.sparse_hes(
                Xi_parm, this->w_d, this->subset, this->hes_pattern,
                this->coloring, this->work
            );
            Eigen::SparseMatrix<double, Eigen::ColMajor> H;
            CppAD::sparse2eigen(this->subset, H);
            return H;       
        }


        bool init_eval()
        {
            if (this->is_first_eval)
            {
                this->is_first_eval = false;
                return true;
            }
            return false;            
        }

        void record_va();

        void record_eva(
            const Eigen::VectorXd &parm
        );

        d_vector va_Forward_zero(
            const d_vector &a_j_A_j_Sigma
        )
        {
            return this->ADFun_va.Forward(0, a_j_A_j_Sigma);
        }

        d_vector va_reverse_one()
        {
            return this->ADFun_va.Reverse(1, this->w_d);
        }

        void va_Forward_one(
            const d_vector &x1
        )
        {
            this->ADFun_va.Forward(1, x1);
        }

        d_vector va_Reverse_two(
            const d_vector &w_d
        )
        {
            return this->ADFun_va.Reverse(2, w_d);
        }

        void ll_f_expanded_new_dynamic(
            const size_t j,
            const d_vector &pts_m
        )
        {
            this->ADFuns_ll_f_expanded[j].new_dynamic(pts_m);
        }

        d_vector ll_f_expanded_Forward_zero(
            const size_t j,
            const d_vector &a_j_A_j_theta
        )
        {
            return this->ADFuns_ll_f_expanded[j].Forward(0, a_j_A_j_theta);
        }

        d_vector ll_f_expanded_Reverse_one(
            const size_t j,
            const d_vector &w
        )
        {
            return this->ADFuns_ll_f_expanded[j].Reverse(1, w);
        }

        void ll_f_expanded_Forward_one(
            const size_t j,
            const d_vector &x1
        )
        {
            this->ADFuns_ll_f_expanded[j].Forward(1, x1);
        }

        d_vector ll_f_expanded_Reverse_two(
            const size_t j,
            const d_vector &w
        )
        {
            return this->ADFuns_ll_f_expanded[j].Reverse(2, w);
        }

        // setters & getters
        size_t get_p() {return this->p;}

        size_t get_N() {return this->N;}

        size_t get_n_par() {return this->n_par;}
            
        size_t get_n_Sigma() {return this->n_Sigma;}
            
        size_t get_n_par_woSigma() {return this->n_par_woSigma;}

        size_t get_n_par_p_theta() {return this->n_par_p_theta;}

        size_t get_n_Xi() {return this->n_Xi;}

        LogSumExp& get_LSE(const Eigen::MatrixXd &pts) {
            if ( !this->LSE )
                this->LSE = std::make_unique<LogSumExp>(
                    this->N, pts, this->n_par, this->p
                );
            return *(this->LSE);
        }

        LogSumExp& get_LSE() {
            if ( !this->LSE )
                Rcpp::stop("LogSumExp-struct has not been initialized yet!");
            return *(this->LSE);
        }

        void cache_parm(Eigen::VectorXd parm) {this->cached_parm = parm;}

        Eigen::MatrixXd get_cached_parm() {return this->cached_parm;}

        void cache_list(Rcpp::List list) {this->cached_list = list;}

        Rcpp::List get_cached_list() {return this->cached_list;}
            
};