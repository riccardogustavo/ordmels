#pragma once

#include <cmath>
#include <numbers>
#include <cppad/cppad.hpp>
#include <cppad/example/cppad_eigen.hpp>
#include <cppad/utility/sparse2eigen.hpp>
#include <Eigen/Dense>
#include <Rcpp.h>
#include <RcppEigen.h>

#include <stdexcept>

// [[Rcpp::depends(RcppEigen)]]

#define PMIN 1e-300
#define NPTSVA 2

class ADTapeSet;

typedef CppAD::AD<double> ADd1;
typedef CppAD::AD<ADd1> ADd2;
typedef CppAD::vector<double> d_vector;
typedef CppAD::vector<size_t> s_vector;
typedef CppAD::vector<bool> b_vector;
typedef CppAD::vector<ADd1> ADd1_vector;
typedef CppAD::vector<ADd2> ADd2_vector;

typedef Eigen::Map<Eigen::MatrixXd> MapMXd;
typedef Eigen::Map<Eigen::VectorXd> MapVXd;
typedef Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> RowMajorMapMXd;
// typedef Eigen::Map<Eigen::VectorXi> MapVXi;
typedef Eigen::Matrix<ADd1, Eigen::Dynamic, 1> VectorXADd1;
typedef Eigen::Matrix<ADd2, Eigen::Dynamic, 1> VectorXADd2;
//typedef Eigen::Matrix<ADd1, 1, Eigen::Dynamic> ADRowVectorXd;
typedef Eigen::Matrix<ADd1, Eigen::Dynamic, Eigen::Dynamic> MatrixXADd1;
typedef Eigen::Matrix<ADd2, Eigen::Dynamic, Eigen::Dynamic> MatrixXADd2;

typedef Eigen::Map<MatrixXADd1> MapMXADd1;
typedef Eigen::Map<VectorXADd1> MapVXADd1;
typedef Eigen::Map<VectorXADd2> MapVXADd2;

typedef Eigen::Triplet<double> Trip_d;

template<typename T>
struct AbortRecordingOnExit
{
    ~AbortRecordingOnExit() { CppAD::AD<T>::abort_recording(); }
};

struct LogSumExp
{
    const size_t N;
    const Eigen::MatrixXd pts;
    const size_t M;
    double ll;
    Eigen::MatrixXd ll_;
    Eigen::MatrixXd exp_;
    Eigen::VectorXd sum_exp_;

    LogSumExp(const size_t N_, const Eigen::MatrixXd &pts_, const size_t n_par, const size_t p)
        : N(N_), pts(pts_), M(pts_.rows())
    {
        ll = 0.0;
        ll_ = Eigen::MatrixXd::Zero(N, M);
        exp_ = Eigen::MatrixXd::Zero(N, M);
        sum_exp_ = Eigen::VectorXd::Zero(N);
    }
    // defined in math_helpers.hpp
    void operator()();
};

// Function pointers
typedef ADd1_vector (*eval_grad_ll_f_u_Fun) (
    const size_t j,
    const ADd1_vector &u_AD1,
    const ADd1_vector &theta_AD1,
    ADTapeSet *ADTS_ptr
);

#include "parametrization_helpers.hpp"
#include "math_helpers.hpp"
#include "ll_f.hpp"
#include "ADTapeSet_class.hpp"
#include "evaluators.hpp"
#include "ADTapeSet_record.hpp"
#include "eval_nonadapt.hpp"
#include "eval_gh_qmc_adapt.hpp"
#include "eval_gh_qmc_va.hpp"
#include "adam.hpp"

