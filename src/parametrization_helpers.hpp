template<typename inVType, typename outVType>
outVType get_parms(
    const inVType &parm,
    const size_t n,
    size_t &parm_ind
)
{
    outVType result(n);
    for (size_t i = 0; i < n; i++)
        result[i] = parm[parm_ind++];

    return result;
}

template<typename inVType, typename outVType>
outVType get_parms(
    const inVType &parm,
    const size_t n
)
{
    outVType result(n);
    for (size_t i = 0; i < n; i++)
        result[i] = parm[i];

    return result;
}

template<typename outVType>
void gamma_to_alpha(
    const size_t &n_gamma,
    outVType &alpha,
    const outVType &gamma
)
{
    alpha(0) = 0.0;
    for (size_t i = 1; i <= n_gamma; ++i)
        alpha(i) = alpha(i - 1) + CppAD::exp(gamma(i - 1));     
}

template<typename inVType, typename outVType>
void unpack_parms(
    const inVType &parm,
    outVType &alpha,
    outVType &beta,
    outVType &tau,
    size_t &parm_ind
    )
{
    size_t n_gamma = alpha.size() - 1;
    
    //VectorXADd1 modes = get_parms(modparm, n_re, modparm_ind);
    outVType gamma = get_parms<inVType, outVType>(parm, n_gamma, parm_ind);
    gamma_to_alpha<outVType>(n_gamma, alpha, gamma); 

    beta = get_parms<inVType, outVType>(parm, beta.size(), parm_ind);
    tau = get_parms<inVType, outVType>(parm, tau.size(), parm_ind);   
}

template<typename inVType, typename outVType>
void unpack_parms(
    const inVType &parm,
    outVType &d,
    outVType &alpha,
    outVType &beta,
    outVType &tau,
    size_t &parm_ind
    )
{
    d = get_parms<inVType, outVType>(parm, d.size(), parm_ind);

    unpack_parms<inVType, outVType>(
        parm, alpha, beta, tau, parm_ind
    );
}

template<typename inVType, typename outVType, typename outMType>
void unpack_Sigma(
    const inVType &parm,
    size_t p,
    size_t n_Sigma,
    outMType &l,
    outMType &L,
    size_t &parm_ind
)
{
    outVType VSigma = get_parms<inVType, outVType>(parm, n_Sigma, parm_ind);
    L.setZero();
    l.setZero();
    int index = 0;
    for (size_t row = 0; row < p; row++)
    {
        for (int col = 0; col <= row; col++)
        {
            l(row, col) = VSigma(index);
            L(row, col) = (row == col ? CppAD::exp(VSigma(index++)) : VSigma(index++));
        }
    }    
}

template<typename inVType, typename outVType, typename outMType>
void unpack_parms(
    const inVType &parm,
    outVType &alpha,
    outVType &beta,
    outVType &tau,
    size_t p,
    size_t n_Sigma,
    outMType &l,
    outMType &L,
    size_t &parm_ind
    )
{

    unpack_parms<inVType, outVType>(
        parm,
        alpha,
        beta,
        tau,
        parm_ind
    );

    unpack_Sigma<inVType, outVType, outMType>(
        parm,
        p,
        n_Sigma,
        l,
        L,
        parm_ind
    );
}