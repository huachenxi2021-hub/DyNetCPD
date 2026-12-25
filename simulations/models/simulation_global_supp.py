import numpy as np


def network_to_roi(
        networks,
        noise_std=0.2,
        seed=1
):
    """
    Convert dynamic networks A_t into ROI time series.

    Parameters
    ----------
    networks:
        list of adjacency matrices
        length T

    noise_std:
        measurement noise level

    Returns
    -------
    Y:
        shape (T,N)
        ROI time series
    """

    rng=np.random.default_rng(seed)


    Y=[]


    for A in networks:

        Sigma=A.copy()


        N=Sigma.shape[0]


        # ---- diagonal as variance ----
        np.fill_diagonal(
            Sigma,
            1.0
        )


        # ---- symmetrize ----
        Sigma=(Sigma+Sigma.T)/2


        # ---- make positive definite ----
        eigvals=np.linalg.eigvalsh(Sigma)

        if eigvals.min() <= 0:

            Sigma += (
                abs(eigvals.min())
                +0.01
            )*np.eye(N)



        # ---- latent ROI signal ----

        Z=rng.multivariate_normal(
            mean=np.zeros(N),
            cov=Sigma
        )


        # ---- measurement noise ----

        eps=rng.normal(
            0,
            noise_std,
            N
        )


        y=Z+eps


        Y.append(y)


    return np.asarray(Y)