import numpy as np


def roi_to_network(
        Y,
        window_width
):
    """
    Estimate dynamic networks from ROI time series.

    Output format is identical to
    simulate_global_change():

    list of (N,N) adjacency matrices

    Parameters
    ----------
    Y : ndarray
        shape (T,N)

    window_width : int
        sliding window length


    Returns
    -------
    networks : list
        length T-window+1
        each element: (N,N) matrix
    """


    Y=np.asarray(Y)

    T,N=Y.shape


    networks=[]


    half=window_width//2


    for t in range(half,T-half):


        Y_window=Y[
            t-half:t+half+1,
            :
        ]


        # correlation estimation
        A=np.corrcoef(
            Y_window,
            rowvar=False
        )


        # ---- match your A format ----

        # remove self connection
        np.fill_diagonal(
            A,
            0
        )


        # remove negative edges
        A[A<0]=0


        networks.append(A)


    return networks