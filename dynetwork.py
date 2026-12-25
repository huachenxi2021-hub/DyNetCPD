import numpy as np
from nilearn.maskers import NiftiLabelsMasker
from nilearn import connectome


def sliding_window_connectivity(
    img,
    labels_img,
    window_size=30,
    step_size=1,
    t_r=1.0,
    standardize="zscore_sample",
    detrend=True,
    kind="correlation",
    return_list=False
):
    """
    Compute dynamic functional connectivity using sliding windows.

    Parameters
    ----------
    img : nibabel.Nifti1Image
        4D fMRI image.

    labels_img : Niimg-like
        Atlas/parcellation label image.

    window_size : int
        Number of time points in each sliding window.

    step_size : int
        Step size between consecutive windows.

    t_r : float
        Repetition time of fMRI data.

    standardize : str or bool
        Standardization strategy for NiftiLabelsMasker.

    detrend : bool
        Whether to detrend ROI time series.

    kind : str
        Connectivity type, e.g. "correlation", "partial correlation",
        "covariance", "precision".

    return_list : bool
        If True, return list of length T.
        If False, return ndarray of shape (T, N, N).

    Returns
    -------
    A : list of ndarray or ndarray
        Dynamic network sequence.
        If return_list=True:
            list of length T, each element has shape (N, N)
        Else:
            ndarray of shape (T, N, N)
    """

    # 1. Extract ROI time series
    masker = NiftiLabelsMasker(
        labels_img=labels_img,
        standardize=standardize,
        detrend=detrend,
        t_r=t_r
    )

    time_series = masker.fit_transform(img)
    # shape: (n_timepoints, n_regions)

    n_timepoints, n_regions = time_series.shape

    if window_size > n_timepoints:
        raise ValueError(
            f"window_size={window_size} is larger than number of time points "
            f"({n_timepoints})."
        )

    # 2. Sliding window FC
    correlation_measure = connectome.ConnectivityMeasure(kind=kind)

    dynamic_networks = []

    for start in range(0, n_timepoints - window_size + 1, step_size):
        end = start + window_size

        window_ts = time_series[start:end, :]
        # shape: (window_size, n_regions)

        conn_matrix = correlation_measure.fit_transform([window_ts])[0]
        # shape: (n_regions, n_regions)

        dynamic_networks.append(conn_matrix)

    if return_list:
        return dynamic_networks
    else:
        return np.stack(dynamic_networks, axis=0)