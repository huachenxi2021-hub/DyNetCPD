import numpy as np
import ruptures as rpt


def choose_pen(signal_1d):
    """
    Automatically choose penalty parameter.
    
    Parameters
    ----------
    signal_1d : ndarray, shape (T,)
        1D signal
        
    Returns
    -------
    pen : float
        Penalty value for ruptures
    """
    signal_1d = np.asarray(signal_1d).ravel()
    return 2 * np.var(signal_1d) * np.log(len(signal_1d))


def detect_change_points_from_metricbar(metricbar_series):
    """
    Detect change points from sbar time series using ruptures PELT.

    Parameters
    ----------
    sbar_series : array-like, shape (T,)
        Input sbar time series

    Returns
    -------
    breakpoints : list
        Detected change points.
        Note: the last point is always len(sbar_series), 
        which is the end of the sequence, not a real change point.
    """
    sbar_series = np.asarray(metricbar_series).ravel()
    signal = sbar_series.reshape(-1, 1)

    algo = rpt.Pelt(model="l2").fit(signal)
    breakpoints = algo.predict(pen=choose_pen(sbar_series))

    return breakpoints[:-1]