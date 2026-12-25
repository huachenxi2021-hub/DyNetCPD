import numpy as np

def choose_pen(signal): 
    return 2 * np.var(signal) * np.log(len(signal))


