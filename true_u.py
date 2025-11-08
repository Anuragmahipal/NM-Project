import numpy as np

def u_true_of_t(t):
    """Return the ground-truth measurement values as sin(t).

    Accepts a scalar or numpy array t and returns sin(t) with the same shape.
    """
    return np.sin(t)


