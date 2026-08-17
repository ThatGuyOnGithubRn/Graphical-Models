### Add necessary imports ###
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import kv, gamma

### Implement various kernel functions here ###


# from utils.py import optimize_hyperparameters



def rbf_kernel(x1, x2, length_scale=1.0, sigma_f=1.0):
    """Compute the RBF (Gaussian) kernel."""
    # ||x - x'||^2
    sqdist = cdist(x1 / length_scale, x2 / length_scale, metric='sqeuclidean')
    return sigma_f**2 * np.exp(-0.5 * sqdist)
    pass


def matern_kernel(x1, x2, length_scale=1.0, sigma_f=1.0, nu=1.5):
    """Compute the Matern kernel."""
    d = cdist(x1 / length_scale, x2 / length_scale)
    
    if nu == 0.5:
        k = np.exp(-d)
    elif nu == 1.5:
        sqrt3 = np.sqrt(3)
        k = (1.0 + sqrt3 * d) * np.exp(-sqrt3 * d)
    elif nu == 2.5:
        sqrt5 = np.sqrt(5)
        k = (1.0 + sqrt5 * d + (5.0/3.0) * d**2) * np.exp(-sqrt5 * d)
    else:
        factor = (2 ** (1.0 - nu)) / gamma(nu)
        k = factor * (np.sqrt(2 * nu) * d) ** nu * kv(nu, np.sqrt(2 * nu) * d)
        k[np.isnan(k)] = 1.0     
    return sigma_f**2 * k
    pass


def rational_quadratic_kernel(x1, x2, length_scale=1.0, sigma_f=1.0, alpha=1.0):
    """Compute the Rational Quadratic kernel."""
    sqdist = cdist(x1, x2, metric='sqeuclidean')
    return sigma_f**2 * (1 + sqdist / (2 * alpha * length_scale**2)) ** (-alpha)
    pass