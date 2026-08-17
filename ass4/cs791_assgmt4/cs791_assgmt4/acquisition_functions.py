### Add necessary imports ###
import numpy as np
import math
from scipy.special import erf

def norm_pdf(x, mu=0, sigma=1):
    x = np.asarray(x)
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def norm_cdf(x, mu=0, sigma=1):
    x = np.asarray(x)
    return 0.5 * (1 + erf((x - mu) / (sigma * np.sqrt(2))))

def expected_improvement(mu, sigma, f_best, xi=0.01):
    """
    Compute the Expected Improvement acquisition function.
    mu: Predicted means (num_test_samples, 1)
    sigma: Predicted standard deviations (num_test_samples, 1)
    f_best: Best observed function value
    
    Returns:
    ei: Expected Improvement values (num_test_samples, 1)
    """
    sigma = np.maximum(sigma, 1e-9)
    Z = (mu - f_best - xi) / sigma
    PI = probability_of_improvement(mu, sigma, f_best, xi)
    EI = (mu - f_best - xi) * PI + sigma * norm_pdf(Z)
    EI[sigma == 0.0] = 0.0
    return EI
    pass

def probability_of_improvement(mu, sigma, f_best, xi=0.01):
    """
    Compute the Probability of Improvement acquisition function.
    mu: Predicted means (num_test_samples, 1)
    sigma: Predicted standard deviations (num_test_samples, 1)
    f_best: Best observed function value
    xi: Exploration-exploitation trade-off parameter

    Returns:
    pi: Probability of Improvement values (num_test_samples, 1)
    """
    sigma = np.maximum(sigma, 1e-9)
    Z = (mu - f_best - xi) / sigma
    PI = norm_cdf(Z)
    PI[sigma == 0.0] = 0.0
    return PI
    pass