### Add necessary imports ###
import random
import numpy as np
import torch

def seed_everything(seed):
    """Set random seed for all libraries to ensure reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available(): # GPU operation have separate seed
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    random.seed(seed)

def log_marginal_likelihood(x_train, y_train, kernel_func, length_scale, sigma_f, noise=1e-4):
    """
    Compute the log-marginal likelihood.
    x_train: Training inputs (num_train_samples, num_hyperparameters)
    y_train: Training targets (num_train_samples, 1)

    Returns:
    log_likelihood: Scalar log-marginal likelihood value
    """
    
    K = kernel_func(x_train, x_train, length_scale=length_scale, sigma_f=sigma_f)
    Ky = K + noise * np.eye(len(x_train))
    
    # 1 using cholesky fro stable inversion for positive semi def matrices
    # 2 and easy determinant calc 
    # 1
    L = np.linalg.cholesky(Ky)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_train))
    
    # 2
    log_det_Ky = 2 * np.sum(np.log(np.diag(L)))

    log_likelihood = -0.5 * y_train.T @ alpha \
                     - 0.5 * log_det_Ky \
                     - 0.5 * len(x_train) * np.log(2 * np.pi)
    return log_likelihood.squeeze()
    pass


from typing import Tuple
def optimize_hyperparameters(x_train, y_train, kernel_func, noise=1e-4) -> Tuple[float,float]:
    """
    Optimize hyperparameters using grid search.
    x_train: Training inputs (num_train_samples, num_hyperparameters)
    y_train: Training targets (num_train_samples, 1)

    Returns:
    best_length_scale: Optimized length scale
    best_sigma_f: Optimized signal variance
    """
    
    # keeping scales as powers of 10 frmo -2 rto 2 
    length_scales = np.logspace(-2, 2, 10)
    sigma_fs = np.logspace(-2, 2, 10)
    
    
    #stroe best
    best_log_likelihood = -np.inf
    best_length_scale = None
    best_sigma_f = None

    for l in length_scales:
        for s in sigma_fs:
            ll = log_marginal_likelihood(x_train, y_train, kernel_func, l, s, noise)
            if ll > best_log_likelihood:
                best_log_likelihood = ll
                best_length_scale = l
                best_sigma_f = s

    return best_length_scale, best_sigma_f
    pass

def gaussian_process_predict(x_train, y_train, x_test, kernel_func, length_scale=1.0, sigma_f=1.0, noise=1e-4):
    """
    Perform GP prediction. Return mean and standard deviation of predictions.
    x_train: Training inputs (num_train_samples, num_hyperparameters)
    y_train: Training targets (num_train_samples, 1)
    x_test: Test inputs (num_test_samples, num_hyperparameters)
    kernel_func: Kernel function to use

    Returns:
    mu_s: Predicted means (num_test_samples, 1)
    sigma_s: Predicted standard deviations (num_test_samples, 1)
    """
    K = kernel_func(x_train, x_train, length_scale=length_scale, sigma_f=sigma_f)
    Ks = kernel_func(x_train, x_test, length_scale=length_scale, sigma_f=sigma_f)
    Kss = kernel_func(x_test, x_test, length_scale=length_scale, sigma_f=sigma_f)
    Ky = K + noise * np.eye(len(x_train))
    L = np.linalg.cholesky(Ky + 1e-10 * np.eye(len(Ky)))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_train))
    mu_s = Ks.T @ alpha
    v = np.linalg.solve(L, Ks)
    cov_s = Kss - v.T @ v
    sigma_s = np.sqrt(np.maximum(np.diag(cov_s), 1e-10)).reshape(-1, 1)
    return mu_s, sigma_s
    pass