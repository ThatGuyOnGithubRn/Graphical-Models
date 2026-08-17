### Add necessary imports ###
from acquisition_functions import expected_improvement, probability_of_improvement
from kernels import rbf_kernel, matern_kernel, rational_quadratic_kernel
from train_test import train_and_test_NN, train_and_test_CNN
from utils import gaussian_process_predict, optimize_hyperparameters, seed_everything
import argparse
from torchvision import datasets, transforms
import torch
import numpy as np
    
def parse_args():
    parser = argparse.ArgumentParser(description='Train and Test Models with Hyperparameters')
    # Add arguments as per requirements
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--model_type', type=str, choices=['nn', 'cnn'], default='nn', help='Type of model to use')
    parser.add_argument('--acquisition_function', type=str, choices=['ei', 'pi'], default='ei', help='Acquisition function to use')
    parser.add_argument('--kernel', type=str, choices=['rbf', 'matern', 'rational_quadratic'], default='rbf', help='Kernel function to use')
    parser.add_argument('--max_budget', type=int, default=25, help='Maximum budget for hyperparameter optimization')
    parser.add_argument('--init_points', type=int, default=10, help='Number of initial random points for hyperparameter optimization')
    return parser.parse_args()

if __name__ == '__main__':
    print("Hello --> main code started")
    args = parse_args()
    seed_everything(args.seed)

    assert args.max_budget >= args.init_points, "max_budget should be greater than init_points"

    if args.kernel == 'rbf':
        kernel_func = rbf_kernel
    elif args.kernel == 'matern':
        kernel_func = matern_kernel
    elif args.kernel == 'rational_quadratic':
        kernel_func = rational_quadratic_kernel

    if args.acquisition_function == 'ei':
        acquisition_func = expected_improvement
    elif args.acquisition_function == 'pi':
        acquisition_func = probability_of_improvement

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_validation_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_size = int(0.8 * len(train_validation_dataset))
    validation_size = len(train_validation_dataset) - train_size
    train_dataset, validation_dataset = torch.utils.data.random_split(train_validation_dataset, [train_size, validation_size])
    train_val_datasets = (train_dataset, validation_dataset, None) # Give this as input to train_and_test_NN or train_and_test_CNN functions
    train_val_test_datasets = (train_dataset, validation_dataset, test_dataset) # Give this as input to train_and_test_NN or train_and_test_CNN functions

        
    '''
    TASK 0 code i have commented out**************************************************************START
    '''
    # #TASK 0 part--> for simple nn
    # hyperparams = {
    #     'batch_size': 128,
    #     'input_size': 784,
    #     'lr': 1e-3,
    #     'weight_decay': 1e-5,
    #     'hidden_size': 500,
    #     'dropout': 0.5,
    #     'epochs': 10
    # }
    # accuracy, test_acc = train_and_test_NN(train_val_datasets, hyperparams, seed=args.seed)
    
        
    '''
    TASK 0 code i have commented out**************************************************************END
    '''
    
    # Perform 'init_points' initial random hyperparameter sampling from the hyperparameter space
    hp_space = {
        'input_size': [784],
        'hidden_size': [100, 200, 300, 400, 500],
        'epochs': (1, 10),
        'lr': (1e-5, 1e-1),
        'batch_size': [16, 32, 64, 128, 256],
        'dropout': (0.0, 0.5),
        'weight_decay': (1e-6, 1e-2)
    }
    def sample_random_hyperparams():
        return {
            'input_size': hp_space['input_size'][0],
            'hidden_size': int(np.random.choice(hp_space['hidden_size'])),
            'epochs': int(np.random.randint(hp_space['epochs'][0], hp_space['epochs'][1] + 1)),
            'lr': 10 ** np.random.uniform(np.log10(hp_space['lr'][0]), np.log10(hp_space['lr'][1])),
            'batch_size': int(np.random.choice(hp_space['batch_size'])),
            'dropout': np.random.uniform(hp_space['dropout'][0], hp_space['dropout'][1]),
            'weight_decay': 10 ** np.random.uniform(np.log10(hp_space['weight_decay'][0]), np.log10(hp_space['weight_decay'][1]))
        }
    def hyperparams_to_vector(hp):
        return np.array([
            hp['hidden_size'],
            hp['epochs'],
            np.log10(hp['lr']),
            hp['batch_size'],
            hp['dropout'],
            np.log10(hp['weight_decay'])
        ])
     
     
    all_hp_acc = []
        
    Nwarmup = args.init_points
    X_obs = []
    y_obs = []
    for i in range(Nwarmup):
        seed_everything(seed=args.seed + i)
        hp_dict = sample_random_hyperparams()
        hp_vec = hyperparams_to_vector(hp_dict)
        if args.model_type == 'nn':
            acc, _ = train_and_test_NN(train_val_datasets, hp_dict, seed=args.seed+i)
        else:
            acc, _ = train_and_test_CNN(train_val_datasets, hp_dict, seed=args.seed+i)
        X_obs.append(hp_vec)
        y_obs.append(acc)
        all_hp_acc.append((acc, hp_dict))


    X_obs = np.array(X_obs)
    y_obs = np.array(y_obs).reshape(-1,1)
        

        
    for step in range(args.max_budget - Nwarmup):
        length_scale, sigma_f = optimize_hyperparameters(X_obs, y_obs, kernel_func)        
        n_candidates = 7500
        candidates = np.array([hyperparams_to_vector(sample_random_hyperparams()) for _ in range(n_candidates)])
        mu, sigma = gaussian_process_predict(X_obs, y_obs, candidates, kernel_func, length_scale, sigma_f)
        f_best = y_obs.max()
        if args.acquisition_function == 'ei':
            scores = expected_improvement(mu, sigma, f_best)
        else:
            scores = probability_of_improvement(mu, sigma, f_best)
        next_idx = np.argmax(scores)
        next_vec = candidates[next_idx]
        next_hp = {
            'input_size': 784,
            'hidden_size': int(next_vec[0]),
            'epochs': int(next_vec[1]),
            'lr': 10 ** next_vec[2],
            'batch_size': int(next_vec[3]),
            'dropout': float(next_vec[4]),
            'weight_decay': 10 ** next_vec[5]
        }
        if args.model_type == 'nn':
            acc, _ = train_and_test_NN(train_val_datasets, next_hp, seed=args.seed+step+Nwarmup)
        else:
            acc, _ = train_and_test_CNN(train_val_datasets, next_hp, seed=args.seed+step+Nwarmup)
        
        X_obs = np.vstack([X_obs, next_vec])
        y_obs = np.vstack([y_obs, acc])
        
        all_hp_acc.append((acc, next_hp))
        
all_hp_acc_sorted = sorted(all_hp_acc, key=lambda x: x[0], reverse=True)


for rank, (acc, hp) in enumerate(all_hp_acc_sorted[:3], start=1):
    print(f"Rank {rank}: Acc={acc:.4f}, Hyperparams={hp}")
    
    
best_acc, best_hp = all_hp_acc_sorted[0] 
if args.model_type == 'nn':
    test_acc = train_and_test_NN(train_val_test_datasets, best_hp, seed=args.seed)
else:
    test_acc = train_and_test_CNN(train_val_test_datasets, best_hp, seed=args.seed)

print(f"Best Hyperparams Test Accuracy: {test_acc:.4f}")