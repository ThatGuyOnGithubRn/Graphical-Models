# d3pm.py

from models import D3PM
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import argparse
from utils import seed_everything, compute_fid
from scheduler import MaskSchedulerD3PM
import os
from tqdm import tqdm
from torchvision.utils import save_image
import numpy as np

# Define constants
NUM_PIXEL_VALUES = 256
MASK_TOKEN_ID = 256

def get_corruption_and_prediction_matrices(scheduler, device):
    """
    Pre-computes matrices needed for the D3PM loss and sampling, based on the scheduler.
    """
    alpha_bar = scheduler.alpha_bar.to(device)
    alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)
    
    # q(x_t | x_0)
    q_xt_x0 = torch.zeros(scheduler.num_timesteps, NUM_PIXEL_VALUES + 1, NUM_PIXEL_VALUES, device=device)
    for t in range(scheduler.num_timesteps):
        for i in range(NUM_PIXEL_VALUES):
            q_xt_x0[t, i, i] = alpha_bar[t+1]
            q_xt_x0[t, MASK_TOKEN_ID, i] = 1 - alpha_bar[t+1]
            
    # q(x_{t-1} | x_t, x_0) - the posterior
    q_xtm1_xt_x0 = torch.zeros(scheduler.num_timesteps, NUM_PIXEL_VALUES + 1, NUM_PIXEL_VALUES, device=device)
    alpha = alpha_bar / alpha_bar_prev

    for t in range(1, scheduler.num_timesteps):
        for i in range(NUM_PIXEL_VALUES):
            # for x_t = i
            q_xtm1_xt_x0[t, i, i] = alpha[t]
            q_xtm1_xt_x0[t, MASK_TOKEN_ID, i] = 1-alpha[t]

            # for x_t = MASK_TOKEN_ID
            # This is p(x_{t-1}=i | x_t=mask, x_0=j)
            # which is proportional to p(x_t=mask|x_{t-1}=i) * p(x_{t-1}=i|x_0=j)
            
            # Here we simplify, as seen in many implementations. The model predicts x_0,
            # and the posterior is used to sample x_{t-1} from x_t and the predicted x_0.
            # The exact matrix isn't needed for our sampling method.

    return q_xt_x0, q_xtm1_xt_x0

def train(model, train_loader, test_loader, run_name, learning_rate, epochs, batch_size, device, num_steps, schedule_type):
    scheduler = MaskSchedulerD3PM(num_timesteps=num_steps, mask_type=schedule_type)
    scheduler.alpha_bar = scheduler.alpha_bar.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    best_fid = float('inf')

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for images, _ in progress_bar:
            optimizer.zero_grad()
            
            # 1. Quantize images and move to device
            x0 = (images * NUM_PIXEL_VALUES).long().to(device)
            
            # 2. Sample random timesteps
            t = torch.randint(0, num_steps, (x0.shape[0],), device=device)
            
            # 3. Corrupt images (forward process)
            alpha_bar_t = scheduler.alpha_bar[t+1].view(-1, 1, 1, 1)
            mask_prob = 1.0 - alpha_bar_t
            mask = torch.bernoulli(mask_prob.expand_as(x0)).long()
            
            xt = x0 * (1 - mask) + MASK_TOKEN_ID * mask
            
            # 4. Get model prediction (logits for x0)
            pred_logits = model(xt, t)
            
            # 5. Calculate loss
            loss = criterion(pred_logits, x0.squeeze(1))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({"Loss": loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")

        # --- Evaluation ---
        model.eval()
        with torch.no_grad():
            generated_samples = sample(model, device, num_samples=64, num_steps=num_steps, schedule_type=schedule_type)
            
            # Fetch real images for FID calculation
            real_images = next(iter(test_loader))[0]
            if real_images.shape[0] < 64:
                 real_images = torch.cat([real_images, next(iter(test_loader))[0]], 0)
            real_images = real_images[:64]

            fid_score = compute_fid(real_images, generated_samples)
            print(f"Epoch {epoch+1} FID Score: {fid_score.item():.4f}")

            if fid_score < best_fid:
                best_fid = fid_score
                torch.save(model.state_dict(), f"{run_name}/model_best.pth")
                print(f"Saved new best model with FID: {best_fid:.4f}")
            
            # save_image((generated_samples * 255).clamp(0, 255).byte(), f"{run_name}/epoch_{epoch+1}_samples.png", nrow=8)
            save_image(generated_samples, f"{run_name}/epoch_{epoch+1}_samples.png", nrow=8)
    
    # Save final model
    torch.save(model.state_dict(), f"{run_name}/model.pth")


def sample(model, device, num_samples=64, num_steps=1000, schedule_type='linear'):
    """
    Generates samples from the D3PM model.
    Returns:
        torch.Tensor, shape (num_samples, 1, 28, 28), range [0, 1]
    """
    model.eval()
    scheduler = MaskSchedulerD3PM(num_timesteps=num_steps, mask_type=schedule_type)
    alpha_bar = scheduler.alpha_bar.to(device)
    
    # Start with a canvas of mask tokens
    xt = torch.full((num_samples, 1, 28, 28), MASK_TOKEN_ID, dtype=torch.long, device=device)

    for t in tqdm(reversed(range(num_steps)), desc="Sampling"):
        with torch.no_grad():
            t_tensor = torch.full((num_samples,), t, device=device, dtype=torch.long)
            
            # 1. Predict logits for x0
            pred_x0_logits = model(xt, t_tensor)
            pred_x0_probs = F.softmax(pred_x0_logits, dim=1)
            
            if t == 0:
                # For the last step, directly sample from the predicted distribution
                xtm1 = torch.multinomial(pred_x0_probs.permute(0, 2, 3, 1).reshape(-1, NUM_PIXEL_VALUES + 1), 1).view(num_samples, 1, 28, 28)
            else:
                # 2. Calculate q(x_{t-1} | x_t, x_0) using Bayes' rule
                # This formula is derived in the D3PM paper (Appendix C)
                alpha_bar_t = alpha_bar[t+1]
                alpha_bar_tm1 = alpha_bar[t]
                
                # Probability of x_t given x_0
                p_xt_given_x0 = (alpha_bar_t * pred_x0_probs + (1 - alpha_bar_t) * F.one_hot(torch.tensor(MASK_TOKEN_ID), NUM_PIXEL_VALUES + 1).to(device).view(1, -1, 1, 1))

                # Probability of x_{t-1} given x_0
                p_xtm1_given_x0 = (alpha_bar_tm1 * pred_x0_probs + (1 - alpha_bar_tm1) * F.one_hot(torch.tensor(MASK_TOKEN_ID), NUM_PIXEL_VALUES + 1).to(device).view(1, -1, 1, 1))

                # Probability of x_t given x_{t-1}
                alpha_t = alpha_bar_t / alpha_bar_tm1
                
                # The posterior can be simplified. We are interested in p(x_{t-1} | x_t, pred_x0)
                # This is proportional to p(x_t | x_{t-1}) * q(x_{t-1} | pred_x0)
                
                # Create a transition matrix from t-1 to t
                # T[i,j] = p(x_t = i | x_{t-1}=j)
                T = torch.full((NUM_PIXEL_VALUES+1, NUM_PIXEL_VALUES+1), (1-alpha_t) / NUM_PIXEL_VALUES, device=device)
                T[MASK_TOKEN_ID, MASK_TOKEN_ID] = 1.0 # Mask stays mask
                for i in range(NUM_PIXEL_VALUES):
                     T[i, i] = alpha_t + (1-alpha_t) / NUM_PIXEL_VALUES
                     T[MASK_TOKEN_ID, i] = 1 - alpha_t

                # term1 = torch.einsum('bchw,cd->bdhw', p_xtm1_given_x0, T)
                # term2 = torch.gather(term1, 1, xt.long().expand(-1, NUM_PIXEL_VALUES+1, -1, -1))
                # posterior_probs = (T * p_xtm1_given_x0) / (term2 + 1e-8)
                # Select the appropriate transition probabilities from T based on the current state xt
                # T[i, j] = p(x_t = i | x_{t-1} = j). We need the row corresponding to xt's value.
                T_rows_for_xt = T[xt.squeeze(1).long()]  # Shape: (B, H, W, 257)
                T_rows_for_xt = T_rows_for_xt.permute(0, 3, 1, 2)  # Shape: (B, 257, H, W)

                # Calculate the numerator of Bayes' rule: p(x_t | x_{t-1}) * p(x_{t-1} | pred_x0)
                numerator = T_rows_for_xt * p_xtm1_given_x0

                # Normalize to get the posterior probability p(x_{t-1} | x_t, pred_x0)
                denominator = torch.sum(numerator, dim=1, keepdim=True)
                posterior_probs = numerator / (denominator + 1e-9)
                
                # Sample from posterior
                posterior_probs_flat = posterior_probs.permute(0, 2, 3, 1).reshape(-1, NUM_PIXEL_VALUES + 1)
                xtm1 = torch.multinomial(posterior_probs_flat, 1).view(num_samples, 1, 28, 28)

            xt = xtm1.clamp(0, MASK_TOKEN_ID)

    # De-quantize the final image
    samples = xt.float() / NUM_PIXEL_VALUES
    return samples.clamp(0.0, 1.0)

def parse_args():
    parser = argparse.ArgumentParser(description="D3PM Model Template")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--num_steps", type=int, default=1000, help="Number of diffusion steps")
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "sample"], help="Mode: train or sample")
    parser.add_argument("--schedule_type", type=str, default="linear", choices=["linear", "cosine"], help="Masking schedule type")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    model = D3PM()
    model.to(device)

    run_name = f"exps_d3pm/{args.schedule_type}_{args.num_steps}steps_{args.epochs}ep_{args.batch_size}bs_{args.learning_rate}lr"
    os.makedirs(run_name, exist_ok=True)

    if args.mode == "train":
        model.train()
        train(model, train_loader, test_loader, run_name, args.learning_rate, args.epochs, args.batch_size, device, args.num_steps, args.schedule_type)
    elif args.mode == "sample":
        # Load the best model for sampling
        model_path = f"{run_name}/model_best.pth"
        if not os.path.exists(model_path):
            model_path = f"{run_name}/model.pth" # Fallback to final model
        print(f"Loading model from {model_path}")
        model.load_state_dict(torch.load(model_path))
        model.eval()
        samples = sample(model, device, args.num_samples, args.num_steps, args.schedule_type)
        torch.save(samples, f"{run_name}/{args.num_samples}samples_{args.num_steps}steps.pt")
        # save_image((samples * 255).clamp(0, 255).byte(), f"{run_name}/final_samples.png", nrow=int(np.sqrt(args.num_samples)))
        save_image(samples, f"{run_name}/final_samples.png", nrow=int(np.sqrt(args.num_samples)))
        print(f"Saved {args.num_samples} samples to {run_name}/")