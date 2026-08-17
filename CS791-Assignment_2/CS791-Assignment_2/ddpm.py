# ddpm.py

from models import DDPM
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import argparse
from utils import seed_everything, compute_fid
from scheduler import NoiseSchedulerDDPM
import os
from tqdm import tqdm
from torchvision.utils import save_image
import numpy as np

# Helper function to extract scheduler values for a batch
def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


def train(model, train_loader, test_loader, run_name, learning_rate, epochs, batch_size, device, num_steps, schedule_type):
    scheduler = NoiseSchedulerDDPM(num_timesteps=num_steps, schedule_type=schedule_type)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    best_fid = float('inf')

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for images, _ in progress_bar:
            optimizer.zero_grad()
            
            x0 = images.to(device)
            t = torch.randint(0, num_steps, (x0.shape[0],), device=device).long()
            noise = torch.randn_like(x0)

            # Get terms for forward diffusion
            sqrt_alphas_cumprod_t = extract(scheduler.sqrt_alphas_cumprod, t, x0.shape)
            sqrt_one_minus_alphas_cumprod_t = extract(scheduler.sqrt_one_minus_alphas_cumprod, t, x0.shape)
            
            # Create noisy image
            xt = sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise

            predicted_noise = model(xt, t)
            
            loss = criterion(predicted_noise, noise)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({"Loss": loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")

        # --- Evaluation ---
        model.eval()
        with torch.no_grad():
            generated_samples = sample(model, device, scheduler, num_samples=64, num_steps=num_steps)
            
            real_images = next(iter(test_loader))[0]
            if real_images.shape[0] < 64:
                 real_images = torch.cat([real_images, next(iter(test_loader))[0]], 0)
            real_images = real_images[:64]

            # De-normalize generated samples from [-1, 1] to [0, 1] for FID
            generated_samples_fid = (generated_samples + 1) / 2
            
            fid_score = compute_fid(real_images, generated_samples_fid)
            print(f"Epoch {epoch+1} FID Score: {fid_score.item():.4f}")

            if fid_score < best_fid:
                best_fid = fid_score
                torch.save(model.state_dict(), f"{run_name}/model_best.pth")
                print(f"Saved new best model with FID: {best_fid:.4f}")
            
            save_image(generated_samples_fid, f"{run_name}/epoch_{epoch+1}_samples.png", nrow=8)
    
    torch.save(model.state_dict(), f"{run_name}/model.pth")


def sample(model, device, scheduler, num_samples=64, num_steps=1000):
    """
    Generates samples from the DDPM model.
    Returns:
        torch.Tensor, shape (num_samples, 1, 28, 28), range [-1, 1]
    """
    model.eval()
    xt = torch.randn((num_samples, 1, 28, 28), device=device)

    for t in tqdm(reversed(range(num_steps)), desc="Sampling"):
        with torch.no_grad():
            t_tensor = torch.full((num_samples,), t, device=device, dtype=torch.long)
            
            predicted_noise = model(xt, t_tensor)
            
            # Get terms for reverse diffusion
            betas_t = extract(scheduler.betas, t_tensor, xt.shape)
            sqrt_one_minus_alphas_cumprod_t = extract(scheduler.sqrt_one_minus_alphas_cumprod, t_tensor, xt.shape)
            sqrt_recip_alphas_t = extract(torch.sqrt(1.0 / scheduler.alphas), t_tensor, xt.shape)
            posterior_variance_t = extract(scheduler.posterior_variance, t_tensor, xt.shape)

            # DDPM sampling step
            xt = sqrt_recip_alphas_t * (xt - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t)
            
            if t > 0:
                noise = torch.randn_like(xt)
                xt += torch.sqrt(posterior_variance_t) * noise

    return xt.clamp(-1.0, 1.0)

def parse_args():
    parser = argparse.ArgumentParser(description="DDPM Model Template")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--num_steps", type=int, default=1000, help="Number of diffusion steps")
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "sample"], help="Mode: train or sample")
    parser.add_argument("--schedule_type", type=str, default="linear", choices=["linear", "cosine"], help="Noise schedule type")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # DDPMs work best with data in [-1, 1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = DDPM()
    model.to(device)

    run_name = f"exps_ddpm/{args.schedule_type}_{args.num_steps}steps_{args.epochs}ep_{args.batch_size}bs_{args.learning_rate}lr"
    os.makedirs(run_name, exist_ok=True)
    
    scheduler = NoiseSchedulerDDPM(num_timesteps=args.num_steps, schedule_type=args.schedule_type)

    if args.mode == "train":
        model.train()
        train(model, train_loader, test_loader, run_name, args.learning_rate, args.epochs, args.batch_size, device, args.num_steps, args.schedule_type)
    elif args.mode == "sample":
        model_path = f"{run_name}/model_best.pth"
        if not os.path.exists(model_path): model_path = f"{run_name}/model.pth"
        print(f"Loading model from {model_path}")
        model.load_state_dict(torch.load(model_path))
        model.eval()
        samples = sample(model, device, scheduler, args.num_samples, args.num_steps)
        samples_fid = (samples + 1) / 2 # De-normalize for saving and viewing
        torch.save(samples_fid, f"{run_name}/{args.num_samples}samples_{args.num_steps}steps.pt")
        save_image(samples_fid, f"{run_name}/final_samples.png", nrow=int(np.sqrt(args.num_samples)))
        print(f"Saved {args.num_samples} samples to {run_name}/")