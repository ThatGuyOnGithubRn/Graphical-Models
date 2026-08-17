# ddpm_cond.py

from models import ConditionalDDPM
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

def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


def train(model, train_loader, test_loader, run_name, learning_rate, epochs, batch_size, device, num_steps, schedule_type):
    scheduler = NoiseSchedulerDDPM(num_timesteps=num_steps, schedule_type=schedule_type)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    best_avg_fid = float('inf')

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for images, labels in progress_bar:
            optimizer.zero_grad()
            
            x0 = images.to(device)
            y = labels.to(device)
            t = torch.randint(0, num_steps, (x0.shape[0],), device=device).long()
            noise = torch.randn_like(x0)

            sqrt_alphas_cumprod_t = extract(scheduler.sqrt_alphas_cumprod, t, x0.shape)
            sqrt_one_minus_alphas_cumprod_t = extract(scheduler.sqrt_one_minus_alphas_cumprod, t, x0.shape)
            
            xt = sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise
            
            predicted_noise = model(xt, t, y)
            
            loss = criterion(predicted_noise, noise)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({"Loss": loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")

        # --- Evaluation ---
        model.eval()
        all_fids = []
        all_samples = []
        with torch.no_grad():
            for class_num in range(10):
                generated_samples = sample(model, class_num, device, scheduler, num_samples=64, num_steps=num_steps)
                generated_samples_fid = (generated_samples + 1) / 2
                all_samples.append(generated_samples_fid)
                
                real_images = [img for img, label in test_dataset if label == class_num][:64]
                real_images = torch.stack(real_images)

                fid_score = compute_fid(real_images, generated_samples_fid)
                all_fids.append(fid_score.item())
            
            avg_fid = np.mean(all_fids)
            print(f"Epoch {epoch+1} Average FID Score: {avg_fid:.4f}")

            if avg_fid < best_avg_fid:
                best_avg_fid = avg_fid
                torch.save(model.state_dict(), f"{run_name}/model_best.pth")
                print(f"Saved new best model with Avg FID: {best_avg_fid:.4f}")

            sample_grid = torch.cat([s[:8] for s in all_samples], dim=0)
            save_image(sample_grid, f"{run_name}/epoch_{epoch+1}_samples.png", nrow=8)

    torch.save(model.state_dict(), f"{run_name}/model.pth")


def sample(model, class_label, device, scheduler, num_samples=64, num_steps=1000):
    """
    Generates samples from the Conditional DDPM model.
    """
    model.eval()
    y = torch.full((num_samples,), class_label, dtype=torch.long, device=device)
    xt = torch.randn((num_samples, 1, 28, 28), device=device)

    for t in tqdm(reversed(range(num_steps)), desc=f"Sampling Class {class_label}"):
        with torch.no_grad():
            t_tensor = torch.full((num_samples,), t, device=device, dtype=torch.long)
            
            predicted_noise = model(xt, t_tensor, y)
            
            betas_t = extract(scheduler.betas, t_tensor, xt.shape)
            sqrt_one_minus_alphas_cumprod_t = extract(scheduler.sqrt_one_minus_alphas_cumprod, t_tensor, xt.shape)
            sqrt_recip_alphas_t = extract(torch.sqrt(1.0 / scheduler.alphas), t_tensor, xt.shape)
            posterior_variance_t = extract(scheduler.posterior_variance, t_tensor, xt.shape)

            xt = sqrt_recip_alphas_t * (xt - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t)
            
            if t > 0:
                noise = torch.randn_like(xt)
                xt += torch.sqrt(posterior_variance_t) * noise

    return xt.clamp(-1.0, 1.0)


def parse_args():
    parser = argparse.ArgumentParser(description="DDPM Conditional Model Template")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--num_steps", type=int, default=1000, help="Number of diffusion steps")
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples to generate per class")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "sample"], help="Mode: train or sample")
    parser.add_argument("--schedule_type", type=str, default="cosine", choices=["linear", "cosine"], help="Noise schedule type")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = ConditionalDDPM(num_classes=10)
    model.to(device)

    run_name = f"exps_cond_ddpm/{args.schedule_type}_{args.num_steps}steps_{args.epochs}ep_{args.batch_size}bs_{args.learning_rate}lr"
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
        
        all_samples_per_class = []
        for class_num in range(10):
            samples_c = sample(model, class_num, device, scheduler, args.num_samples, args.num_steps)
            samples_fid = (samples_c + 1) / 2 # De-normalize for saving
            torch.save(samples_fid, f"{run_name}/{class_num}class_{args.num_samples}samples_{args.num_steps}steps.pt")
            all_samples_per_class.append(samples_fid)
        
        final_grid = torch.cat(all_samples_per_class, dim=0)
        save_image(final_grid, f"{run_name}/final_samples_all_classes.png", nrow=args.num_samples)
        print(f"Saved samples for all classes to {run_name}/")