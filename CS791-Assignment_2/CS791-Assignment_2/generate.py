# generate.py
import torch
import argparse
import os
import numpy as np
from torchvision.utils import save_image

# --- Import models and schedulers ---
from models import D3PM, ConditionalD3PM, DDPM, ConditionalDDPM
from scheduler import MaskSchedulerD3PM, NoiseSchedulerDDPM

# --- Import the sampling functions from your scripts ---
# We give them unique names to avoid conflicts
from d3pm import sample as sample_d3pm
from d3pm_cond import sample as sample_d3pm_cond
from ddpm import sample as sample_ddpm
from ddpm_cond import sample as sample_ddpm_cond

def find_model_path(run_path):
    """Finds the best model checkpoint in a given run path."""
    best_model_path = os.path.join(run_path, "model_best.pth")
    final_model_path = os.path.join(run_path, "model.pth")
    
    if os.path.exists(best_model_path):
        return best_model_path
    elif os.path.exists(final_model_path):
        return final_model_path
    else:
        raise FileNotFoundError(f"Could not find model_best.pth or model.pth in {run_path}")

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    NUM_SAMPLES = 64
    
    # --- 1. Generate from Unconditional D3PM ---
    if args.d3pm_path:
        print("\n--- Generating D3PM Samples ---")
        model = D3PM().to(device)
        model_path = find_model_path(args.d3pm_path)
        print(f"Loading model from: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
        
        samples = sample_d3pm(model, device, num_samples=NUM_SAMPLES, num_steps=args.d3pm_steps, schedule_type=args.d3pm_schedule)
        
        save_path = "samples_d3pm.pt"
        torch.save(samples, save_path)
        print(f"Saved {NUM_SAMPLES} D3PM samples to {save_path}")
        save_image(samples, "samples_d3pm.png", nrow=8)

    # --- 2. Generate from Conditional D3PM ---
    if args.d3pm_cond_path:
        print("\n--- Generating Conditional D3PM Samples ---")
        model = ConditionalD3PM(num_classes=10).to(device)
        model_path = find_model_path(args.d3pm_cond_path)
        print(f"Loading model from: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
        
        for i in range(10):
            samples = sample_d3pm_cond(model, class_label=i, device=device, num_samples=NUM_SAMPLES, num_steps=args.d3pm_steps, schedule_type=args.d3pm_schedule)
            save_path = f"samples_d3pm_cond_{i}.pt"
            torch.save(samples, save_path)
            print(f"Saved {NUM_SAMPLES} Conditional D3PM samples for class {i} to {save_path}")
            save_image(samples, f"samples_d3pm_cond_{i}.png", nrow=8)

    # --- 3. Generate from Unconditional DDPM ---
    if args.ddpm_path:
        print("\n--- Generating DDPM Samples ---")
        model = DDPM().to(device)
        model_path = find_model_path(args.ddpm_path)
        print(f"Loading model from: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
        
        scheduler = NoiseSchedulerDDPM(num_timesteps=args.ddpm_steps, schedule_type=args.ddpm_schedule)
        samples_norm = sample_ddpm(model, device, scheduler, num_samples=NUM_SAMPLES, num_steps=args.ddpm_steps)
        samples = (samples_norm + 1) / 2.0 # De-normalize from [-1, 1] to [0, 1]
        
        save_path = "samples_ddpm.pt"
        torch.save(samples, save_path)
        print(f"Saved {NUM_SAMPLES} DDPM samples to {save_path}")
        save_image(samples, "samples_ddpm.png", nrow=8)

    # --- 4. Generate from Conditional DDPM ---
    if args.ddpm_cond_path:
        print("\n--- Generating Conditional DDPM Samples ---")
        model = ConditionalDDPM(num_classes=10).to(device)
        model_path = find_model_path(args.ddpm_cond_path)
        print(f"Loading model from: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))

        scheduler = NoiseSchedulerDDPM(num_timesteps=args.ddpm_steps, schedule_type=args.ddpm_schedule)
        
        for i in range(10):
            samples_norm = sample_ddpm_cond(model, class_label=i, device=device, scheduler=scheduler, num_samples=NUM_SAMPLES, num_steps=args.ddpm_steps)
            samples = (samples_norm + 1) / 2.0 # De-normalize from [-1, 1] to [0, 1]
            save_path = f"samples_ddpm_cond_{i}.pt"
            torch.save(samples, save_path)
            print(f"Saved {NUM_SAMPLES} Conditional DDPM samples for class {i} to {save_path}")
            save_image(samples, f"samples_ddpm_cond_{i}.png", nrow=8)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate samples from trained diffusion models.")
    
    # --- Paths to Experiment Folders ---
    parser.add_argument("--d3pm_path", type=str, help="Path to the D3PM experiment folder.")
    parser.add_argument("--d3pm_cond_path", type=str, help="Path to the Conditional D3PM experiment folder.")
    parser.add_argument("--ddpm_path", type=str, help="Path to the DDPM experiment folder.")
    parser.add_argument("--ddpm_cond_path", type=str, help="Path to the Conditional DDPM experiment folder.")

    # --- D3PM Parameters ---
    parser.add_argument("--d3pm_steps", type=int, default=1000, help="Num diffusion steps for D3PM models.")
    parser.add_argument("--d3pm_schedule", type=str, default="linear", choices=["linear", "cosine"], help="Schedule type for D3PM models.")

    # --- DDPM Parameters ---
    parser.add_argument("--ddpm_steps", type=int, default=1000, help="Num diffusion steps for DDPM models.")
    parser.add_argument("--ddpm_schedule", type=str, default="cosine", choices=["linear", "cosine"], help="Schedule type for DDPM models.")

    args = parser.parse_args()
    main(args)