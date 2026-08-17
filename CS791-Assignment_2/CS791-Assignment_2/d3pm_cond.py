from models import ConditionalD3PM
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

def train(model, train_loader, test_loader, run_name, learning_rate, epochs, batch_size, device, num_steps, schedule_type):
    scheduler = MaskSchedulerD3PM(num_timesteps=num_steps, mask_type=schedule_type)
    scheduler.alpha_bar = scheduler.alpha_bar.to(device) # FIX: Move scheduler tensor to device
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    best_avg_fid = float('inf')

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for images, labels in progress_bar:
            optimizer.zero_grad()
            
            x0 = (images * NUM_PIXEL_VALUES).long().to(device)
            y = labels.to(device)
            
            t = torch.randint(0, num_steps, (x0.shape[0],), device=device)
            
            # FIX: No longer need .to(device) here
            alpha_bar_t = scheduler.alpha_bar[t+1].view(-1, 1, 1, 1)
            mask_prob = 1.0 - alpha_bar_t
            mask = torch.bernoulli(mask_prob.expand_as(x0)).long()
            
            xt = x0 * (1 - mask) + MASK_TOKEN_ID * mask
            
            pred_logits = model(xt, t, y)
            
            loss = criterion(pred_logits, x0.squeeze(1))
            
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
                generated_samples = sample(model, class_num, device, num_samples=64, num_steps=num_steps, schedule_type=schedule_type)
                all_samples.append(generated_samples)
                
                real_images = [img for img, label in test_dataset if label == class_num][:64]
                real_images = torch.stack(real_images)

                fid_score = compute_fid(real_images, generated_samples)
                all_fids.append(fid_score.item())
            
            avg_fid = np.mean(all_fids)
            print(f"Epoch {epoch+1} Average FID Score: {avg_fid:.4f}")

            if avg_fid < best_avg_fid:
                best_avg_fid = avg_fid
                torch.save(model.state_dict(), f"{run_name}/model_best.pth")
                print(f"Saved new best model with Avg FID: {best_avg_fid:.4f}")

            sample_grid = torch.cat([s[:8] for s in all_samples], dim=0)
            # FIX: Simplified save_image call
            save_image(sample_grid, f"{run_name}/epoch_{epoch+1}_samples.png", nrow=8)

    torch.save(model.state_dict(), f"{run_name}/model.pth")


def sample(model, class_label, device, num_samples=64, num_steps=1000, schedule_type='linear'):
    """
    Generates samples from the Conditional D3PM model for a specific class.
    Returns:
        torch.Tensor, shape (num_samples, 1, 28, 28), range [0, 1]
    """
    model.eval()
    scheduler = MaskSchedulerD3PM(num_timesteps=num_steps, mask_type=schedule_type)
    alpha_bar = scheduler.alpha_bar.to(device)
    
    y = torch.full((num_samples,), class_label, dtype=torch.long, device=device)
    xt = torch.full((num_samples, 1, 28, 28), MASK_TOKEN_ID, dtype=torch.long, device=device)

    for t in tqdm(reversed(range(num_steps)), desc=f"Sampling Class {class_label}"):
        with torch.no_grad():
            t_tensor = torch.full((num_samples,), t, device=device, dtype=torch.long)
            
            pred_x0_logits = model(xt, t_tensor, y)
            pred_x0_probs = F.softmax(pred_x0_logits, dim=1)
            
            if t == 0:
                xtm1 = torch.multinomial(pred_x0_probs.permute(0, 2, 3, 1).reshape(-1, NUM_PIXEL_VALUES + 1), 1).view(num_samples, 1, 28, 28)
            else:
                alpha_bar_t = alpha_bar[t+1]
                alpha_bar_tm1 = alpha_bar[t]
                
                p_xtm1_given_x0 = (alpha_bar_tm1 * pred_x0_probs + (1 - alpha_bar_tm1) * F.one_hot(torch.tensor(MASK_TOKEN_ID), NUM_PIXEL_VALUES + 1).to(device).view(1, -1, 1, 1))
                
                alpha_t = alpha_bar_t / alpha_bar_tm1
                T = torch.full((NUM_PIXEL_VALUES+1, NUM_PIXEL_VALUES+1), (1-alpha_t) / NUM_PIXEL_VALUES, device=device)
                T[MASK_TOKEN_ID, MASK_TOKEN_ID] = 1.0
                for i in range(NUM_PIXEL_VALUES):
                     T[i, i] = alpha_t + (1-alpha_t) / NUM_PIXEL_VALUES
                     T[MASK_TOKEN_ID, i] = 1 - alpha_t
                
                # --- FIX: Correct posterior calculation ---
                T_rows_for_xt = T[xt.squeeze(1).long()]
                T_rows_for_xt = T_rows_for_xt.permute(0, 3, 1, 2)

                numerator = T_rows_for_xt * p_xtm1_given_x0

                denominator = torch.sum(numerator, dim=1, keepdim=True)
                posterior_probs = numerator / (denominator + 1e-9)
                # --- End Fix ---
                
                posterior_probs_flat = posterior_probs.permute(0, 2, 3, 1).reshape(-1, NUM_PIXEL_VALUES + 1)
                xtm1 = torch.multinomial(posterior_probs_flat, 1).view(num_samples, 1, 28, 28)

            xt = xtm1.clamp(0, MASK_TOKEN_ID)

    samples = xt.float() / NUM_PIXEL_VALUES
    return samples.clamp(0.0, 1.0)


def parse_args():
    parser = argparse.ArgumentParser(description="D3PM Conditional Model Template")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--num_steps", type=int, default=1000, help="Number of diffusion steps")
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples to generate per class")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "sample"], help="Mode: train or sample")
    parser.add_argument("--schedule_type", type=str, default="cosine", choices=["linear", "cosine"], help="Masking schedule type")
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

    model = ConditionalD3PM(num_classes=10)
    model.to(device)

    run_name = f"exps_cond_d3pm/{args.schedule_type}_{args.num_steps}steps_{args.epochs}ep_{args.batch_size}bs_{args.learning_rate}lr"
    os.makedirs(run_name, exist_ok=True)

    if args.mode == "train":
        model.train()
        train(model, train_loader, test_loader, run_name, args.learning_rate, args.epochs, args.batch_size, device, args.num_steps, args.schedule_type)
    elif args.mode == "sample":
        model_path = f"{run_name}/model_best.pth"
        if not os.path.exists(model_path):
            model_path = f"{run_name}/model.pth"
        print(f"Loading model from {model_path}")
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        all_samples_per_class = []
        for class_num in range(10):
            samples_c = sample(model, class_num, device, args.num_samples, args.num_steps, args.schedule_type)
            torch.save(samples_c, f"{run_name}/{class_num}class_{args.num_samples}samples_{args.num_steps}steps.pt")
            all_samples_per_class.append(samples_c)
        
        final_grid = torch.cat(all_samples_per_class, dim=0)
        # FIX: Simplified save_image call
        save_image(final_grid, f"{run_name}/final_samples_all_classes.png", nrow=args.num_samples)
        print(f"Saved samples for all classes to {run_name}/")