import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
import argparse

from SpartanRecursivePainter import SpartanRecursivePainter

class RAMLatentDataset(Dataset):
    def __init__(self, data_dir="archive_latents"):
        super().__init__()
        self.data_dir = data_dir
        self.filepaths = glob.glob(os.path.join(data_dir, "*.pt"))
        print(f"Loading {len(self.filepaths)} latents into RAM...")
        self.data = []
        for fp in tqdm(self.filepaths):
            # Load tuple: (image_latent, text_embedding)
            latent, text_embed = torch.load(fp, weights_only=False)
            self.data.append((latent, text_embed))
            
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        return self.data[idx]

def get_latest_checkpoint(checkpoint_dir):
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "lazarus_step_*.pt"))
    if not checkpoints:
        return None, 0
    # Extract step numbers to find the latest
    steps = [int(Path(cp).stem.split('_')[-1]) for cp in checkpoints]
    latest_step = max(steps)
    return os.path.join(checkpoint_dir, f"lazarus_step_{latest_step}.pt"), latest_step

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2", action="store_true", help="Run Stage 2 Aesthetic Overfitting")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Stage 2: {args.stage2}")
    
    # Initialize Model
    model = SpartanRecursivePainter(latent_channels=4, embed_dim=256, text_dim=512).to(device)
    
    # Hardcode LR for Stage 2
    lr = 1e-5 if args.stage2 else 1e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    mse_loss = nn.MSELoss()
    
    # Project Lazarus Checkpoint System
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    start_step = 0
    latest_cp, latest_step = get_latest_checkpoint(checkpoint_dir)
    if latest_cp:
        print(f"Project Lazarus: Resuming from {latest_cp}")
        checkpoint = torch.load(latest_cp, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        # If transitioning to Stage 2, might optionally reinitialize optimizer LR, but we hardcode LR right after load
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Override LR mapping heavily for Stage 2
        if args.stage2:
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
                
        start_step = checkpoint['step']
    else:
        print("Project Lazarus: Starting fresh training run.")

    # Load dataset fully into RAM
    dataset_dir = "aesthetic_latents" if args.stage2 else "archive_latents"
    dataset = RAMLatentDataset(dataset_dir)
    
    # If no data, return
    if len(dataset) == 0:
        print(f"No latents found in {dataset_dir}!")
        return
        
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, drop_last=True)
    
    model.train()
    
    global_step = start_step
    save_every = 500
    epochs = 100 if args.stage2 else 2
    stage2_target_steps = start_step + 1000
    
    with open("stage2_execution_log.txt", "a") as log:
        log.write(f"Starting Trainer. Stage 2: {args.stage2}, Start Step: {start_step}, LR: {lr}\n")
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        pbar = tqdm(dataloader)
        for target_latent, text_embed in pbar:
            target_latent = target_latent.to(device)
            text_embed = text_embed.to(device)
            
            optimizer.zero_grad()
            
            # Start canvas as blank (zeros) or random noise. Zeros chosen for deterministic recursive painting.
            canvas = torch.zeros_like(target_latent).to(device)
            
            # Forward pass (15 iterations as defined in architecture)
            pred_latent = model(canvas, text_embed, iterations=15)
            
            # Pure Latent MSE Loss
            loss = mse_loss(pred_latent, target_latent)
            
            loss.backward()
            optimizer.step()
            
            global_step += 1
            pbar.set_description(f"Step: {global_step} | Loss: {loss.item():.4f}")
            
            # Project Lazarus Save
            if global_step % save_every == 0:
                save_path = os.path.join(checkpoint_dir, f"lazarus_step_{global_step}.pt")
                torch.save({
                    'step': global_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': loss.item(),
                }, save_path)
                print(f"\n[Lazarus] Checkpoint saved: {save_path}")
                
            if args.stage2 and global_step >= stage2_target_steps:
                print(f"Stage 2 burn-in completed {1000} steps. Halting.")
                with open("stage2_execution_log.txt", "a") as log:
                    log.write(f"Completed 1000 steps. Final loss: {loss.item():.4f}\n")
                return

if __name__ == "__main__":
    train()
