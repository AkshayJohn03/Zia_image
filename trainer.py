import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm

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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize Model
    model = SpartanRecursivePainter(latent_channels=4, embed_dim=256, text_dim=512).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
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
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_step = checkpoint['step']
    else:
        print("Project Lazarus: Starting fresh training run.")

    # Load dataset fully into RAM
    dataset = RAMLatentDataset("archive_latents")
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, drop_last=True)
    
    model.train()
    
    global_step = start_step
    save_every = 500
    epochs = 2
    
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

if __name__ == "__main__":
    train()
