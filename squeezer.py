import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os

class LatentRAMDataset(Dataset):
    def __init__(self, image_dir, autoencoder, transform=None):
        self.image_paths = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.jpg')]
        self.transform = transform
        self.latents = []
        
        print(f"Squeezing {len(self.image_paths)} images into RAM...")
        autoencoder.eval().cuda()
        
        with torch.no_grad():
            for path in self.image_paths:
                img = Image.open(path).convert('RGB')
                if self.transform:
                    img = self.transform(img).unsqueeze(0).cuda()
                
                # Squeeze to 16x16x16 latent
                _, latent = autoencoder(img)
                self.latents.append(latent.cpu()) # Store in system RAM (32GB)
        
    def __len__(self):
        return len(self.latents)

    def __getitem__(self, idx):
        return self.latents[idx].squeeze(0) # Returns [16, 16, 16]