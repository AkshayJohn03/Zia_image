import torch
import torch.nn as nn
from PIL import Image
import os
from torchvision import transforms

# This script prepares your data so training is instant later
def process_dataset(raw_img_path, save_path, model):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    model.eval()
    with torch.no_state():
        for img_name in os.listdir(raw_img_path):
            if img_name.endswith(".jpg"):
                img = Image.open(os.path.join(raw_img_path, img_name)).convert('RGB')
                img_t = transform(img).unsqueeze(0).cuda()
                
                # Squeeze to latent space
                _, latent = model(img_t) 
                
                # Save the tiny tensor (only a few KB each)
                torch.save(latent.cpu(), os.path.join(save_path, img_name + ".pt"))

print("Ready to squeeze images into latents.")