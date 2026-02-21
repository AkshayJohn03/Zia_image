import os
import tarfile
import torch
from PIL import Image
from compressor import Compressor
from tqdm import tqdm
import io

def stream_tarfile(tar_path="train_0.tar.gz", output_dir="archive_latents", limit=10000):
    os.makedirs(output_dir, exist_ok=True)
    compressor = Compressor(device="cpu")
    
    print(f"Streaming from {tar_path} to {output_dir} up to {limit} images...")
    
    success = 0
    # Use r|gz to prevent memory leaks from caching headers
    with tarfile.open(tar_path, "r|gz") as tar:
        for member in tqdm(tar, total=limit):
            if success >= limit:
                print(f"Hard break reached: {limit} images processed.")
                break
                
            if member.isfile() and member.name.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                try:
                    f = tar.extractfile(member)
                    if f is not None:
                        img_bytes = f.read()
                        img = Image.open(io.BytesIO(img_bytes))
                        
                        prompt = f"A high quality photo of a generic open images object {success}"
                        
                        latent, text_embed = compressor.compress(img, prompt)
                        
                        out_path = os.path.join(output_dir, f"{success:06d}.pt")
                        torch.save((latent, text_embed), out_path)
                        
                        success += 1
                except Exception as e:
                    pass

if __name__ == "__main__":
    stream_tarfile(tar_path="train_0.tar.gz", output_dir="archive_latents", limit=10000)
