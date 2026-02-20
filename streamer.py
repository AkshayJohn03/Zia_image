import os
import glob
import torch
from pathlib import Path
from PIL import Image
from compressor import Compressor
from tqdm import tqdm

def stream_archive(input_dir="archive", output_dir="archive_latents"):
    # Ensure output dir exists
    os.makedirs(output_dir, exist_ok=True)
    
    compressor = Compressor(device="cpu")
    
    # Process images from the given directory
    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.webp"]:
        image_paths.extend(glob.glob(os.path.join(input_dir, "**", ext), recursive=True))
    
    print(f"Found {len(image_paths)} images in {input_dir}. Streaming to {output_dir}...")
    
    success = 0
    for i, img_path in enumerate(tqdm(image_paths)):
        try:
            img = Image.open(img_path)
            
            # Fake prompt logic based on filename for simplicity.
            # In Stage 1 streaming, OpenImages would have class labels or descriptions.
            prompt = "A high quality photo of a " + Path(img_path).stem.replace("_", " ")
            
            # Compress!
            latent, text_embed = compressor.compress(img, prompt)
            
            # Save tuple directly
            out_path = os.path.join(output_dir, f"{i:06d}.pt")
            torch.save((latent, text_embed), out_path)
            
            success += 1
            
            # Test limit during initial test phase to save time
            if success >= 50:
                print("Test stream limit reached! Check archive_latents folder.")
                break
                
        except Exception as e:
            print(f"\nFailed to process {img_path}: {e}")

if __name__ == "__main__":
    stream_archive(input_dir="archive", output_dir="archive_latents")
