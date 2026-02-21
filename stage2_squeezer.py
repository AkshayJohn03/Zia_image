import os
import glob
import torch
from pathlib import Path
from PIL import Image
from compressor import Compressor
from tqdm import tqdm

def stream_aesthetic_archives(input_dirs=["archive", "archive (1)"], output_dir="aesthetic_latents", limit=2000):
    # Ensure output dir exists
    os.makedirs(output_dir, exist_ok=True)
    
    compressor = Compressor(device="cpu")
    
    # Process images from the given directories
    image_paths = []
    for d in input_dirs:
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.webp"]:
            image_paths.extend(glob.glob(os.path.join(d, "**", ext), recursive=True))
    
    print(f"Found {len(image_paths)} images across {input_dirs}. Streaming up to {limit} to {output_dir}...")
    
    success = 0
    # Create log file
    with open("stage2_execution_log.txt", "a") as log:
        log.write(f"Starting stage2_squeezer.py processing up to {limit} images.\n")
        
    for i, img_path in enumerate(tqdm(image_paths)):
        try:
            img = Image.open(img_path)
            
            # Simple prompt based on folder name logic simulating a caption.
            folder = Path(img_path).parts[0]
            if folder == "archive (1)":
                prompt = "A high-end hyper-realistic intricate rendering of skin texture and pores"
            else:
                prompt = "A high quality fashion nude art studio portrait lighting"
            
            # Compress!
            latent, text_embed = compressor.compress(img, prompt)
            
            # Save tuple directly
            out_path = os.path.join(output_dir, f"{success:06d}.pt")
            torch.save((latent, text_embed), out_path)
            
            success += 1
            
            if success >= limit:
                print(f"Limit of {limit} aesthetic latents reached.")
                with open("stage2_execution_log.txt", "a") as log:
                    log.write(f"Successfully squeezed {limit} aesthetic latents.\n")
                break
                
        except Exception as e:
            # print(f"\nFailed to process {img_path}: {e}")
            pass

if __name__ == "__main__":
    stream_aesthetic_archives(["archive", "archive (1)"], "aesthetic_latents", limit=2000)
