import torch
import torchvision
import argparse
from diffusers import AutoencoderTiny
from transformers import CLIPTextModelWithProjection, CLIPTokenizer

from SpartanRecursivePainter import SpartanRecursivePainter

def generate(prompt):
    # 1. Hardware Setup
    # Text Encoder strictly on CPU to save VRAM
    cpu_device = torch.device('cpu')
    gpu_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Loading DistilCLIP to {cpu_device}...")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").to(cpu_device)
    text_encoder.eval()
    
    print(f"Loading TAESD to {gpu_device}...")
    taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd").to(gpu_device)
    taesd.eval()
    
    print(f"Loading SpartanRecursivePainter to {gpu_device}...")
    model = SpartanRecursivePainter(latent_channels=4, embed_dim=256, text_dim=512).to(gpu_device)
    
    # Load Stage 2 Weights (from step 3500)
    checkpoint_path = "checkpoints/lazarus_step_3500.pt"
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=gpu_device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"\nGenerating: '{prompt}'")
    with torch.no_grad():
        # Text Encoding
        text_inputs = tokenizer(prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(cpu_device)
        outputs = text_encoder(text_inputs.input_ids)
        # We need the embedded output explicitly [1, 512] on the GPU for the painter
        text_embed = outputs.text_embeds.to(gpu_device)
        
        # Initialize Blank Canvas
        canvas = torch.zeros((1, 4, 16, 16), device=gpu_device)
        
        # The 15-iteration continuous loop
        pred_latent = model(canvas, text_embed, iterations=15)
        
        # Unscale latents (TAESD scaling factor 0.18215)
        pred_latent = pred_latent / 0.18215
        
        # TAESD Decoding back to RGB
        decoded = taesd.decode(pred_latent).sample
        
        # Clamp value boundaries and normalize [-1, 1] to [0, 1] for saving
        decoded = (decoded / 2 + 0.5).clamp(0, 1)
        
        # Save Output
        out_file = "output_generation.png"
        torchvision.utils.save_image(decoded, out_file)
        print(f"\nSuccess! Image saved to {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", type=str, nargs='?', default="A neon vibrant fashion portrait", help="The text prompt to guide the aesthetic")
    args = parser.parse_args()
    
    generate(args.prompt)
